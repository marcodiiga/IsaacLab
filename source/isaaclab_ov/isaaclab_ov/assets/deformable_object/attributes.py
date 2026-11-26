# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Packed deformable tensors over OVPhysX ``PhysX.read`` / ``PhysX.write``.

OVPhysX serves a deformable body's nodes and elements as an *array group*: one tensor per
simulation-mesh prim, each ``[count_i, lanes]``. The asset classes work with packed
``[N, count, lanes]`` tensors in IsaacLab's body order instead. This module provides the
per-attribute handles :class:`~isaaclab_ov.assets.deformable_object.views.OvPhysxDeformableBodyView`
hands out for those tensors, and the family of deformable materials, whose columns are
ordinary one-row-per-material columns.

Frames. OVPhysX reports ``points``, ``restPoints`` and ``kinematicTarget`` in the frame of the
body's simulation-mesh prim, and ``velocities`` in world. IsaacLab works in world, so the handles
map those three columns through each body's mesh-to-world transform on read and back on write.
The runtime fixes that transform when it creates the body, so it is resolved once per view.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import warp as wp
from ovphysx.types import SimObjectType

from isaaclab_ov.sim.views.ovphysx_attribute_map import Layout, Spec
from isaaclab_ov.sim.views.ovphysx_view import (
    _GLOB_CHARS,
    AttributeBinding,
    OvPhysxView,
    _Family,
    _glob_matches,
    _mark_indices,
    _mark_rows,
    _natural_key,
    _order_paths,
    _PhysxContext,
    _RowMap,
    _select,
    _Source,
    tensor_type_name,
)

from .kernels import gather_body_entries, scatter_body_entries

_FRAMED_COLUMNS = frozenset({"points", "restPoints", "kinematicTarget"})
"""Columns OVPhysX reports in the simulation mesh's frame."""

_SURFACE_MATERIAL_COLUMNS = frozenset({"deformableBendingStiffness", "deformableThickness", "deformableBendingDamping"})
"""Material columns OVPhysX serves for surface materials only."""

_WARP_SCALARS: dict[str, Any] = {"float32": wp.float32, "int32": wp.int32}
_NUMPY_SCALARS: dict[str, Any] = {"float32": np.float32, "int32": np.int32}


class NonUniformNodeCounts(OvPhysxView.OvPhysxViewError, ValueError):
    """The bodies of one deformable view have different simulation-node counts."""


def _match_index(path: str, literal: dict[str, int], globs: list[tuple[int, str]]) -> int | None:
    """Index of the first pattern matching ``path`` or one of its ancestors, or ``None``."""
    best: int | None = None
    candidate = path
    while candidate:
        index = literal.get(candidate)
        if index is not None and (best is None or index < best):
            best = index
        for glob_index, pattern in globs:
            if best is not None and glob_index >= best:
                break
            if _glob_matches(candidate, pattern):
                best = glob_index
                break
        candidate = candidate.rsplit("/", 1)[0]
    return best


class DeformableBodyFamily(_Family):
    """The deformable bodies of one type that a view's patterns select.

    A body is selected when its simulation-mesh prim, or an ancestor of it, matches a pattern;
    bodies are ordered by the first pattern they match, then numerically along the path.
    Setup reads the bodies' node and element counts once and requires every body to have the
    same number of simulation nodes.

    Args:
        context: Caches shared by the views of one ``PhysX`` instance.
        object_type: ``SimObjectType.DEFORMABLE_VOLUME`` or ``SimObjectType.DEFORMABLE_SURFACE``.
        patterns: fnmatch globs or literal paths selecting the bodies.
        target: Description of the view's selection, for error messages.
        world_transforms: Returns each listed prim's mesh-to-world transform as ``[N, 4, 4]``
            USD row-vector matrices.

    Raises:
        OvPhysxView.AttributeUnavailable: If no deformable body of this type is selected.
        NonUniformNodeCounts: If the selected bodies have different simulation-node counts.
    """

    def __init__(
        self,
        context: _PhysxContext,
        object_type: SimObjectType,
        patterns: list[str],
        target: str,
        world_transforms: Callable[[list[str]], np.ndarray],
    ) -> None:
        super().__init__(context)
        self.object_type = object_type
        self._world_transforms = world_transforms
        names = ["points", "restPoints", "simElementIndices"]
        if object_type == SimObjectType.DEFORMABLE_VOLUME:
            names.append("collisionElementIndices")
        literal: dict[str, int] = {}
        globs: list[tuple[int, str]] = []
        for index, pattern in enumerate(patterns):
            if _GLOB_CHARS.search(pattern):
                globs.append((index, pattern))
            else:
                literal.setdefault(pattern, index)

        found: dict[str, tuple[int, int]] = {}
        counts: dict[str, dict[str, int]] = {name: {} for name in names}
        self.devices: dict[str, str] = {}
        query = context.physx.query(object_type, metadata=False).wait()
        try:
            dictionary = query.dictionary
            result = context.physx.read(query, names).wait()
            try:
                while (group := result.fetch_next().wait()) is not None:
                    if group.is_delete or not group.tensors:
                        continue
                    name = context.attribute_name(dictionary, group.attribute)
                    self.devices.setdefault(name, str(group.tensors[0].device))
                    sizes = [int(tensor.shape[0]) for tensor in group.tensors]
                    for raw_id, size in zip(context.row_ids(dictionary, group), sizes):
                        path = context.path_string(dictionary, int(raw_id))
                        counts[name][path] = size
                        if name == "points":
                            index = _match_index(path, literal, globs)
                            if index is not None:
                                found.setdefault(path, (index, int(raw_id)))
                    del group
            finally:
                result.close()
        finally:
            query.close()
        if not found:
            raise OvPhysxView.AttributeUnavailable(
                f"No {object_type.name.lower()} body matches {target} (OVPhysX serves deformable bodies only "
                "on a CUDA simulation)."
            )
        self.prim_paths = sorted(found, key=lambda path: (found[path][0], _natural_key(path)))
        self.count = len(self.prim_paths)
        self.ids = np.array([found[path][1] for path in self.prim_paths], dtype=np.uint64)
        self.node_counts = tuple(counts["points"][path] for path in self.prim_paths)
        if len(set(self.node_counts)) > 1:
            raise NonUniformNodeCounts(
                f"OVPhysX deformable views require uniform simulation-node counts; received {list(self.node_counts)}."
            )
        self.lengths = {
            "points": self.node_counts[0],
            "velocities": self.node_counts[0],
            "kinematicTarget": self.node_counts[0],
        }
        for name in names[1:]:
            self.lengths[name] = max((counts[name].get(path, 0) for path in self.prim_paths), default=0)
        self.devices.setdefault("velocities", self.devices["points"])
        self.devices.setdefault("kinematicTarget", self.devices["points"])
        self._frames: dict[str, Any] = {}

    def per_instance(self, layout: Layout) -> int:
        return 1

    def sources(self, layout: Layout) -> list[_Source]:
        source = self._sources.get(self.object_type)
        if source is None:
            source = self._sources[self.object_type] = _Source(self._context, self.object_type, self.ids, self.ids)
        return [source]

    def host_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """Each body's mesh-to-world ``(rotation [N, 3, 3], translation [N, 3])`` in column-vector form."""
        frames = self._frames.get("host")
        if frames is None:
            matrices = np.asarray(self._world_transforms(self.prim_paths), dtype=np.float64).reshape(self.count, 4, 4)
            # USD matrices multiply row vectors: p_world = p @ M[:3, :3] + M[3, :3].
            frames = self._frames["host"] = (
                np.ascontiguousarray(matrices[:, :3, :3].transpose(0, 2, 1)),
                matrices[:, 3, :3].copy(),
            )
        return frames

    def device_frames(self, device: Any, inverse: bool) -> tuple[wp.array, wp.array]:
        """Mesh-to-world (or world-to-mesh when ``inverse``) rotation and translation arrays on ``device``."""
        key = (str(device), inverse)
        frames = self._frames.get(key)
        if frames is None:
            rotation, translation = self.host_frames()
            if inverse:
                rotation = np.linalg.inv(rotation)
                translation = -np.einsum("nij,nj->ni", rotation, translation)
            frames = self._frames[key] = (
                wp.array(rotation.astype(np.float32), dtype=wp.mat33f, device=device),
                wp.array(translation.astype(np.float32), dtype=wp.vec3f, device=device),
            )
        return frames


class DeformableBodyAttribute:
    """One packed ``[N, count, lanes]`` deformable tensor of a view.

    ``read`` fills a caller buffer and ``write`` applies one, optionally only to the bodies
    selected by ``indices`` or ``mask``. Both take a buffer whose byte layout matches
    :attr:`shape` with the tensor's scalar type, on :attr:`device`. Entries past a body's own
    count are zero. A ``kinematicTarget`` read fills only the bodies a kinematic-target write has
    already set up; the other bodies keep their values in the buffer.
    """

    def __init__(self, view: OvPhysxView, tensor_type: Any, spec: Spec, family: DeformableBodyFamily) -> None:
        self._context: _PhysxContext = view._context
        self._family = family
        self._spec = spec
        self.tensor_type = tensor_type
        self.count = family.count
        column = spec.columns[0]
        self._name = column.name
        self._width = column.width
        self._length = family.lengths.get(self._name, 0)
        if self._length == 0 or self._name not in family.devices:
            raise OvPhysxView.AttributeUnavailable(
                f"Attribute {tensor_type_name(tensor_type)!r} is not available for {view._target_repr()}."
            )
        self._source = family.sources(spec.layout)[0]
        self._framed = self._name in _FRAMED_COLUMNS
        self.scalar_dtype = _WARP_SCALARS[spec.scalar]
        self._numpy_scalar = _NUMPY_SCALARS[spec.scalar]
        self.device: str = family.devices[self._name]
        """Device the tensor's data lives on (``"cpu"`` for rest points and connectivity)."""
        self.shape: tuple[int, ...] = (self.count, self._length, self._width)
        """Packed shape of the tensor with its scalar element type."""
        self._size = self.count * self._length * self._width
        self._flat_views: dict[int, wp.array] = {}
        self._addresses: dict[tuple, tuple[np.ndarray, wp.array]] = {}
        self._instance_marks: wp.array | None = None

    @property
    def prim_paths(self) -> list[str]:
        return list(self._family.prim_paths)

    def destroy(self) -> None:
        """Drop the buffers this handle cached. The view owns and releases the query."""
        self._flat_views.clear()
        self._addresses.clear()
        self._instance_marks = None

    # -- buffers ----------------------------------------------------------------

    def _flat_device_buffer(self, tensor: Any, role: str, keep_view: bool = True) -> wp.array:
        """Return ``tensor`` as a flat ``float32`` Warp array sharing its memory, remembered when ``keep_view``."""
        if not isinstance(tensor, wp.array) or str(tensor.device) != self.device:
            where = str(tensor.device) if isinstance(tensor, wp.array) else "host memory"
            raise OvPhysxView.DeviceMismatch(
                f"{role} for {tensor_type_name(self.tensor_type)!r} must be on device {self.device!r}, got {where!r}."
            )
        cached = self._flat_views.get(id(tensor))
        if cached is not None and cached.ptr == tensor.ptr:
            return cached
        if getattr(tensor.dtype, "_wp_scalar_type_", tensor.dtype) is not wp.float32:
            raise OvPhysxView.DtypeMismatch(f"{role} must have float32 scalar elements; buffers are reinterpreted.")
        if not tensor.is_contiguous:
            raise OvPhysxView.ShapeMismatch(f"{role} must be a contiguous array.")
        if tensor.size * wp.types.type_size_in_bytes(tensor.dtype) // 4 != self._size:
            raise OvPhysxView.ShapeMismatch(f"Shape mismatch for {role}: the tensor has shape {self.shape}.")
        flat = wp.array(ptr=tensor.ptr, shape=(self._size,), dtype=wp.float32, device=tensor.device, copy=False)
        if keep_view:
            self._flat_views[id(tensor)] = flat
        return flat

    def _host_buffer(self, tensor: Any, role: str) -> np.ndarray:
        """Return ``tensor`` as a host ``[N, length, width]`` array sharing its memory."""
        if isinstance(tensor, wp.array):
            if not tensor.device.is_cpu:
                raise OvPhysxView.DeviceMismatch(
                    f"{role} for {tensor_type_name(self.tensor_type)!r} must be on the CPU, where OVPhysX keeps it."
                )
            array = tensor.numpy()
        elif isinstance(tensor, np.ndarray):
            array = tensor
        else:
            raise OvPhysxView.DtypeMismatch(f"{role} must be a warp or numpy array, got {type(tensor).__name__}.")
        if array.dtype != self._numpy_scalar or not array.flags.c_contiguous or array.size != self._size:
            raise OvPhysxView.ShapeMismatch(
                f"{role} must be a contiguous {np.dtype(self._numpy_scalar).name} array of shape {self.shape}."
            )
        return array.reshape(self.shape)

    def _slot_addresses(self, row_map: _RowMap, tensors: Sequence[wp.array], device: Any) -> wp.array:
        """Device address of each slot's tensor (zero for none), uploaded only when it changes."""
        rows = row_map.rows
        addresses = np.fromiter((tensor.ptr for tensor in tensors), dtype=np.uint64, count=len(tensors))
        per_slot = np.where(rows >= 0, addresses[np.maximum(rows, 0)] if len(addresses) else 0, 0).astype(np.uint64)
        key = (id(row_map), str(device))
        cached = self._addresses.get(key)
        if cached is not None and np.array_equal(cached[0], per_slot):
            return cached[1]
        uploaded = wp.array(per_slot, dtype=wp.uint64, device=device)
        self._addresses[key] = (per_slot, uploaded)
        return uploaded

    # -- read -------------------------------------------------------------------

    def read(self, tensor: Any, *, keep_view: bool = True) -> None:
        """Fill ``tensor`` with the current values of the whole tensor.

        Args:
            tensor: Destination buffer.
            keep_view: Whether to remember how ``tensor`` is reinterpreted, which pays off for a
                buffer that is filled every step. Pass ``False`` for a buffer used once.
        """
        physx = self._context.physx
        source = self._source
        result = physx.read(source.query, [self._name]).wait()
        try:
            host: np.ndarray | None = None
            while (group := result.fetch_next().wait()) is not None:
                if group.is_delete or not group.tensors:
                    continue
                row_map = source.row_map(group)
                if group.tensors[0].device.is_cuda:
                    device = group.tensors[0].device
                    dst = self._flat_device_buffer(tensor, "destination", keep_view)
                    rotation, translation = self._family.device_frames(device, inverse=False)
                    wp.launch(
                        gather_body_entries,
                        dim=(self.count, self._length),
                        inputs=[
                            self._slot_addresses(row_map, group.tensors, device),
                            self._length,
                            self._width,
                            int(self._framed),
                            rotation,
                            translation,
                        ],
                        outputs=[dst],
                        device=device,
                    )
                else:
                    if host is None:
                        host = self._host_buffer(tensor, "destination")
                        host[...] = 0
                    self._gather_on_host(group.tensors, row_map, host)
                del group
        finally:
            result.close()
            self._context.submitted()

    def _gather_on_host(self, tensors: Sequence[wp.array], row_map: _RowMap, dst: np.ndarray) -> None:
        rotation, translation = self._family.host_frames() if self._framed else (None, None)
        for slot, row in enumerate(row_map.rows):
            if row < 0:
                continue
            values = tensors[row].numpy().reshape(-1, self._width)[: self._length]
            if rotation is not None:
                values = values.astype(np.float64)
                values[:, :3] = values[:, :3] @ rotation[slot].T + translation[slot]
            dst[slot, : len(values)] = values

    # -- write ------------------------------------------------------------------

    def write(self, tensor: Any, indices: Any | None = None, mask: Any | None = None) -> None:
        """Apply ``tensor`` to the simulation, for every body or for those ``indices`` / ``mask`` select.

        ``tensor`` always holds the whole tensor; ``indices`` are body rows and ``mask`` is a
        boolean per body. If both are given, ``mask`` wins.
        """
        if not self._spec.writable:
            raise OvPhysxView.ReadOnlyAttribute(
                f"Attribute {tensor_type_name(self.tensor_type)!r} is read-only and cannot be written."
            )
        physx = self._context.physx
        source = self._source
        src = self._flat_device_buffer(tensor, "source")
        session = physx.write(source.query, [self._name]).wait()
        try:
            while (group := session.fetch_next().wait()) is not None:
                if not group.tensors:
                    continue
                device = group.tensors[0].device
                row_map = source.row_map(group)
                rotation, translation = self._family.device_frames(device, inverse=True)
                wp.launch(
                    scatter_body_entries,
                    dim=(self.count, self._length),
                    inputs=[src, self._length, self._width, int(self._framed), rotation, translation],
                    outputs=[self._slot_addresses(row_map, group.tensors, device)],
                    device=device,
                )
                marks = self._row_marks(row_map, indices, mask, device)
                stream = wp.get_stream(device).cuda_stream
                if stream:
                    operation = session.commit(group, cuda_stream=int(stream), mask=marks)
                else:
                    with wp.ScopedDevice(device):
                        operation = session.commit(group, cuda_stream=1, mask=marks)
                operation.wait()
                del group
        finally:
            session.close()

    def _row_marks(self, row_map: _RowMap, indices: Any | None, mask: Any | None, device: Any) -> wp.array | None:
        """One ``uint8`` per group row (one per body tensor): whether the commit applies it."""
        if indices is None and mask is None:
            return None if row_map.covers_all_rows else wp.array(row_map.covered_rows(), dtype=wp.uint8, device=device)
        key = str(device)
        if mask is not None:
            if (
                isinstance(mask, wp.array)
                and str(mask.device) == key
                and mask.dtype in (wp.bool, wp.uint8)
                and mask.is_contiguous
            ):
                instance_marks = wp.array(ptr=mask.ptr, shape=mask.shape, dtype=wp.uint8, device=device, copy=False)
            else:
                values = mask.numpy() if isinstance(mask, wp.array) else np.asarray(mask)
                instance_marks = wp.array(values.astype(np.uint8).reshape(-1), dtype=wp.uint8, device=device)
        else:
            if self._instance_marks is None or str(self._instance_marks.device) != key:
                self._instance_marks = wp.zeros(self.count, dtype=wp.uint8, device=device)
            else:
                self._instance_marks.zero_()
            instance_marks = self._instance_marks
            if not (isinstance(indices, wp.array) and str(indices.device) == key and indices.dtype == wp.int32):
                values = indices.numpy() if isinstance(indices, wp.array) else np.asarray(indices)
                indices = wp.array(values.astype(np.int32).reshape(-1), dtype=wp.int32, device=device)
            if indices.shape[0] > 0:
                wp.launch(
                    _mark_indices, dim=indices.shape[0], inputs=[indices], outputs=[instance_marks], device=device
                )
        marks = row_map.row_marks_on(device)
        marks.zero_()
        wp.launch(
            _mark_rows,
            dim=self.count,
            inputs=[row_map.rows_on(device), instance_marks, 1],
            outputs=[marks],
            device=device,
        )
        return marks


class DeformableMaterialFamily(_Family):
    """The deformable materials a view's patterns select, one row per material prim.

    Args:
        context: Caches shared by the views of one ``PhysX`` instance.
        patterns: fnmatch globs or literal paths selecting the material prims.
        target: Description of the view's selection, for error messages.

    Raises:
        OvPhysxView.AttributeUnavailable: If no deformable material is selected.
    """

    def __init__(self, context: _PhysxContext, patterns: list[str], target: str) -> None:
        super().__init__(context)
        query = context.physx.query(SimObjectType.DEFORMABLE_MATERIAL, metadata=False).wait()
        try:
            selected: dict[str, int] = {}
            for ids, _ in context.snapshot(query, ["deformableYoungsModulus"])["deformableYoungsModulus"]:
                for path, row in _select(context, query.dictionary, ids, patterns).items():
                    selected.setdefault(path, int(ids[row]))
        finally:
            query.close()
        if not selected:
            raise OvPhysxView.AttributeUnavailable(f"No deformable material matches {target}.")
        self.prim_paths = _order_paths(list(selected), patterns)
        self.count = len(self.prim_paths)
        self._ids = np.array([selected[path] for path in self.prim_paths], dtype=np.uint64)

    def per_instance(self, layout: Layout) -> int:
        return 1

    def sources(self, layout: Layout) -> list[_Source]:
        source = self._sources.get(layout)
        if source is None:
            source = self._sources[layout] = _Source(
                self._context, SimObjectType.DEFORMABLE_MATERIAL, self._ids, self._ids
            )
        return [source]


class DeformableMaterialAttribute(AttributeBinding):
    """One ``[M]`` deformable material property, in CPU memory.

    OVPhysX serves the bending and thickness properties for surface materials only. A volume
    material reads zero for them, and a write leaves it unchanged.
    """

    def _probe(self) -> tuple[int, ...]:
        try:
            return super()._probe()
        except OvPhysxView.AttributeUnavailable:
            if self._names[0] not in _SURFACE_MATERIAL_COLUMNS:
                raise
            return ()

    def read(self, tensor: Any, *, keep_view: bool = True) -> None:
        self._host_buffer(tensor, "destination")[...] = 0
        super().read(tensor, keep_view=keep_view)
