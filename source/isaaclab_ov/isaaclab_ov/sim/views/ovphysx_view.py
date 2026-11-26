# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""String-keyed view over OVPhysX simulation data for one prim set.

OVPhysX exchanges simulation data through ``PhysX.query``, ``PhysX.read`` and
``PhysX.write``: a query selects objects of one type, a read or write session over that
query hands out one column per attribute, and the rows of a column follow the engine's
order. :class:`OvPhysxView` hides that behind the packed tensors the asset classes use.
For one prim pattern (or an explicit ``prim_paths`` list) it

- keeps one query per object type for the lifetime of the view,
- builds, once, the map between each column's rows and IsaacLab's
  ``(instance, link | degree of freedom | shape | tendon)`` slots from the
  articulation metadata OVPhysX reports,
- packs several columns into one tensor (a pose is ``position`` plus ``orientation``)
  and converts joint angles between OVPhysX degrees and IsaacLab radians, and
- turns ``indices`` / ``mask`` subset writes into the row mask of a commit.

Attributes are addressed by the lowercased :class:`~isaaclab_ov.tensor_types.TensorType`
member name or by the member itself::

    view.get_attribute("articulation_dof_stiffness")  # allocates and returns
    view.read_into("articulation_root_pose", root_pose_buf)  # fills a caller buffer
    view.set_attribute("rigid_body_pose", values, mask=env_mask)

:meth:`OvPhysxView.binding_for` returns the per-attribute handle (:class:`AttributeBinding`)
with ``shape``, ``count``, ``read`` and ``write``, for callers that manage their own buffers.

**Device policy: no implicit CPU<->GPU conversion.** OVPhysX serves authored properties
(masses, joint gains, limits, shape materials) from CPU memory even on a GPU simulation,
while simulated state lives on the simulation device. A read or write runs on the device
the column lives on and **raises** :class:`OvPhysxView.DeviceMismatch` for a buffer on the
other device. Staging between devices is the caller's explicit responsibility.

**Dtype.** Buffers are reinterpreted, not converted: a buffer must use the tensor's scalar
type (``float32`` for nearly all of them) or a Warp composite built on it, such as
``wp.transformf``. A mismatch raises :class:`OvPhysxView.DtypeMismatch`.
"""

from __future__ import annotations

import logging
import math
import re
import warnings
import weakref
from enum import Enum
from fnmatch import fnmatchcase
from typing import Any, ClassVar

import numpy as np
import warp as wp
from ovphysx.types import SimObjectType

from isaaclab import cloner

from isaaclab_ov.tensor_types import _CPU_ONLY_TYPES, TensorType

from .ovphysx_attribute_map import LINK_WRITABLE_COLUMNS, SPECS, Layout, Spec, Unit

logger = logging.getLogger(__name__)

_DEG_PER_RAD = 180.0 / math.pi
# OVPhysX reports "no limit" as the largest float. That exact value is passed through unscaled,
# and a scaled value is clamped to that range, so a limit never becomes infinite.
_FLOAT_MAX = float(np.finfo(np.float32).max)
_GLOB_CHARS = re.compile(r"[*?\[]")

# Opening and closing a read or write session costs far more than gathering a column. The
# attributes read (or written) on one object type between two changes of the simulated state
# therefore share one session. On a GPU simulation, a read into the same buffer or a write from the
# same buffer that repeats is recorded once as a CUDA graph and replayed, which costs one launch.
#
# A read is recorded the second time its destination buffer is filled, a write the third time its
# source buffer is written; one tensor or object type keeps at most this many recordings.
_READS_BEFORE_RECORDING = 2
_WRITES_BEFORE_RECORDING = 3
_MAX_RECORDINGS = 8
# Inverse-dynamics and center-of-mass columns are refreshed from the link poses of the last step or
# kinematic update, so they are read through a session and never replayed.
_NOT_REPLAYED: frozenset[str] = frozenset(
    {
        "jacobian",
        "massMatrix",
        "coriolisForce",
        "gravityForce",
        "centroidalMomentum",
        "centerOfMassWorld",
        "centerOfMassLocal",
    }
)
# Commits on the simulation device and session releases are not waited for one by one; their
# outcomes are collected together, at the latest after this many.
_MAX_UNCOLLECTED = 64


def _expand_env_pattern(pattern: str, plan: cloner.ClonePlan | None) -> list[str]:
    """Expand planned world instances in world order; leave other native globs unchanged."""
    if plan is None:
        return [pattern]
    templates, starts, worlds, world_starts = cloner.path.get_world_prototype_asset_templates(
        plan, include_world_indices=True
    )
    paths = []
    for group in range(1, len(starts) - 1):
        env_ids = worlds[world_starts[group] : world_starts[group + 1]]
        for template in templates[starts[group] : starts[group + 1]]:
            matched = cloner.path.match(pattern, template)
            if matched is not None:
                paths.extend(
                    (int(env_id), template.format(env_id) + matched.suffix)
                    for env_id in env_ids
                    if fnmatchcase(str(env_id), matched.instance)
                )
    return list(dict.fromkeys(path for _, path in sorted(paths))) if paths else [pattern]


# Tensor types that cannot be written, from the attribute table.
_READ_ONLY_NAMES: frozenset[str] = frozenset(tt.name.lower() for tt, spec in SPECS.items() if not spec.writable)

# Property tensor types that are CPU-resident even on a GPU sim. Derived from the canonical
# set in ``isaaclab_ov.tensor_types`` so the two never drift.
_CPU_ONLY_NAMES: frozenset[str] = frozenset(tt.name.lower() for tt in _CPU_ONLY_TYPES)

# Structured Warp dtype for attributes whose flat trailing dimension has a fixed semantic
# layout: 7-scalar poses -> ``wp.transformf``, 6-scalar spatial vectors -> ``wp.spatial_vectorf``.
# :meth:`OvPhysxView.get_attribute` returns an array of this dtype, so callers get a typed
# ``[N, ...]`` array rather than a flat ``[N, ..., k]`` scalar one.
_ATTR_DTYPE: dict[str, Any] = {
    "articulation_root_pose": wp.transformf,
    "articulation_link_pose": wp.transformf,
    "articulation_body_com_pose": wp.transformf,
    "rigid_body_pose": wp.transformf,
    "rigid_body_com_pose": wp.transformf,
    "articulation_root_velocity": wp.spatial_vectorf,
    "articulation_link_velocity": wp.spatial_vectorf,
    "articulation_link_acceleration": wp.spatial_vectorf,
    "articulation_link_incoming_joint_force": wp.spatial_vectorf,
    "rigid_body_velocity": wp.spatial_vectorf,
    "rigid_body_acceleration": wp.spatial_vectorf,
}

# Host-side writes OVPhysX refuses for single rows, and why the rest of the write still stands.
_REFUSALS_LOGGED: dict[str, str] = {
    "linearVelocity": "a kinematic body takes no velocity",
    "angularVelocity": "a kinematic body takes no velocity",
    "jointLimit": "an axis authored without a limit cannot get one while its articulation is in a scene",
}

_WARP_SCALARS: dict[str, Any] = {"float32": wp.float32, "int32": wp.int32, "uint8": wp.uint8}
_NUMPY_SCALARS: dict[str, Any] = {"float32": np.float32, "int32": np.int32, "uint8": np.uint8}


# -----------------------------------------------------------------------------
# Pure helpers (no native simulation required)
# -----------------------------------------------------------------------------


def attribute_vocabulary() -> list[str]:
    """Return every valid attribute name (sorted lowercased ``TensorType`` members)."""
    return sorted(t.name.lower() for t in TensorType if t.name != "INVALID")


def resolve_tensor_type(name: str) -> Any:
    """Resolve a lowercased attribute name to its :class:`TensorType` member.

    Args:
        name: Lowercased enum name, e.g. ``"articulation_dof_stiffness"``.

    Returns:
        The matching :class:`TensorType` member.

    Raises:
        OvPhysxView.UnknownAttribute: If the name is not an addressable ``TensorType``.
    """
    try:
        tt = TensorType[name.upper()]
    except KeyError:
        raise OvPhysxView.UnknownAttribute(
            f"Unknown attribute {name!r}. Valid names are the lowercased TensorType members, "
            f"e.g. {attribute_vocabulary()[:4]} ... ({len(attribute_vocabulary())} total)."
        ) from None
    if tt.name == "INVALID":
        raise OvPhysxView.UnknownAttribute(f"{name!r} is not an addressable attribute.")
    return tt


def tensor_type_name(tensor_type: Any) -> str:
    """Return the canonical lowercased name of a :class:`TensorType` member."""
    return tensor_type.name.lower()


def is_read_only(name: str) -> bool:
    """Return whether an attribute name is read-only (cannot be written)."""
    return name.lower() in _READ_ONLY_NAMES


def is_cpu_only(name: str) -> bool:
    """Return whether an attribute is CPU-resident even on a GPU simulation."""
    return name.lower() in _CPU_ONLY_NAMES


def _natural_key(path: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path))


def _order_paths(paths: list[str], patterns: list[str]) -> list[str]:
    """Order matched paths by the first pattern they match, then numerically along the path.

    Same order as :func:`isaaclab_ov._clone.ordered_clone_paths`, without testing every path
    against every literal pattern.
    """
    if paths == patterns:
        return paths
    literal: dict[str, int] = {}
    globs: list[tuple[int, str]] = []
    for index, pattern in enumerate(patterns):
        if _GLOB_CHARS.search(pattern):
            globs.append((index, pattern))
        else:
            literal.setdefault(pattern, index)

    def order_key(path: str) -> tuple:
        group = literal.get(path, len(patterns))
        for index, pattern in globs:
            if index >= group:
                break
            if _glob_matches(path, pattern):
                group = index
                break
        return group, _natural_key(path)

    return sorted(paths, key=order_key)


def _scale_values(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Scale joint values row by row, leaving "no limit" values alone and never overflowing."""
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.clip(values * scale, -_FLOAT_MAX, _FLOAT_MAX)
    return np.where(np.abs(values) >= _FLOAT_MAX, values, scaled).astype(np.float32, copy=False)


def _glob_matches(path: str, pattern: str) -> bool:
    """Whether ``path`` matches a glob level by level: ``*`` stays within one path component."""
    if "**" in pattern:
        return fnmatchcase(path, pattern)
    parts = pattern.split("/")
    levels = path.split("/")
    return len(parts) == len(levels) and all(fnmatchcase(level, part) for level, part in zip(levels, parts))


def _matches(path: str, literal: set[str], globs: list[str]) -> bool:
    return path in literal or any(_glob_matches(path, pattern) for pattern in globs)


# -----------------------------------------------------------------------------
# Kernels. Device columns are gathered into, and scattered from, IsaacLab buffers on
# the device they live on; ``rows[slot]`` is the column row of an IsaacLab slot, or -1.
# -----------------------------------------------------------------------------


@wp.func
def _scale_value(value: float, scale: float) -> float:
    if wp.abs(value) >= 3.4028234e38:
        return value
    return wp.clamp(value * scale, -3.4028234e38, 3.4028234e38)


@wp.kernel(enable_backward=False)
def _gather_rows(
    src: wp.array2d(dtype=wp.float32), rows: wp.array(dtype=wp.int32), offset: int, dst: wp.array2d(dtype=wp.float32)
):
    slot, lane = wp.tid()
    row = rows[slot]
    if row >= 0:
        dst[slot, offset + lane] = src[row, lane]


@wp.kernel(enable_backward=False)
def _gather_rows_scaled(
    src: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float32),
    offset: int,
    dst: wp.array2d(dtype=wp.float32),
):
    slot, lane = wp.tid()
    row = rows[slot]
    if row >= 0:
        dst[slot, offset + lane] = _scale_value(src[row, lane], scale[slot])


@wp.kernel(enable_backward=False)
def _scatter_rows(
    src: wp.array2d(dtype=wp.float32), rows: wp.array(dtype=wp.int32), offset: int, dst: wp.array2d(dtype=wp.float32)
):
    slot, lane = wp.tid()
    row = rows[slot]
    if row >= 0:
        dst[row, lane] = src[slot, offset + lane]


@wp.kernel(enable_backward=False)
def _scatter_rows_scaled(
    src: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float32),
    offset: int,
    dst: wp.array2d(dtype=wp.float32),
):
    slot, lane = wp.tid()
    row = rows[slot]
    if row >= 0:
        dst[row, lane] = _scale_value(src[slot, offset + lane], scale[slot])


@wp.kernel(enable_backward=False)
def _mark_indices(indices: wp.array(dtype=wp.int32), marks: wp.array(dtype=wp.uint8)):
    marks[indices[wp.tid()]] = wp.uint8(1)


@wp.kernel(enable_backward=False)
def _mark_rows(
    rows: wp.array(dtype=wp.int32),
    instance_marks: wp.array(dtype=wp.uint8),
    per_instance: int,
    marks: wp.array(dtype=wp.uint8),
):
    slot = wp.tid()
    row = rows[slot]
    if row >= 0:
        marks[row] = instance_marks[slot / per_instance]


# -----------------------------------------------------------------------------
# Session plumbing shared by every view of one PhysX instance
# -----------------------------------------------------------------------------


class _PhysxContext:
    """Caches shared by the views of one ``PhysX`` instance: resolved prim paths and attribute names."""

    _registry: ClassVar[dict[int, _PhysxContext]] = {}

    def __init__(self, physx: Any) -> None:
        self.physx = physx
        self._path_strings: dict[int, str] = {}
        self._token_names: dict[int, str] = {}
        self.generation = 0
        """Counts the changes of simulated state: a step, a commit, a kinematic update. A read
        session serves reads only for the generation it was opened in."""
        self._sources: weakref.WeakSet[_Source] = weakref.WeakSet()
        self._uncollected = 0
        self._replayed: set[Any] = set()
        """Streams a recording was replayed on since the last step."""
        self.use_cuda_graph = False
        """Whether repeating reads and writes on a GPU simulation are recorded as CUDA graphs and replayed."""

    def changed(self) -> None:
        """Record that simulated state may have changed, so the next read opens a fresh session."""
        self.generation += 1

    def committed(self) -> None:
        """Record a commit whose outcome was not waited for."""
        self.generation += 1
        self.submitted()

    def submitted(self) -> None:
        """Record an operation that was not waited for, and collect outcomes when many are pending."""
        self._uncollected += 1
        if self._uncollected >= _MAX_UNCOLLECTED:
            self.collect()

    def collect(self) -> None:
        """Collect the outcome of the operations that were not waited for; a failed commit raises here."""
        if self._uncollected:
            self._uncollected = 0
            self.physx.wait_all()

    def flush(self) -> None:
        """End every open write session and collect outcomes, before the simulation advances."""
        for source in tuple(self._sources):
            source.end_write()
        self.collect()
        if self._replayed:
            # A replayed read must have finished before the simulation steps.
            for stream in self._replayed:
                wp.synchronize_stream(stream)
            self._replayed.clear()

    def restructured(self) -> None:
        """Record a change that recordings do not follow: every read and write is recorded again."""
        self.generation += 1
        for source in tuple(self._sources):
            source.end_recordings()

    @classmethod
    def of(cls, physx: Any) -> _PhysxContext:
        context = cls._registry.get(id(physx))
        if context is None or context.physx is not physx:
            context = cls._registry[id(physx)] = cls(physx)
        return context

    @classmethod
    def discard(cls, physx: Any) -> None:
        context = cls._registry.get(id(physx))
        if context is not None and context.physx is physx:
            del cls._registry[id(physx)]

    def path_string(self, dictionary: Any, raw_id: int) -> str:
        """Resolve a prim handle to its path string, once per handle."""
        path = self._path_strings.get(raw_id)
        if path is None:
            import ovstage

            path = self._path_strings[raw_id] = dictionary.path_to_string(ovstage.PrimPath(raw_id))
        return path

    def attribute_name(self, dictionary: Any, token: Any) -> str:
        """Resolve a group's attribute token to its name, once per token."""
        name = self._token_names.get(token.raw_id)
        if name is None:
            name = self._token_names[token.raw_id] = dictionary.token_to_string(token)
        return name

    @staticmethod
    def row_ids(dictionary: Any, group: Any) -> np.ndarray:
        """Return the prim handle of every row of a fetched group."""
        paths = dictionary.get_paths(group.prim_list)
        ids = np.fromiter((path.raw_id for path in paths), dtype=np.uint64, count=len(paths))
        return ids[group.prim_offset : group.prim_offset + group.prim_count]

    def snapshot(self, query: Any, names: list[str]) -> dict[str, list[tuple[np.ndarray, Any]]]:
        """Read columns once and return host copies: per attribute, ``(row prim handles, values)`` per group.

        ``values`` is one array for a fixed group and a list of arrays, one per row, for an array group.
        """
        columns: dict[str, list[tuple[np.ndarray, Any]]] = {name: [] for name in names}
        dictionary = query.dictionary
        result = self.physx.read(query, names).wait()
        try:
            while (group := result.fetch_next().wait()) is not None:
                if group.is_delete or not group.tensors:
                    continue
                name = self.attribute_name(dictionary, group.attribute)
                ids = self.row_ids(dictionary, group)
                if group.is_array:
                    values: Any = [np.array(tensor.numpy()) for tensor in group.tensors]
                else:
                    values = np.array(group.tensors[0].numpy())
                columns.setdefault(name, []).append((ids, values))
                del group
        finally:
            result.close()
        return columns


def _prim_handles(raw_ids: np.ndarray) -> list[Any]:
    import ovstage

    return [ovstage.PrimPath(int(raw_id)) for raw_id in raw_ids]


class _RowMap:
    """Where each IsaacLab slot of a tensor finds its row in one column, and the reverse for masks."""

    __slots__ = ("rows", "valid", "row_count", "covers_all_rows", "_device_rows", "_row_marks", "_covered")

    def __init__(self, rows: np.ndarray, row_count: int) -> None:
        self.rows = rows
        """Column row of each slot, or -1 when the column has no row for it."""
        mapped = rows >= 0
        self.valid: np.ndarray | None = None if bool(mapped.all()) else mapped
        """Boolean mask of the slots that have a row; ``None`` when every slot has one."""
        self.row_count = row_count
        covered = np.zeros(row_count, dtype=np.uint8)
        covered[rows[mapped]] = 1
        self._covered = covered
        self.covers_all_rows = bool(covered.all())
        """Whether every row of the column belongs to a slot (an unmasked commit touches only our rows)."""
        self._device_rows: dict[str, wp.array] = {}
        self._row_marks: dict[str, wp.array] = {}

    def rows_on(self, device: Any) -> wp.array:
        key = str(device)
        rows = self._device_rows.get(key)
        if rows is None:
            rows = self._device_rows[key] = wp.array(self.rows, dtype=wp.int32, device=device)
        return rows

    def row_marks_on(self, device: Any) -> wp.array:
        """A reusable ``uint8`` row-mask buffer on ``device``."""
        key = str(device)
        marks = self._row_marks.get(key)
        if marks is None:
            marks = self._row_marks[key] = wp.array(self._covered, dtype=wp.uint8, device=device)
        return marks

    def covered_rows(self) -> np.ndarray:
        return self._covered


class _Source:
    """One kept query over the objects of one type that a family of tensors addresses.

    ``slot_ids[slot]`` is the prim handle whose row serves an IsaacLab slot (0 for none);
    ``slot_axis[slot]`` is, for joint columns, the slot's ordinal among its joint's rows;
    ``slot_tokens[slot]`` is, for tendon columns, the tendon's instance-name token.
    """

    def __init__(
        self,
        context: _PhysxContext,
        object_type: SimObjectType,
        select_ids: np.ndarray,
        slot_ids: np.ndarray,
        *,
        slot_axis: np.ndarray | None = None,
        slot_tokens: np.ndarray | None = None,
        link_kind: bool = False,
    ) -> None:
        self._context = context
        self.object_type = object_type
        self._select_ids = select_ids
        self.slot_ids = slot_ids
        self.slot_axis = slot_axis
        self.slot_tokens = slot_tokens
        self.link_kind = link_kind
        """Whether the rows are articulation links addressed through a body view."""
        self._query: Any = None
        self._closed = False
        self._maps: dict[tuple, _RowMap] = {}
        # Open read session: (generation, attribute names, result, columns by name).
        self._read: tuple | None = None
        self._read_round = 0
        self._read_recent: dict[str, int] = {}
        self._group_counts: dict[tuple, int] = {}
        # Recorded reads of the tensors on this source: (graph, result, stream, query, groups), and
        # the handles that own them.
        self._read_recordings: list[tuple] = []
        self._read_recorders: weakref.WeakSet[Any] = weakref.WeakSet()
        # Recorded writes by key: (graph, session, stream, plan, query), and how often each write
        # that may be recorded next has been seen.
        self._write_recordings: dict[tuple, tuple] = {}
        self._write_seen: dict[tuple, int] = {}
        self._write_recording_refused = False
        # Open write session: (session, unfilled groups by name).
        self._write: tuple | None = None
        self._write_round = 0
        self._write_recent: dict[str, int] = {}
        context._sources.add(self)

    @property
    def query(self) -> Any:
        if self._query is None:
            if self._closed:
                raise OvPhysxView.OvPhysxViewError("The view this attribute belongs to is closed.")
            self._query = self._context.physx.query(
                self.object_type, prim_paths=_prim_handles(self._select_ids), metadata=False
            ).wait()
        return self._query

    def close(self) -> None:
        self._closed = True
        self.end_recordings()
        self.end_read()
        self.end_write()
        self._maps.clear()
        query, self._query = self._query, None
        if query is not None:
            query.close()

    def end_recordings(self) -> None:
        """Stop replaying every recorded read and write of this source and release their sessions."""
        recordings, self._read_recordings = self._read_recordings, []
        for binding in tuple(self._read_recorders):
            binding._forget_read_recordings()
        for _, result, stream, query, groups in recordings:
            wp.synchronize_stream(stream)
            groups.clear()
            result.close()
            query.close()
            self._context.submitted()
        self.end_write_recording()

    def read(self, names: list[str]) -> dict[str, list[tuple[Any, _RowMap]]]:
        """Return the current columns of ``names``: per attribute, ``(column, row map)`` for each group.

        One read session serves every attribute requested on this source until simulated state
        changes. A session is opened with the attributes requested during the previous session as
        well, so the attributes a control loop reads one after the other share a session from the
        second step on. The columns are valid until the next call or :meth:`end_read`.
        """
        context = self._context
        generation = context.generation
        session = self._read
        if session is not None and session[0] == generation and session[1].issuperset(names):
            for name in names:
                self._read_recent[name] = self._read_round
            return session[3]
        self._read_round = current = self._read_round + 1
        recent = self._read_recent
        for name in names:
            recent[name] = current
        wanted = [name for name, seen in recent.items() if seen >= current - 1]
        if len(wanted) != len(recent):
            self._read_recent = {name: recent[name] for name in wanted}
        if session is not None:
            if not session[1].issuperset(wanted):
                # The next read asks for more than this one: the work still reading this one's
                # columns must finish before they are released.
                for device in {str(column.device) for groups in session[3].values() for column, _ in groups}:
                    if device != "cpu":
                        wp.synchronize_device(device)
            self.end_read()
        query = self.query
        result = context.physx.read(query, wanted).wait()
        columns: dict[str, list[tuple[Any, _RowMap]]] = {}
        try:
            dictionary = query.dictionary
            for group in self._fetch_groups(result, ("read", *wanted)):
                if group.is_delete or not group.tensors:
                    continue
                name = context.attribute_name(dictionary, group.attribute)
                columns.setdefault(name, []).append((group.tensors[0], self.row_map(group)))
            group = None
        except BaseException:
            columns.clear()
            result.close()
            raise
        self._read = (generation, frozenset(wanted), result, columns)
        return columns

    def _fetch_groups(self, opened: Any, key: tuple) -> list[Any]:
        """Fetch every group of an open session.

        The first session with a given set of attributes fetches group by group. Later ones ask for
        all groups at once and wait once, which saves a round trip per group.
        """
        expected = self._group_counts.get(key)
        groups: list[Any] = []
        if expected is not None:
            operations = [opened.fetch_next() for _ in range(expected + 1)]
            self._context.physx.wait_all()
            self._context._uncollected = 0
            ended = False
            for operation in operations:
                group = operation.result
                if group is None:
                    ended = True
                else:
                    groups.append(group)
            operations.clear()
            if ended:
                self._group_counts[key] = len(groups)
                return groups
        while (group := opened.fetch_next().wait()) is not None:
            groups.append(group)
        self._group_counts[key] = len(groups)
        return groups

    def end_read(self) -> None:
        """Close the open read session; its columns are invalid afterwards."""
        session, self._read = self._read, None
        if session is not None:
            session[3].clear()
            session[2].close()
            self._context.submitted()

    def write_recorded(
        self, key: tuple, items: list[tuple[Any, wp.array]], indices: Any | None = None, mask: Any | None = None
    ) -> bool:
        """Apply whole-tensor writes by replaying their recording; return whether that was done.

        ``items`` are ``(handle, source buffer)`` pairs on this source; ``key`` identifies the handles,
        the buffers and whether the write selects instances. The write is recorded as one CUDA graph
        (fill every column from its buffer, then commit it, through a row mask if instances are
        selected) once it has been requested a few times with the same buffers. Until then, and
        whenever recording is refused, the caller writes the items through a session.
        """
        recording = self._write_recordings.get(key)
        if recording is None:
            if self._write_recording_refused or len(self._write_recordings) >= _MAX_RECORDINGS:
                return False
            if len(self._write_seen) > 4 * _MAX_RECORDINGS:
                self._write_seen.clear()
            seen = self._write_seen[key] = self._write_seen.get(key, 0) + 1
            if seen < _WRITES_BEFORE_RECORDING:
                return False
            recording = self._record_write(key, items, indices is not None or mask is not None)
            if recording is None:
                return False
        graph, _, stream, plan, _ = recording
        if indices is not None or mask is not None:
            # The recorded commits read their row masks at each replay: fill them for this selection.
            for binding, _, _, row_map, group in plan:
                binding._row_marks_on_device(row_map, indices, mask, group.tensors[0].device)
        wp.capture_launch(graph, stream=stream)
        self._context.generation += 1
        self._context._replayed.add(stream)
        return True

    def _record_write(self, key: tuple, items: list[tuple[Any, wp.array]], masked: bool) -> tuple | None:
        context = self._context
        physx = context.physx
        device = items[0][1].device
        stream = wp.get_stream(device)
        self.end_write()
        names = [name for binding, _ in items for name in binding._names]
        owner = {name: (binding, index, src) for binding, src in items for index, name in enumerate(binding._names)}
        query = session = None
        plan: list[tuple] = []
        try:
            if len(owner) != len(names):
                raise RuntimeError("an attribute is written twice in the batch")
            # A recording stays bound to its session and that session's columns, so it gets a query
            # of its own: no other session ever shares columns with it.
            query = physx.query(self.object_type, prim_paths=_prim_handles(self._select_ids), metadata=False).wait()
            session = physx.write(query, names).wait()
            while (group := session.fetch_next().wait()) is not None:
                if not group.tensors:
                    continue
                binding, index, src = owner[names[group.attribute_index]]
                column = group.tensors[0]
                ids = context.row_ids(query.dictionary, group)
                row_map = _RowMap(self._build_rows(ids, None), len(ids))
                if not column.device.is_cuda or not (masked or row_map.covers_all_rows):
                    raise RuntimeError("a column is in CPU memory or holds rows of other objects")
                # Everything the fill needs on the device exists before the recording starts.
                row_map.rows_on(column.device)
                row_map.row_marks_on(column.device)
                binding._inverse_scale_on(index, column.device)
                plan.append((binding, index, binding._device_buffer(src, column.device, "source"), row_map, group))
            if len(plan) != len(names):
                raise RuntimeError("the write did not return one group per attribute")
            physx.wait_all()  # nothing released earlier may run inside the recording
            context._uncollected = 0
            with wp.ScopedCapture(device=device, stream=stream) as recording:
                for binding, index, src, row_map, group in plan:
                    column = group.tensors[0]
                    binding._scatter_on_device(src, row_map, index, column)
                    marks = row_map.row_marks_on(column.device) if masked else None
                    session.commit(group, cuda_stream=int(stream.cuda_stream), mask=marks).wait()
        except Exception as error:
            plan.clear()
            for opened in (session, query):
                if opened is not None:
                    opened.close()
                    context.submitted()
            self._write_recording_refused = True
            logger.info("Writes of %s are not recorded as a CUDA graph: %s", self.object_type.name, error)
            return None
        recorded = self._write_recordings[key] = (recording.graph, session, stream, plan, query)
        return recorded

    def end_write_recording(self) -> None:
        """Stop replaying the recorded writes and release their sessions."""
        recordings, self._write_recordings = self._write_recordings, {}
        self._write_seen.clear()
        for _, session, stream, plan, query in recordings.values():
            wp.synchronize_stream(stream)
            plan.clear()
            session.close()
            query.close()
            self._context.submitted()

    def write_groups(self, names: list[str]) -> tuple[Any, list[tuple[int, Any]]]:
        """Return the open write session and the unfilled groups of ``names`` as ``(index in names, group)``.

        One write session serves the attributes written on this source until one of them is written
        a second time or the simulation advances. It is opened with the attributes written during the
        previous session as well. A group can be committed once; a group never committed is discarded.
        """
        entry = self._write
        if entry is None or not all(name in entry[1] for name in names):
            self.end_write()
            self._write_round = current = self._write_round + 1
            recent = self._write_recent
            for name in names:
                recent[name] = current
            wanted = [name for name, seen in recent.items() if seen >= current - 1]
            if len(wanted) != len(recent):
                self._write_recent = {name: recent[name] for name in wanted}
            try:
                entry = self._open_write(wanted)
            except Exception:
                if wanted == list(names):
                    raise
                # An attribute written earlier is refused now: write only what this call asks for.
                self._write_recent = {name: current for name in names}
                entry = self._open_write(list(names))
            self._write = entry
        current = self._write_round
        groups: list[tuple[int, Any]] = []
        for index, name in enumerate(names):
            self._write_recent[name] = current
            groups.extend((index, group) for group in entry[1].pop(name, ()))
        return entry[0], groups

    def _open_write(self, wanted: list[str]) -> tuple[Any, dict[str, list[Any]]]:
        session = self._context.physx.write(self.query, wanted).wait()
        groups: dict[str, list[Any]] = {}
        try:
            for group in self._fetch_groups(session, ("write", *wanted)):
                if group.tensors:
                    groups.setdefault(wanted[group.attribute_index], []).append(group)
            group = None
        except BaseException:
            groups.clear()
            session.close()
            raise
        return session, groups

    def end_write(self) -> None:
        """Close the open write session, discarding the groups that were not committed."""
        entry, self._write = self._write, None
        if entry is not None:
            entry[1].clear()
            entry[0].close()
            self._context.submitted()

    def row_map(self, group: Any, row_tokens: np.ndarray | None = None) -> _RowMap:
        """Return the slot-to-row map of a fetched group, building it the first time its prim list is seen."""
        key = (group.prim_list.raw_id, group.prim_offset, group.prim_count)
        row_map = self._maps.get(key)
        if row_map is None:
            ids = self._context.row_ids(self.query.dictionary, group)
            row_map = self._maps[key] = _RowMap(self._build_rows(ids, row_tokens), len(ids))
        return row_map

    def _build_rows(self, ids: np.ndarray, row_tokens: np.ndarray | None) -> np.ndarray:
        slot_ids = self.slot_ids
        rows = np.full(len(slot_ids), -1, dtype=np.int32)
        if len(ids) == 0:
            return rows
        if self.slot_tokens is not None:
            # Tendons: several rows can share a prim; the instance name tells them apart.
            if row_tokens is None or len(row_tokens) != len(ids):
                lookup = {int(prim): row for row, prim in reversed(list(enumerate(ids)))}
                for slot, prim in enumerate(slot_ids):
                    rows[slot] = lookup.get(int(prim), -1) if prim else -1
            else:
                lookup = {(int(prim), int(token)): row for row, (prim, token) in enumerate(zip(ids, row_tokens))}
                for slot, (prim, token) in enumerate(zip(slot_ids, self.slot_tokens)):
                    rows[slot] = lookup.get((int(prim), int(token)), -1) if prim else -1
            return rows
        order = np.argsort(ids, kind="stable")
        sorted_ids = ids[order]
        position = np.minimum(np.searchsorted(sorted_ids, slot_ids), len(ids) - 1)
        found = (sorted_ids[position] == slot_ids) & (slot_ids != 0)
        first = order[position].astype(np.int64)
        if self.slot_axis is not None:
            # A joint's rows are consecutive, one per unlocked axis: step from its first row.
            first = first + self.slot_axis
            inside = first < len(ids)
            found &= inside
            found[inside] &= ids[first[inside]] == slot_ids[inside]
        rows[found] = first[found]
        return rows


# -----------------------------------------------------------------------------
# Families: the objects a view addresses, resolved once per view
# -----------------------------------------------------------------------------

_ARTICULATION_METADATA = [
    "linkPath",
    "linkInboundJoint",
    "dofJointPath",
    "dofAxisIndex",
    "dofAxisKind",
    "dofJointType",
    "dofCount",
    "linkCount",
    "jointCount",
    "isFixedBase",
    "shapeCount",
    "fixedTendonCount",
    "spatialTendonCount",
    "fixedTendonRoot",
    "fixedTendonInstance",
    "spatialTendonRoot",
    "spatialTendonInstance",
]


def _leaf(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _select(context: _PhysxContext, dictionary: Any, ids: np.ndarray, patterns: list[str]) -> dict[str, int]:
    """Return ``{path: row}`` for the rows whose prim path matches one of the view's patterns."""
    literal = {pattern for pattern in patterns if not _GLOB_CHARS.search(pattern)}
    globs = [pattern for pattern in patterns if _GLOB_CHARS.search(pattern)]
    selected: dict[str, int] = {}
    for row, raw_id in enumerate(ids):
        path = context.path_string(dictionary, int(raw_id))
        if _matches(path, literal, globs):
            selected.setdefault(path, row)
    return selected


class _Family:
    """Base of the object sets a view can address."""

    count: int = 0
    prim_paths: list[str]

    def __init__(self, context: _PhysxContext) -> None:
        self._context = context
        self._sources: dict[Any, _Source] = {}

    def close(self) -> None:
        for source in self._sources.values():
            source.close()
        self._sources.clear()

    def require_uniform(self) -> None:
        """Raise unless the per-instance layout and names hold for every instance."""

    # Metadata defaults for families that are not articulations.
    dof_names: list[str] = []
    body_names: list[str] = []
    joint_names: list[str] = []
    dof_count = 0
    body_count = 1
    joint_count = 0
    is_fixed_base = False
    fixed_tendon_count = 0
    spatial_tendon_count = 0


class _ArticulationFamily(_Family):
    """The articulations matched by a view, with the layout OVPhysX reports for them."""

    def __init__(self, context: _PhysxContext, patterns: list[str], target: str) -> None:
        super().__init__(context)
        physx = context.physx
        query = physx.query(SimObjectType.ARTICULATION, metadata=False).wait()
        try:
            dictionary = query.dictionary
            columns = context.snapshot(query, _ARTICULATION_METADATA)
            roots: dict[str, int] = {}
            for ids, _ in columns["linkCount"]:
                for path, row in _select(context, dictionary, ids, patterns).items():
                    roots.setdefault(path, int(ids[row]))
            if not roots:
                raise OvPhysxView.AttributeUnavailable(f"No articulation matches {target}.")
            self.prim_paths = _order_paths(list(roots), patterns)
            self.count = len(self.prim_paths)
            self.root_ids = np.array([roots[path] for path in self.prim_paths], dtype=np.uint64)

            def column(name: str, width: int | None = None) -> np.ndarray:
                """Stack one metadata attribute over the selected articulations, padded to ``width``.

                Each value is found through its articulation's prim, because an attribute that does not
                apply to some articulations (tendons, for example) returns fewer rows and groups.
                """
                values_of: dict[int, np.ndarray] = {}
                for ids, values in columns.get(name) or ():
                    for row, raw_id in enumerate(ids):
                        values_of[int(raw_id)] = np.atleast_1d(values[row])
                picked = [values_of.get(int(raw_id), np.zeros(0, dtype=np.uint64)) for raw_id in self.root_ids]
                size = max((len(values) for values in picked), default=0) if width is None else width
                dtype = next((values.dtype for values in picked if values.size), np.uint64)
                out = np.zeros((len(picked), size), dtype=dtype)
                for index, values in enumerate(picked):
                    out[index, : min(size, len(values))] = values[:size]
                return out

            dof_counts = column("dofCount", 1)[:, 0].astype(np.int64)
            link_counts = column("linkCount", 1)[:, 0].astype(np.int64)
            structure = np.concatenate(
                [
                    dof_counts[:, None],
                    link_counts[:, None],
                    column("isFixedBase", 1).astype(np.int64),
                    column("dofJointType").astype(np.int64),
                    column("dofAxisKind").astype(np.int64),
                ],
                axis=1,
            )
            # Root tensors are one row per articulation whatever its structure. Everything laid out
            # per link, joint or tendon, and the names, need articulations of one structure.
            self._mixed = (
                f"{target} is a heterogeneous or empty view: its articulations differ in link count, "
                "degree-of-freedom count, base type or joint types. Only root tensors can be addressed."
                if (structure != structure[0]).any()
                else None
            )
            self.dof_count = int(dof_counts[0])
            self.body_count = int(link_counts[0])
            self.joint_count = int(column("jointCount", 1)[0, 0])
            self.is_fixed_base = bool(column("isFixedBase", 1)[0, 0])
            self.fixed_tendon_count = int(column("fixedTendonCount", 1)[:, 0].max())
            self.spatial_tendon_count = int(column("spatialTendonCount", 1)[:, 0].max())
            self.shape_count = int(column("shapeCount", 1)[:, 0].max())

            self.link_ids = column("linkPath", self.body_count).astype(np.uint64)
            self.dof_joint_ids = column("dofJointPath", self.dof_count).astype(np.uint64)
            self.dof_axis_index = column("dofAxisIndex", self.dof_count).astype(np.int64)
            self.dof_axis_kind = column("dofAxisKind", self.dof_count).astype(np.int64)
            dof_joint_type = column("dofJointType", self.dof_count).astype(np.int64)
            inbound = column("linkInboundJoint", self.body_count).astype(np.uint64)
            self.fixed_tendon_roots = column("fixedTendonRoot", self.fixed_tendon_count).astype(np.uint64)
            self.fixed_tendon_tokens = column("fixedTendonInstance", self.fixed_tendon_count).astype(np.uint64)
            self.spatial_tendon_roots = column("spatialTendonRoot", self.spatial_tendon_count).astype(np.uint64)
            self.spatial_tendon_tokens = column("spatialTendonInstance", self.spatial_tendon_count).astype(np.uint64)

            def name(raw_id: int) -> str:
                return _leaf(context.path_string(dictionary, int(raw_id)))

            self.body_names = [name(raw_id) for raw_id in self.link_ids[0]]
            self.joint_names = [name(raw_id) for raw_id in inbound[0] if raw_id]
            self.dof_names = [
                name(raw_id) + (f":{int(kind)}" if joint_type == 4 else "")
                for raw_id, kind, joint_type in zip(self.dof_joint_ids[0], self.dof_axis_kind[0], dof_joint_type[0])
            ]
        finally:
            query.close()

    def require_uniform(self) -> None:
        """Raise unless every articulation of the view has the same structure."""
        if self._mixed is not None:
            raise OvPhysxView.OvPhysxViewError(self._mixed)

    def per_instance(self, layout: Layout) -> int:
        if layout is not Layout.ROOT:
            self.require_uniform()
        return {
            Layout.ROOT: 1,
            Layout.LINK: self.body_count,
            Layout.DOF: self.dof_count,
            Layout.FIXED_TENDON: self.fixed_tendon_count,
            Layout.SPATIAL_TENDON: self.spatial_tendon_count,
            Layout.ROOT_SHAPE: 1,
        }[layout]

    def sources(self, layout: Layout) -> list[_Source]:
        key = Layout.ROOT if layout is Layout.ROOT_SHAPE else layout
        source = self._sources.get(key)
        if source is None:
            context = self._context
            if key is Layout.ROOT:
                source = _Source(context, SimObjectType.ARTICULATION, self.root_ids, self.root_ids)
            elif key is Layout.LINK:
                ids = self.link_ids.reshape(-1)
                source = _Source(context, SimObjectType.ARTICULATION_LINK, ids, ids)
            elif key is Layout.DOF:
                ids = self.dof_joint_ids.reshape(-1)
                source = _Source(
                    context,
                    SimObjectType.ARTICULATION_JOINT,
                    np.unique(ids[ids != 0]),
                    ids,
                    slot_axis=self.dof_axis_index.reshape(-1),
                )
            elif key is Layout.FIXED_TENDON:
                ids = self.fixed_tendon_roots.reshape(-1)
                source = _Source(
                    context,
                    SimObjectType.FIXED_TENDON,
                    np.unique(ids[ids != 0]),
                    ids,
                    slot_tokens=self.fixed_tendon_tokens.reshape(-1),
                )
            else:
                ids = self.spatial_tendon_roots.reshape(-1)
                source = _Source(
                    context,
                    SimObjectType.SPATIAL_TENDON,
                    np.unique(ids[ids != 0]),
                    ids,
                    slot_tokens=self.spatial_tendon_tokens.reshape(-1),
                )
            self._sources[key] = source
        return [source]

    def angular_dofs(self) -> np.ndarray:
        """Boolean ``[N * D]``: whether each degree of freedom is rotational (axis kinds 0 to 2)."""
        return (self.dof_axis_kind.reshape(-1) < 3) & (self.dof_joint_ids.reshape(-1) != 0)


class _BodyFamily(_Family):
    """The rigid bodies and articulation links matched by a view."""

    def __init__(self, context: _PhysxContext, patterns: list[str], target: str) -> None:
        super().__init__(context)
        physx = context.physx
        found: dict[str, tuple[bool, int, int]] = {}
        for link_kind, object_type in ((False, SimObjectType.RIGID_BODY), (True, SimObjectType.ARTICULATION_LINK)):
            query = physx.query(object_type, metadata=False).wait()
            try:
                dictionary = query.dictionary
                for ids, counts in context.snapshot(query, ["shapeCount"])["shapeCount"]:
                    for path, row in _select(context, dictionary, ids, patterns).items():
                        found.setdefault(path, (link_kind, int(ids[row]), int(counts[row])))
            finally:
                query.close()
        if not found:
            raise OvPhysxView.AttributeUnavailable(f"No rigid body or articulation link matches {target}.")
        self.prim_paths = _order_paths(list(found), patterns)
        self.count = len(self.prim_paths)
        entries = [found[path] for path in self.prim_paths]
        self._link_kind = np.array([entry[0] for entry in entries], dtype=bool)
        self._ids = np.array([entry[1] for entry in entries], dtype=np.uint64)
        self.shape_count = max(entry[2] for entry in entries)
        self.body_names = [_leaf(self.prim_paths[0])]

    def per_instance(self, layout: Layout) -> int:
        return 1

    def sources(self, layout: Layout) -> list[_Source]:
        if not self._sources:
            context = self._context
            for link_kind, object_type in ((False, SimObjectType.RIGID_BODY), (True, SimObjectType.ARTICULATION_LINK)):
                mine = self._link_kind == link_kind
                if mine.any():
                    self._sources[object_type] = _Source(
                        context, object_type, self._ids[mine], np.where(mine, self._ids, 0), link_kind=link_kind
                    )
        return list(self._sources.values())


_FAMILY_OF_LAYOUT: dict[Layout, str] = {
    Layout.BODY: "body",
    Layout.BODY_SHAPE: "body",
    Layout.ROOT: "articulation",
    Layout.ROOT_SHAPE: "articulation",
    Layout.LINK: "articulation",
    Layout.DOF: "articulation",
    Layout.FIXED_TENDON: "articulation",
    Layout.SPATIAL_TENDON: "articulation",
}


# -----------------------------------------------------------------------------
# Per-attribute handle
# -----------------------------------------------------------------------------


class AttributeBinding:
    """One packed tensor of a view: its shape, and reads and writes of the whole tensor.

    ``read`` fills a caller buffer; ``write`` applies a caller buffer, optionally to the
    instances selected by ``indices`` or ``mask``. Both take a buffer whose byte layout
    matches :attr:`shape` with the tensor's scalar type, on the device the data lives on,
    and raise the view's device, dtype, shape and read-only errors otherwise.
    """

    def __init__(self, view: OvPhysxView, tensor_type: Any, spec: Spec, family: Any) -> None:
        self._view = view
        self._context: _PhysxContext = view._context
        self._family = family
        self._spec = spec
        self.tensor_type = tensor_type
        self.count: int = family.count
        self._per_instance = family.per_instance(spec.layout)
        self._shape_layout = spec.layout in (Layout.BODY_SHAPE, Layout.ROOT_SHAPE)
        self._names = [column.name for column in spec.columns]
        self._sources: list[_Source] = family.sources(spec.layout)
        self._slots = self.count * (1 if self._shape_layout else self._per_instance)
        self.scalar_dtype = _WARP_SCALARS[spec.scalar]
        self._numpy_scalar = _NUMPY_SCALARS[spec.scalar]
        self._offsets: list[int] = []
        offset = 0
        for column in spec.columns:
            self._offsets.append(offset)
            offset += column.width
        self._width = offset
        self.device: str = "cpu"
        """Device the tensor's data lives on (``"cpu"`` for host-resident properties)."""
        self._device_views: dict[int, tuple[Any, wp.array]] = {}
        self._source_views: dict[tuple, wp.array] = {}
        self._instance_marks: dict[str, wp.array] = {}
        self._host_scale: list[np.ndarray | None] = [None] * len(spec.columns)
        self._device_scale: dict[tuple[int, str], wp.array] = {}
        self._link_shapes: tuple | None = None
        self._refusal_logged = False
        # Recorded reads by destination buffer: (graph, result, stream, query, groups).
        self._read_recordings: dict[tuple, tuple] = {}
        self._read_seen: dict[tuple, int] = {}
        self._read_recording_refused = False
        self._closed = False

        trailing: tuple[int, ...]
        if self._shape_layout:
            self._shape_count = int(family.shape_count)
            trailing = (self._shape_count,) + ((len(spec.columns),) if len(spec.columns) > 1 else ())
            self._width = self._shape_count * len(spec.columns)
        elif spec.matrix:
            trailing = ()
        else:
            trailing = (self._width,) if self._width > 1 else ()

        if spec.layout is Layout.DOF and any(column.unit is not Unit.NONE for column in spec.columns):
            angular = family.angular_dofs()
            for index, column in enumerate(spec.columns):
                if column.unit is Unit.PER_ANGLE:
                    self._host_scale[index] = np.where(angular, 1.0 / _DEG_PER_RAD, 1.0).astype(np.float32)
                elif column.unit is Unit.PER_INVERSE_ANGLE:
                    self._host_scale[index] = np.where(angular, _DEG_PER_RAD, 1.0).astype(np.float32)

        matrix_trailing = self._probe()
        if spec.matrix:
            trailing = matrix_trailing
            self._width = int(math.prod(trailing)) if trailing else 1
        middle = () if self._per_instance == 1 and spec.layout not in (Layout.LINK, Layout.DOF) else ()
        if spec.layout in (Layout.LINK, Layout.DOF, Layout.FIXED_TENDON, Layout.SPATIAL_TENDON):
            middle = (self._per_instance,)
        self.shape: tuple[int, ...] = (self.count,) + middle + trailing
        """Flat shape of the tensor with its scalar element type."""

    # -- metadata passthrough ---------------------------------------------------

    @property
    def prim_paths(self) -> list[str]:
        return list(self._family.prim_paths)

    @property
    def dof_names(self) -> list[str]:
        self._family.require_uniform()
        return list(self._family.dof_names)

    @property
    def body_names(self) -> list[str]:
        self._family.require_uniform()
        return list(self._family.body_names)

    @property
    def joint_names(self) -> list[str]:
        self._family.require_uniform()
        return list(self._family.joint_names)

    @property
    def dof_count(self) -> int:
        self._family.require_uniform()
        return self._family.dof_count

    @property
    def body_count(self) -> int:
        self._family.require_uniform()
        return self._family.body_count

    @property
    def joint_count(self) -> int:
        self._family.require_uniform()
        return self._family.joint_count

    @property
    def is_fixed_base(self) -> bool:
        self._family.require_uniform()
        return self._family.is_fixed_base

    @property
    def fixed_tendon_count(self) -> int:
        self._family.require_uniform()
        return self._family.fixed_tendon_count

    @property
    def spatial_tendon_count(self) -> int:
        self._family.require_uniform()
        return self._family.spatial_tendon_count

    def destroy(self) -> None:
        """Drop the buffers this handle cached. The view owns and releases the queries."""
        self._closed = True
        self._device_views.clear()
        self._source_views.clear()
        self._instance_marks.clear()
        self._device_scale.clear()

    # -- setup ------------------------------------------------------------------

    def _probe(self) -> tuple[int, ...]:
        """Open one session to check the columns exist for these prims and learn their layout."""
        physx = self._context.physx
        mapped = np.zeros(self._slots, dtype=bool)
        matrix_trailing: tuple[int, ...] = ()
        devices: set[str] = set()
        target = self._view._target_repr()
        for source in self._sources:
            names = self._names if self._spec.readable else self._writable_names(source)
            if not names:
                continue
            source.end_read()
            opened = (physx.read if self._spec.readable else physx.write)(source.query, names).wait()
            try:
                dictionary = source.query.dictionary
                while (group := opened.fetch_next().wait()) is not None:
                    if not group.tensors or (self._spec.readable and group.is_delete):
                        continue
                    if self._spec.readable:
                        index = self._names.index(self._context.attribute_name(dictionary, group.attribute))
                        if group.is_array:
                            raise OvPhysxView.AttributeUnavailable(
                                f"{tensor_type_name(self.tensor_type)!r} is a per-object array column, "
                                "which this handle does not pack."
                            )
                    else:
                        index = self._names.index(names[group.attribute_index])
                    tensor = group.tensors[0]
                    lanes = tuple(int(dim) for dim in tensor.shape[1:])
                    width = int(math.prod(lanes)) if lanes else 1
                    if self._spec.matrix:
                        matrix_trailing = lanes
                    elif not self._shape_layout and width != self._spec.columns[index].width:
                        raise OvPhysxView.ShapeMismatch(
                            f"OVPhysX column {self._names[index]!r} has {width} scalars per row, "
                            f"expected {self._spec.columns[index].width}."
                        )
                    devices.add(str(tensor.device))
                    row_map = source.row_map(group, self._tendon_tokens(source))
                    mapped |= self._instances_of(row_map)
                    del tensor, group
            finally:
                opened.close()
        if not mapped.any():
            raise OvPhysxView.AttributeUnavailable(
                f"Attribute {tensor_type_name(self.tensor_type)!r} is not available for {target} "
                "(OVPhysX returned no row for these prims)."
            )
        cuda = sorted(device for device in devices if device != "cpu")
        self.device = cuda[0] if cuda else "cpu"
        return matrix_trailing

    def _instances_of(self, row_map: _RowMap) -> np.ndarray:
        """Boolean per slot of this handle: whether ``row_map`` serves it."""
        if self._shape_layout or len(row_map.rows) == self._slots:
            return row_map.rows >= 0
        return np.zeros(self._slots, dtype=bool)

    def _tendon_tokens(self, source: _Source) -> np.ndarray | None:
        """Instance-name token of every tendon row, to tell apart tendons rooted at one prim."""
        if source.slot_tokens is None:
            return None
        source.end_read()
        groups = self._context.snapshot(source.query, ["tendonInstance"])["tendonInstance"]
        return groups[0][1].astype(np.uint64).reshape(-1) if len(groups) == 1 else None

    def _writable_names(self, source: _Source) -> list[str]:
        if source.link_kind:
            return [name for name in self._names if name in LINK_WRITABLE_COLUMNS]
        return self._names

    # -- buffers ----------------------------------------------------------------

    def _host_buffer(self, tensor: Any, role: str) -> np.ndarray:
        """Return ``tensor`` as a host ``[slots, width]`` array that shares its memory."""
        if isinstance(tensor, wp.array):
            if not tensor.device.is_cpu:
                raise OvPhysxView.DeviceMismatch(
                    f"{role} for {tensor_type_name(self.tensor_type)!r} must be on the CPU, where OVPhysX keeps "
                    f"this data; got {str(tensor.device)!r}. OvPhysxView does not stage between CPU and GPU."
                )
            if not tensor.is_contiguous:
                raise OvPhysxView.ShapeMismatch(f"{role} must be a contiguous array.")
            array = tensor.numpy()
        elif isinstance(tensor, np.ndarray):
            array = tensor
            if not array.flags.c_contiguous:
                raise OvPhysxView.ShapeMismatch(f"{role} must be a contiguous array.")
        else:
            raise OvPhysxView.DtypeMismatch(f"{role} must be a warp or numpy array, got {type(tensor).__name__}.")
        if array.dtype != self._numpy_scalar and not (array.dtype == np.bool_ and self._numpy_scalar is np.uint8):
            raise OvPhysxView.DtypeMismatch(
                f"{role} must have {np.dtype(self._numpy_scalar).name} scalar elements (got {array.dtype}); "
                "buffers are reinterpreted, not converted."
            )
        if array.size != self._slots * self._width:
            raise OvPhysxView.ShapeMismatch(
                f"Shape mismatch for {role}: {array.size} scalars, tensor has {self._slots * self._width} "
                f"(shape {self.shape})."
            )
        return array.reshape(self._slots, self._width)

    def _device_buffer(self, tensor: Any, device: Any, role: str, keep: bool = True) -> wp.array:
        """Return ``tensor`` as a ``float32`` ``[slots, width]`` Warp array on ``device`` sharing its memory."""
        if not isinstance(tensor, wp.array) or str(tensor.device) != str(device):
            where = str(tensor.device) if isinstance(tensor, wp.array) else "host memory"
            raise OvPhysxView.DeviceMismatch(
                f"{role} for {tensor_type_name(self.tensor_type)!r} must be on device {str(device)!r}, got "
                f"{where!r}. OvPhysxView does not stage between CPU and GPU; move the buffer yourself."
            )
        cached = self._device_views.get(id(tensor))
        if cached is not None and cached[0]() is tensor and cached[1].ptr == tensor.ptr:
            return cached[1]
        scalar = getattr(tensor.dtype, "_wp_scalar_type_", tensor.dtype)
        if scalar is not wp.float32:
            raise OvPhysxView.DtypeMismatch(
                f"{role} must have float32 scalar elements (got dtype"
                f" {getattr(tensor.dtype, '__name__', tensor.dtype)}); buffers are reinterpreted, not converted."
            )
        if not tensor.is_contiguous:
            raise OvPhysxView.ShapeMismatch(f"{role} must be a contiguous array.")
        scalars = tensor.size * wp.types.type_size_in_bytes(tensor.dtype) // 4
        if scalars != self._slots * self._width:
            raise OvPhysxView.ShapeMismatch(
                f"Shape mismatch for {role}: {scalars} scalars, tensor has {self._slots * self._width} "
                f"(shape {self.shape})."
            )
        if tensor.dtype == wp.float32 and tuple(tensor.shape) == (self._slots, self._width):
            return tensor
        view = wp.array(
            ptr=tensor.ptr, shape=(self._slots, self._width), dtype=wp.float32, device=tensor.device, copy=False
        )
        if keep:
            # Remembered for as long as the caller's buffer lives, so a buffer read every step is
            # reinterpreted once. The entry goes away with the buffer.
            key = id(tensor)
            views = self._device_views
            views[key] = (weakref.ref(tensor, lambda _, key=key, views=views: views.pop(key, None)), view)
        return view

    def _column_buffer(self, tensor: wp.array) -> wp.array:
        """Return a device column as a ``float32`` ``[rows, width]`` array (columns of one scalar are 1-D)."""
        if tensor.ndim == 2 and tensor.dtype == wp.float32:
            return tensor
        key = (tensor.ptr, tuple(tensor.shape))
        view = self._source_views.get(key)
        if view is None:
            if len(self._source_views) > 8:
                self._source_views.clear()
            rows = int(tensor.shape[0])
            width = (tensor.size * wp.types.type_size_in_bytes(tensor.dtype) // 4) // max(rows, 1)
            view = self._source_views[key] = wp.array(
                ptr=tensor.ptr, shape=(rows, width), dtype=wp.float32, device=tensor.device, copy=False
            )
        return view

    def _scale_on(self, index: int, device: Any) -> wp.array | None:
        host = self._host_scale[index]
        if host is None:
            return None
        key = (index, str(device))
        scale = self._device_scale.get(key)
        if scale is None:
            scale = self._device_scale[key] = wp.array(host, dtype=wp.float32, device=device)
        return scale

    def _inverse_scale_on(self, index: int, device: Any) -> wp.array | None:
        """The factor a write multiplies by: ``scale`` turns OVPhysX values into IsaacLab's, a write divides."""
        if self._host_scale[index] is None:
            return None
        key = (-1 - index, str(device))
        inverse = self._device_scale.get(key)
        if inverse is None:
            inverse = self._device_scale[key] = wp.array(1.0 / self._host_scale[index], dtype=wp.float32, device=device)
        return inverse

    # -- read -------------------------------------------------------------------

    def read(self, tensor: Any, *, keep_view: bool = True) -> None:
        """Fill ``tensor`` with the current values of the whole tensor.

        Args:
            tensor: Destination buffer.
            keep_view: Whether to remember how ``tensor`` is reinterpreted, which pays off for a
                buffer that is filled every step. Pass ``False`` for a buffer used once.
        """
        if not self._spec.readable:
            raise OvPhysxView.OvPhysxViewError(
                f"Attribute {tensor_type_name(self.tensor_type)!r} is write-only and cannot be read."
            )
        if (
            keep_view
            and self._context.use_cuda_graph
            and self.device != "cpu"
            and isinstance(tensor, wp.array)
            and str(tensor.device) == self.device
            and self._read_recorded(tensor)
        ):
            return
        host: np.ndarray | None = None
        names = self._names
        for source in self._sources:
            columns = source.read(names)
            for index, name in enumerate(names):
                for column, row_map in columns.get(name, ()):
                    if column.device.is_cuda:
                        self._gather_on_device(
                            column,
                            row_map,
                            index,
                            self._device_buffer(tensor, column.device, "destination", keep_view),
                        )
                    else:
                        if host is None:
                            host = self._host_buffer(tensor, "destination")
                        self._gather_on_host(column.numpy(), row_map, index, host)
            column = None

    def _read_recorded(self, tensor: wp.array) -> bool:
        """Fill ``tensor`` by replaying the recording made for it; return whether that was done.

        The second read into the same buffer is recorded as one CUDA graph: the OVPhysX read of this
        tensor's columns and the kernels that gather them into the buffer. Later reads launch it.
        """
        key = (id(tensor), tensor.ptr, tensor.size)
        recording = self._read_recordings.get(key)
        if recording is None:
            if self._read_recording_refused or len(self._read_recordings) >= _MAX_RECORDINGS:
                return False
            if len(self._read_seen) > 4 * _MAX_RECORDINGS:
                self._read_seen.clear()
            seen = self._read_seen[key] = self._read_seen.get(key, 0) + 1
            if seen < _READS_BEFORE_RECORDING:
                return False
            recording = self._record_read(key, tensor)
            if recording is None:
                return False
        wp.capture_launch(recording[0], stream=recording[2])
        self._context._replayed.add(recording[2])
        return True

    def _record_read(self, key: tuple, tensor: wp.array) -> tuple | None:
        spec, names = self._spec, self._names
        context = self._context
        physx = context.physx
        query = result = None
        groups: list[Any] = []
        try:
            if len(self._sources) != 1 or self._shape_layout or self._sources[0].slot_tokens is not None:
                raise RuntimeError("the tensor is not gathered row by row from one object type")
            if spec.matrix or any(name in _NOT_REPLAYED for name in names):
                raise RuntimeError("its columns follow the last kinematic update, not the current state")
            source = self._sources[0]
            device = wp.get_device(self.device)
            stream = wp.get_stream(device)
            dst = self._device_buffer(tensor, device, "destination")
            # A recording stays bound to its read and that read's columns, so it gets a query of its
            # own: no other session ever shares columns with it.
            query = physx.query(source.object_type, prim_paths=_prim_handles(source._select_ids), metadata=False).wait()
            dictionary = query.dictionary
            # One plain read first: it allocates the device columns and row lists the recorded read
            # reuses, and tells where each row goes. Everything the gathers need on the device exists
            # before the recording starts.
            maps: dict[tuple, _RowMap] = {}
            prepared = physx.read(query, names).wait()
            try:
                while (group := prepared.fetch_next().wait()) is not None:
                    if group.is_delete or not group.tensors:
                        continue
                    column = group.tensors[0]
                    if not column.device.is_cuda:
                        raise RuntimeError("a column is in CPU memory")
                    ids = context.row_ids(dictionary, group)
                    row_map = _RowMap(source._build_rows(ids, None), len(ids))
                    row_map.rows_on(column.device)
                    index = names.index(context.attribute_name(dictionary, group.attribute))
                    self._scale_on(index, column.device)
                    maps[(index, group.prim_list.raw_id, group.prim_offset, group.prim_count)] = row_map
                    del column, group
            finally:
                prepared.close()
            if not maps:
                raise RuntimeError("the read returned no rows")
            physx.wait_all()  # nothing released earlier may run inside the recording
            context._uncollected = 0
            with wp.ScopedCapture(device=device, stream=stream) as recording:
                result = physx.read(query, names, cuda_stream=int(stream.cuda_stream)).wait()
                while (group := result.fetch_next().wait()) is not None:
                    if group.is_delete or not group.tensors:
                        continue
                    index = names.index(context.attribute_name(dictionary, group.attribute))
                    row_map = maps[(index, group.prim_list.raw_id, group.prim_offset, group.prim_count)]
                    self._gather_on_device(group.tensors[0], row_map, index, dst)
                    groups.append(group)
            if len(groups) != len(maps):
                raise RuntimeError("the recorded read returned other groups than the plain one")
            group = None
        except Exception as error:
            groups.clear()
            for opened in (result, query):
                if opened is not None:
                    opened.close()
                    context.submitted()
            self._read_recording_refused = True
            logger.info("Reads of %s are not recorded as a CUDA graph: %s", tensor_type_name(self.tensor_type), error)
            return None
        # The row maps stay with the recording: its kernels read their device arrays at every replay.
        groups.append(maps)
        recorded = self._read_recordings[key] = (recording.graph, result, stream, query, groups)
        source._read_recordings.append(recorded)
        source._read_recorders.add(self)
        return recorded

    def _forget_read_recordings(self) -> None:
        """Drop the recorded reads; the source that owns their sessions releases them."""
        self._read_recordings.clear()
        self._read_seen.clear()

    def _gather_on_device(self, column: wp.array, row_map: _RowMap, index: int, dst: wp.array) -> None:
        if self._shape_layout:
            raise OvPhysxView.DeviceMismatch("Per-shape columns are expected in CPU memory.")
        src = self._column_buffer(column)
        width = self._width if self._spec.matrix else self._spec.columns[index].width
        scale = self._scale_on(index, column.device)
        rows = row_map.rows_on(column.device)
        if scale is None:
            wp.launch(
                _gather_rows,
                dim=(self._slots, width),
                inputs=[src, rows, self._offsets[index]],
                outputs=[dst],
                device=column.device,
            )
        else:
            wp.launch(
                _gather_rows_scaled,
                dim=(self._slots, width),
                inputs=[src, rows, scale, self._offsets[index]],
                outputs=[dst],
                device=column.device,
            )

    def _gather_on_host(self, column: np.ndarray, row_map: _RowMap, index: int, dst: np.ndarray) -> None:
        src = column.reshape(column.shape[0], -1)
        rows, valid = row_map.rows, row_map.valid
        if self._shape_layout:
            lanes = len(self._spec.columns)
            shapes = min(self._shape_count, src.shape[1])
            packed = dst.reshape(self.count, self._shape_count, lanes)
            if valid is None:
                packed[:, :shapes, index] = src[rows, :shapes]
                packed[:, shapes:, index] = 0
            else:
                packed[valid, :shapes, index] = src[rows[valid], :shapes]
                packed[valid, shapes:, index] = 0
            return
        offset = self._offsets[index]
        width = self._width if self._spec.matrix else self._spec.columns[index].width
        scale = self._host_scale[index]
        if valid is None:
            values = src[rows, :width]
            dst[:, offset : offset + width] = values if scale is None else _scale_values(values, scale[:, None])
        else:
            values = src[rows[valid], :width]
            dst[valid, offset : offset + width] = values if scale is None else _scale_values(values, scale[valid, None])

    # -- write ------------------------------------------------------------------

    def write(self, tensor: Any, indices: Any | None = None, mask: Any | None = None) -> None:
        """Apply ``tensor`` to the simulation, for every instance or for those ``indices`` / ``mask`` select.

        ``tensor`` always holds the whole tensor; ``indices`` are instance rows and ``mask`` is a
        boolean per instance. If both are given, ``mask`` wins.
        """
        if not self._spec.writable:
            raise OvPhysxView.ReadOnlyAttribute(
                f"Attribute {tensor_type_name(self.tensor_type)!r} is read-only and cannot be written."
            )
        if self._spec.layout is Layout.ROOT_SHAPE:
            self._write_articulation_shapes(tensor, indices, mask)
            return
        if self._spec.layout is Layout.LINK and not all(name in LINK_WRITABLE_COLUMNS for name in self._names):
            raise OvPhysxView.ReadOnlyAttribute(
                f"Attribute {tensor_type_name(self.tensor_type)!r} cannot be written: OVPhysX derives the state "
                "of articulation links from the root and the joints."
            )
        context = self._context
        host: np.ndarray | None = None
        selection: np.ndarray | None | bool = False
        if mask is not None and hasattr(mask, "shape") and int(np.prod(mask.shape)) != self.count:
            raise OvPhysxView.ShapeMismatch(
                f"mask has {int(np.prod(mask.shape))} entries, the view has {self.count} instances."
            )
        sources = self._sources
        if (
            context.use_cuda_graph
            and self.device != "cpu"
            and len(sources) == 1
            and not sources[0].link_kind
            and isinstance(tensor, wp.array)
            and str(tensor.device) == self.device
        ):
            # A write of the same buffer that repeats every step is replayed from its recording.
            key = ((id(self), id(tensor), tensor.ptr, tensor.size), indices is not None or mask is not None)
            if sources[0].write_recorded(key, [(self, tensor)], indices, mask):
                return
        if len(sources) > 1 or sources[0].link_kind:
            # A body view can hold articulation links, which take no pose or velocity. Decide before
            # anything is committed: the write is refused only if it selects such a link.
            writable = []
            for source in sources:
                if len(self._writable_names(source)) == len(self._names):
                    writable.append(source)
                    continue
                selection = self._host_selection(indices, mask)
                links = source.slot_ids != 0
                if selection is None or bool((links & selection).any()):
                    raise OvPhysxView.ReadOnlyAttribute(
                        f"Attribute {tensor_type_name(self.tensor_type)!r} cannot be written on articulation "
                        f"links ({self._view._target_repr()} selects at least one); write it through the "
                        "articulation."
                    )
            sources = writable
        for source in sources:
            names = self._names
            session, groups = source.write_groups(names)
            try:
                for index, group in groups:
                    column = group.tensors[0]
                    row_map = source.row_map(group)
                    if column.device.is_cuda:
                        device = column.device
                        src = self._device_buffer(tensor, device, "source")
                        self._scatter_on_device(src, row_map, index, column)
                        marks = self._row_marks_on_device(row_map, indices, mask, device)
                        stream = wp.get_stream(device).cuda_stream
                        # The commit runs on the stream the fill was queued on, behind it.
                        if stream:
                            operation = session.commit(group, cuda_stream=int(stream), mask=marks)
                        else:
                            with wp.ScopedDevice(device):
                                operation = session.commit(group, cuda_stream=1, mask=marks)
                        context.committed()
                        continue
                    if host is None:
                        host = self._host_buffer(tensor, "source")
                    if selection is False:
                        selection = self._host_selection(indices, mask)
                    self._scatter_on_host(host, row_map, index, column.numpy())
                    marks = self._row_marks_on_host(row_map, selection)
                    operation = session.commit(group, mask=marks)
                    context.changed()
                    try:
                        operation.wait()
                    except Exception:
                        # OVPhysX reports a row it refuses for the whole commit, after applying the other
                        # rows. The refusals listed in _REFUSALS_LOGGED name values that cannot apply to
                        # that row, so they are logged once and the write of the other rows stands.
                        if names[index] not in _REFUSALS_LOGGED:
                            raise
                        if not self._refusal_logged:
                            self._refusal_logged = True
                            warnings.warn(
                                f"OVPhysX refused part of a {names[index]!r} write for {self._view._target_repr()} "
                                f"({_REFUSALS_LOGGED[names[index]]}); the other rows were written.",
                                UserWarning,
                                stacklevel=4,
                            )
            finally:
                column = group = None
                groups.clear()
        if "disableSimulation" in self._names:
            # Recordings do not follow a body leaving or entering the simulation.
            context.restructured()

    def _scatter_on_device(self, src: wp.array, row_map: _RowMap, index: int, column: wp.array) -> None:
        dst = self._column_buffer(column)
        width = self._spec.columns[index].width
        scale = self._scale_on(index, column.device)
        rows = row_map.rows_on(column.device)
        if scale is None:
            wp.launch(
                _scatter_rows,
                dim=(self._slots, width),
                inputs=[src, rows, self._offsets[index]],
                outputs=[dst],
                device=column.device,
            )
        else:
            inverse = self._inverse_scale_on(index, column.device)
            wp.launch(
                _scatter_rows_scaled,
                dim=(self._slots, width),
                inputs=[src, rows, inverse, self._offsets[index]],
                outputs=[dst],
                device=column.device,
            )

    def _scatter_on_host(self, src: np.ndarray, row_map: _RowMap, index: int, column: np.ndarray) -> None:
        dst = column.reshape(column.shape[0], -1)
        rows, valid = row_map.rows, row_map.valid
        if self._shape_layout:
            lanes = len(self._spec.columns)
            shapes = min(self._shape_count, dst.shape[1])
            packed = src.reshape(self.count, self._shape_count, lanes)
            if valid is None:
                dst[rows, :shapes] = packed[:, :shapes, index]
            else:
                dst[rows[valid], :shapes] = packed[valid, :shapes, index]
            return
        offset = self._offsets[index]
        width = self._spec.columns[index].width
        scale = self._host_scale[index]
        if valid is None:
            values = src[:, offset : offset + width]
            dst[rows, :width] = values if scale is None else _scale_values(values, 1.0 / scale[:, None])
        else:
            values = src[valid, offset : offset + width]
            dst[rows[valid], :width] = values if scale is None else _scale_values(values, 1.0 / scale[valid, None])

    def _host_selection(self, indices: Any | None, mask: Any | None) -> np.ndarray | None:
        """Boolean per instance from ``indices`` / ``mask``, or ``None`` for every instance."""
        if mask is not None:
            values = mask.numpy() if isinstance(mask, wp.array) else np.asarray(mask)
            return values.astype(bool).reshape(-1)
        if indices is None:
            return None
        values = (indices.numpy() if isinstance(indices, wp.array) else np.asarray(indices)).reshape(-1)
        values = values.astype(np.int64)
        if values.size and (values.min() < 0 or values.max() >= self.count):
            raise OvPhysxView.ShapeMismatch(
                f"indices must be in [0, {self.count}); got values from {values.min()} to {values.max()}."
            )
        selection = np.zeros(self.count, dtype=bool)
        selection[values] = True
        return selection

    def _row_marks_on_host(self, row_map: _RowMap, selection: np.ndarray | None) -> np.ndarray | None:
        if selection is None:
            return None if row_map.covers_all_rows else row_map.covered_rows()
        marks = np.zeros(row_map.row_count, dtype=np.uint8)
        per_slot = selection if self._shape_layout else np.repeat(selection, self._per_instance)
        mapped = row_map.rows >= 0
        marks[row_map.rows[mapped]] = per_slot[mapped]
        return marks

    def _row_marks_on_device(
        self, row_map: _RowMap, indices: Any | None, mask: Any | None, device: Any
    ) -> wp.array | None:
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
            instance_marks = self._instance_marks.get(key)
            if instance_marks is None:
                instance_marks = self._instance_marks[key] = wp.zeros(self.count, dtype=wp.uint8, device=device)
            else:
                instance_marks.zero_()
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
            dim=self._slots,
            inputs=[row_map.rows_on(device), instance_marks, self._per_instance],
            outputs=[marks],
            device=device,
        )
        return marks

    # -- articulation shape properties: read per articulation, written per link ---

    def _articulation_link_shapes(self) -> tuple:
        """Where each shape of each articulation lives among its links: ``(source, link row map key, ...)``."""
        if self._link_shapes is None:
            family = self._family
            source = family.sources(Layout.LINK)[0]
            source.end_read()
            counts = np.zeros(family.count * family.body_count, dtype=np.int64)
            for ids, values in self._context.snapshot(source.query, ["shapeCount"])["shapeCount"]:
                rows = source._build_rows(ids, None)
                mapped = rows >= 0
                counts[mapped] = values.reshape(-1)[rows[mapped]]
            counts = counts.reshape(family.count, family.body_count)
            first = np.cumsum(counts, axis=1) - counts
            self._link_shapes = (source, counts, first)
        return self._link_shapes

    def _write_articulation_shapes(self, tensor: Any, indices: Any | None, mask: Any | None) -> None:
        source, counts, first = self._articulation_link_shapes()
        family = self._family
        lanes = len(self._spec.columns)
        packed = self._host_buffer(tensor, "source").reshape(self.count, self._shape_count, lanes)
        selection = self._host_selection(indices, mask)
        physx = self._context.physx
        session = physx.write(source.query, self._names).wait()
        try:
            while (group := session.fetch_next().wait()) is not None:
                if not group.tensors:
                    continue
                index = group.attribute_index
                column = group.tensors[0].numpy()
                dst = column.reshape(column.shape[0], -1)
                row_map = source.row_map(group)
                rows = row_map.rows.reshape(family.count, family.body_count)
                for link in range(family.body_count):
                    link_rows = rows[:, link]
                    mapped = link_rows >= 0
                    for shape in range(int(counts[:, link].max(initial=0))):
                        has_shape = mapped & (counts[:, link] > shape) & (first[:, link] + shape < self._shape_count)
                        if shape < dst.shape[1] and has_shape.any():
                            dst[link_rows[has_shape], shape] = packed[
                                has_shape, (first[:, link] + shape)[has_shape], index
                            ]
                if selection is None:
                    marks = None if row_map.covers_all_rows else row_map.covered_rows()
                else:
                    marks = np.zeros(row_map.row_count, dtype=np.uint8)
                    per_slot = np.repeat(selection, family.body_count)
                    mapped = row_map.rows >= 0
                    marks[row_map.rows[mapped]] = per_slot[mapped]
                session.commit(group, mask=marks).wait()
                del column, group
        finally:
            self._context.changed()
            session.close()


# -----------------------------------------------------------------------------
# The view
# -----------------------------------------------------------------------------


class _EmptyBinding:
    """A joint tensor of articulations that have no degree of freedom: ``[N, 0, ...]``, nothing to read or write."""

    def __init__(self, tensor_type: Any, spec: Spec, family: Any, device: str) -> None:
        self.tensor_type = tensor_type
        self.device = device
        self._family = family
        self.count: int = family.count
        self.scalar_dtype = _WARP_SCALARS[spec.scalar]
        width = sum(column.width for column in spec.columns)
        self.shape: tuple[int, ...] = (self.count, 0) + ((width,) if width > 1 else ())

    @property
    def prim_paths(self) -> list[str]:
        return list(self._family.prim_paths)

    def __getattr__(self, name: str) -> Any:
        # Names and counts come from the articulations themselves.
        if name in _METADATA_NAMES:
            return getattr(self._family, name)
        raise AttributeError(name)

    def read(self, tensor: Any, **_: Any) -> None:
        """Nothing to read."""

    def write(self, tensor: Any, indices: Any | None = None, mask: Any | None = None) -> None:
        """Nothing to write."""

    def destroy(self) -> None:
        """Nothing to release."""


_METADATA_NAMES = frozenset(
    {
        "dof_names",
        "body_names",
        "joint_names",
        "dof_count",
        "body_count",
        "joint_count",
        "is_fixed_base",
        "fixed_tendon_count",
        "spatial_tendon_count",
    }
)


class OvPhysxView:
    """A string-keyed, generic view over OVPhysX simulation data for one prim set.

    Args:
        physx: The OVPhysX ``PhysX`` instance exposing ``query``, ``read`` and ``write``.
        pattern: An fnmatch glob selecting the prims this view addresses. Mutually
            exclusive with ``prim_paths``.
        device: Simulation device (e.g. ``"cuda:0"`` or ``"cpu"``). State tensors are
            read/written on this device; CPU-only property tensors always use ``"cpu"``.
        prim_paths: An explicit list of fnmatch globs; the view addresses every prim that
            matches one of them, ordered by glob and then numerically along the path.
            Mutually exclusive with ``pattern``.
        key_aliases: Optional mapping ``requested_type -> created_type`` so a tensor can
            be stored under a different :class:`TensorType` key than the one created
            (e.g. a ``RigidObjectCollection`` stores ``rigid_body_pose`` under ``link_pose``).
            This is an **internal IsaacLab adapter** for the fused-collection path, not
            a general public API: the requested key and the created tensor type deliberately
            differ. Prefer not to rely on it outside the collection adapter.
        tensor_types: Explicit set of :class:`TensorType` members to instantiate eagerly.
            Used only when ``eager`` is set; defaults to every applicable type.
        eager: If ``True``, create the per-attribute handles up front and raise if none
            could be created. Defaults to ``False`` (lazy: created on first access).
    """

    # Keep views reachable until manager shutdown so their queries can be released
    # before the OVPhysX runtime is.
    _live_views: ClassVar[set[OvPhysxView]] = set()

    class OvPhysxViewError(RuntimeError):
        """Base class for all errors raised by :class:`OvPhysxView`."""

    class UnknownAttribute(OvPhysxViewError):
        """The attribute name does not resolve to an addressable ``TensorType``."""

    class ReadOnlyAttribute(OvPhysxViewError):
        """A write was attempted on a read-only attribute."""

    class AttributeUnavailable(OvPhysxViewError):
        """OVPhysX has no data for the attribute on this view's prims."""

    class ShapeMismatch(OvPhysxViewError):
        """A supplied buffer does not match the tensor's element count."""

    class DtypeMismatch(OvPhysxViewError):
        """A supplied buffer does not use the tensor's scalar element type."""

    class DeviceMismatch(OvPhysxViewError):
        """A supplied buffer is on a different device than the data."""

    def __init__(
        self,
        physx: Any,
        pattern: str | None = None,
        device: str = "cpu",
        *,
        prim_paths: list[str] | None = None,
        key_aliases: dict[Any, Any] | None = None,
        tensor_types: list[Any] | None = None,
        eager: bool = False,
    ) -> None:
        if (pattern is None) == (prim_paths is None):
            raise ValueError("Provide exactly one of 'pattern' or 'prim_paths'.")
        if pattern is not None and not pattern:
            raise ValueError("'pattern' must be a non-empty glob string.")
        if prim_paths is not None and not prim_paths:
            raise ValueError("'prim_paths' must contain at least one glob.")
        if tensor_types is not None and not eager:
            raise ValueError("'tensor_types' is only honored with eager=True; pass eager=True or omit it.")
        self._physx = physx
        self._context = _PhysxContext.of(physx)
        self._pattern = pattern
        self._prim_paths = prim_paths
        # Canonicalize the device so a "cuda" alias compares equal to a buffer's "cuda:0"
        # (warp canonicalizes buffer devices). Fall back to the raw string when the device
        # cannot be resolved here (e.g. constructing a cuda view on a CPU-only CI box) -- the
        # string is only used for comparison, so construction must not fail on it.
        try:
            self._device = str(wp.get_device(device))
        except Exception:  # noqa: BLE001 -- unresolvable device: keep the raw string for comparison
            self._device = device
        # Normalize key_aliases to TensorType members (accepts str names too) so string keys are
        # honored rather than silently dropped, and reject aliases that cross the CPU/GPU residency
        # or read-only boundary -- the device and read-only guards key on the requested type.
        self._key_aliases: dict[Any, Any] = {}
        for requested_type, created_type in (key_aliases or {}).items():
            req_tt, made_tt = self._resolve(requested_type), self._resolve(created_type)
            if (req_tt in _CPU_ONLY_TYPES) != (made_tt in _CPU_ONLY_TYPES):
                raise ValueError(
                    f"key_alias {tensor_type_name(req_tt)!r} -> {tensor_type_name(made_tt)!r} crosses the "
                    "CPU/GPU residency boundary; the device policy would apply to the wrong type."
                )
            if is_read_only(tensor_type_name(req_tt)) != is_read_only(tensor_type_name(made_tt)):
                raise ValueError(
                    f"key_alias {tensor_type_name(req_tt)!r} -> {tensor_type_name(made_tt)!r} mixes a read-only "
                    "and a writable type."
                )
            self._key_aliases[req_tt] = made_tt
        self._bindings: dict[Any, Any] = {}
        self._families: dict[str, Any] = {}
        self._closed = False

        if eager:
            try:
                explicit = tensor_types is not None
                requested = tensor_types if explicit else [t for t in TensorType if t.name != "INVALID"]
                for tt in requested:
                    try:
                        self._binding(self._resolve(tt))
                    except OvPhysxView.AttributeUnavailable:
                        if explicit:
                            raise  # caller named this exact type; surface the failure rather than drop it
                        logger.debug("eager tensor skipped for %s", tt)  # default sweep: skip inapplicable types
                if not self._bindings:
                    raise OvPhysxView.AttributeUnavailable(
                        f"OVPhysX has no data for {self._target_repr()}; the pattern/prim_paths likely match no prims."
                    )
            except Exception:
                self.close()
                raise

    def close(self) -> None:
        """Release the view's queries before the OVPhysX runtime is released."""
        if self._closed:
            return
        self._closed = True

        for binding in self._bindings.values():
            try:
                binding.destroy()
            except Exception:
                logger.warning("Failed to release an OVPhysX view handle during shutdown.", exc_info=True)
        self._bindings.clear()
        for family in self._families.values():
            try:
                family.close()
            except Exception:
                logger.warning("Failed to release an OVPhysX query during shutdown.", exc_info=True)
        self._families.clear()
        self._physx = None
        self._live_views.discard(self)

    @classmethod
    def _close_all_for(cls, physx: Any) -> None:
        """Close every live view backed by ``physx``."""
        for view in tuple(cls._live_views):
            if view._physx is physx:
                view.close()
        _PhysxContext.discard(physx)

    @classmethod
    def configure(cls, physx: Any, *, use_cuda_graph: bool) -> None:
        """Set how the views of ``physx`` exchange data with it.

        Args:
            physx: The OVPhysX instance.
            use_cuda_graph: Whether a read into the same buffer, or a write from the same buffer, that
                repeats on a GPU simulation is recorded once as a CUDA graph and replayed. Recording
                needs an NVIDIA driver for CUDA 12.5 or newer; where it is refused, and on a CPU
                simulation, the views read and write through sessions.
        """
        context = _PhysxContext.of(physx)
        if context.use_cuda_graph and not use_cuda_graph:
            context.restructured()
        context.use_cuda_graph = use_cuda_graph

    @classmethod
    def invalidate(cls, physx: Any, *, structure: bool = False) -> None:
        """Tell the views of ``physx`` that simulated state changed outside them.

        Call it after a simulation step, a kinematic update, or any other change that does not go
        through a view, so the next read opens a fresh session instead of reusing the open one.

        Args:
            physx: The OVPhysX instance.
            structure: Pass ``True`` after a change to the scene itself (a stage update, objects added
                or removed), which reads recorded for replay do not follow.
        """
        context = _PhysxContext.of(physx)
        if structure:
            context.restructured()
        else:
            context.changed()

    @classmethod
    def flush(cls, physx: Any) -> None:
        """Finish the open writes of every view of ``physx`` before the simulation advances.

        Closes the open write sessions and collects the outcome of the commits made since the last
        call; a commit that failed raises here.
        """
        _PhysxContext.of(physx).flush()

    # -- core: string-keyed get / set / read-into ------------------------------

    def get_attribute(self, name: str | Any, *, out: wp.array | None = None) -> wp.array:
        """Read the full attribute tensor.

        Reads are full-array; index into the returned tensor for a subset.

        Args:
            name: Lowercased ``TensorType`` name or the member itself.
            out: Optional destination buffer to fill (must be on the tensor's native
                device and match its element count). If omitted, a freshly allocated
                :class:`warp.array` on the native device is returned.

        Returns:
            A :class:`warp.array` holding the attribute values, on the attribute's native
            device -- ``cpu`` for CPU-only property types even on a GPU sim (see
            :func:`is_cpu_only`). When ``out`` is omitted this is a fresh, caller-owned array;
            its dtype is the attribute's structured Warp dtype when it has one (e.g.
            ``wp.transformf`` for poses, ``wp.spatial_vectorf`` for velocities). Otherwise,
            a flat array of the tensor's shape and scalar type is allocated.
        """
        tt = self._resolve(name)
        binding = self._binding(tt)
        if out is not None:
            self._check_device(out, binding.device, tensor_type_name(tt), "destination")
            binding.read(out)
            return out
        alloc_shape, dtype = self._attribute_dtype(tt, binding)
        buf = wp.zeros(alloc_shape, dtype=dtype, device=binding.device)
        if isinstance(binding, AttributeBinding):
            # ``buf`` is used once, so the handle does not remember it.
            binding.read(buf, keep_view=False)
        else:
            binding.read(buf)
        return buf

    def read_into(self, name: str | Any, dst: wp.array) -> None:
        """Fill ``dst`` in place with the attribute tensor.

        ``dst`` may be a structured-dtype buffer (e.g. ``wp.transformf``); its memory is
        filled directly, with no intermediate copy on the IsaacLab side. This is the path
        the asset data containers use.

        Args:
            name: Lowercased ``TensorType`` name or the member itself.
            dst: Caller-owned buffer on the tensor's native device whose element count
                matches the tensor.

        Raises:
            OvPhysxView.DeviceMismatch: If ``dst`` is not on the tensor's native device.
            OvPhysxView.DtypeMismatch: If ``dst``'s scalar element type does not match the tensor's.
            OvPhysxView.ShapeMismatch: If ``dst`` is non-contiguous or its element count does not match.
        """
        tt = self._resolve(name)
        binding = self._binding(tt)
        self._check_device(dst, binding.device, tensor_type_name(tt), "destination")
        binding.read(dst)

    def set_attribute(
        self,
        name: str | Any,
        values: wp.array,
        *,
        indices: wp.array | None = None,
        mask: wp.array | None = None,
    ) -> None:
        """Write a full attribute tensor; ``indices``/``mask`` select which instances apply.

        ``values`` may be a structured-dtype buffer. If both ``indices`` and ``mask`` are
        given, ``mask`` wins.

        Args:
            name: Lowercased ``TensorType`` name or the member itself.
            values: Source buffer on the tensor's native device, matching its element count.
            indices: Optional integer instance indices to write.
            mask: Optional boolean instance mask to write.

        Raises:
            OvPhysxView.ReadOnlyAttribute: If the attribute is read-only.
            OvPhysxView.DeviceMismatch: If ``values`` is not on the tensor's native device.
            OvPhysxView.DtypeMismatch: If ``values``' scalar element type does not match the tensor's.
            OvPhysxView.ShapeMismatch: If ``values`` is non-contiguous or its element count does not match.
        """
        tt = self._resolve(name)
        attr = tensor_type_name(tt)
        if attr in _READ_ONLY_NAMES:
            raise OvPhysxView.ReadOnlyAttribute(f"Attribute {attr!r} is read-only and cannot be written.")
        binding = self._binding(tt)
        src = self._as_wp(values, binding.device)
        self._check_device(src, binding.device, attr, "source")
        binding.write(src, indices=indices, mask=mask)

    def set_attributes(self, items: list[tuple[str | Any, wp.array]]) -> None:
        """Write several whole attribute tensors, for every instance, in the given order.

        Same as calling :meth:`set_attribute` for each ``(name, values)`` pair. Writing the tensors
        that change together every step through one call lets the view apply them with one
        recorded replay when the simulation runs on a GPU and the same buffers are passed each time.

        Args:
            items: ``(name, values)`` pairs; ``name`` is a lowercased ``TensorType`` name or the member,
                ``values`` the source buffer on the tensor's native device.
        """
        resolved = []
        for name, values in items:
            tt = self._resolve(name)
            attr = tensor_type_name(tt)
            if attr in _READ_ONLY_NAMES:
                raise OvPhysxView.ReadOnlyAttribute(f"Attribute {attr!r} is read-only and cannot be written.")
            binding = self._binding(tt)
            src = self._as_wp(values, binding.device)
            self._check_device(src, binding.device, attr, "source")
            resolved.append((binding, src))
        if resolved and self._context.use_cuda_graph and self._write_recorded(resolved):
            return
        for binding, src in resolved:
            binding.write(src)

    def _write_recorded(self, resolved: list[tuple[Any, wp.array]]) -> bool:
        """Replay the recording of a batch of device writes on one object type, if there is or can be one."""
        source = None
        for binding, src in resolved:
            if not isinstance(binding, AttributeBinding) or not src.device.is_cuda:
                return False
            if binding._shape_layout or len(binding._sources) != 1 or binding._sources[0].link_kind:
                return False
            if source is None:
                source = binding._sources[0]
            elif binding._sources[0] is not source:
                return False
        key = (tuple((id(binding), id(src), src.ptr, src.size) for binding, src in resolved), False)
        return source.write_recorded(key, resolved)

    def get_material_properties(self) -> wp.array:
        """Read per-shape static friction, dynamic friction and restitution on the CPU.

        The returned array has shape ``(num_instances, num_shapes, 3)``. Both
        articulation and rigid-body views expose the same material interface.
        """
        return self.get_attribute(self._material_tensor_type())

    def set_material_properties(self, values: wp.array, indices: wp.array | None = None) -> None:
        """Write per-shape material properties for the selected instance rows.

        Args:
            values: Full CPU material tensor, shaped like :meth:`get_material_properties`.
            indices: Optional CPU instance-row indices. If omitted, all rows are written.
        """
        self.set_attribute(self._material_tensor_type(), values, indices=indices)

    def _material_tensor_type(self) -> TensorType:
        """Resolve the material tensor for the prims owned by this view."""
        for prefix, tensor_type in (
            ("ARTICULATION_", TensorType.ARTICULATION_SHAPE_FRICTION_AND_RESTITUTION),
            ("RIGID_BODY_", TensorType.RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION),
        ):
            if any(binding.tensor_type.name.startswith(prefix) for binding in self._bindings.values()):
                return tensor_type
        for tensor_type in (
            TensorType.ARTICULATION_SHAPE_FRICTION_AND_RESTITUTION,
            TensorType.RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION,
        ):
            if self.try_binding_for(tensor_type) is not None:
                return tensor_type
        raise self.AttributeUnavailable(f"No shape material data exists for {self._target_repr()}.")

    # -- per-attribute handle access (for asset/data-container adoption) --------

    def binding_for(self, name: str | Any) -> AttributeBinding:
        """Return the :class:`AttributeBinding` of an attribute, creating it on first use.

        This is for asset-internal buffer management: the handle reads into and writes from
        buffers of its flat :attr:`~AttributeBinding.shape`, including host arrays. Prefer
        :meth:`get_attribute` / :meth:`read_into` / :meth:`set_attribute` unless you are
        deliberately managing buffers directly.
        """
        return self._binding(self._resolve(name))

    def try_binding_for(self, name: str | Any) -> AttributeBinding | None:
        """Like :meth:`binding_for`, but return ``None`` instead of raising when the attribute
        is valid yet **not available for this view's prims** (e.g. tendon types on a
        tendon-less articulation).

        An invalid *name* still raises :class:`UnknownAttribute` -- that is a programming
        error, not an availability question.
        """
        try:
            return self._binding(self._resolve(name))
        except OvPhysxView.AttributeUnavailable:
            return None

    # -- discoverability -------------------------------------------------------

    @property
    def attribute_names(self) -> list[str]:
        """Every valid attribute name (the full ``TensorType`` vocabulary).

        This is name *validity*, not availability for this view's prims -- a rigid-body view
        still lists ``"articulation_*"`` names. Use :attr:`available_attributes` for what is
        actually instantiated.
        """
        return attribute_vocabulary()

    @property
    def available_attributes(self) -> list[str]:
        """Names with a live handle instantiated for this view's prims."""
        return sorted(tensor_type_name(tt) for tt in self._bindings)

    def has_attribute(self, name: str | Any) -> bool:
        """Return whether ``name`` is a valid attribute name (resolves to a ``TensorType``).

        This checks name *validity* for any view, not availability for these prims.
        """
        try:
            self._resolve(name)
        except OvPhysxView.UnknownAttribute:
            return False
        return True

    def __contains__(self, name: str | Any) -> bool:
        return self.has_attribute(name)

    # -- metadata passthrough (from the first instantiated handle) --------------

    @property
    def count(self) -> int:
        """Number of prims matched by this view."""
        return self._sample().count

    @property
    def prim_paths(self) -> list[str]:
        """USD paths of the prims matched by this view."""
        return list(self._sample().prim_paths)

    @property
    def dof_names(self) -> list[str]:
        """Per-articulation DOF names (articulation views only)."""
        return list(self._sample().dof_names)

    @property
    def body_names(self) -> list[str]:
        """Per-articulation body (link) names (articulation views only)."""
        return list(self._sample().body_names)

    @property
    def joint_names(self) -> list[str]:
        """Per-articulation joint names (articulation views only)."""
        return list(self._sample().joint_names)

    @property
    def dof_count(self) -> int:
        """Number of DOFs per articulation (articulation views only)."""
        return self._sample().dof_count

    @property
    def body_count(self) -> int:
        """Number of bodies (links) per articulation (articulation views only)."""
        return self._sample().body_count

    @property
    def joint_count(self) -> int:
        """Number of joints per articulation (articulation views only)."""
        return self._sample().joint_count

    @property
    def is_fixed_base(self) -> bool:
        """Whether the articulation has a fixed base (articulation views only)."""
        return self._sample().is_fixed_base

    @property
    def fixed_tendon_count(self) -> int:
        """Number of fixed tendons per articulation (articulation views only)."""
        return self._sample().fixed_tendon_count

    @property
    def spatial_tendon_count(self) -> int:
        """Number of spatial tendons per articulation (articulation views only)."""
        return self._sample().spatial_tendon_count

    # -- internals -------------------------------------------------------------

    def _resolve(self, name: str | Any) -> Any:
        """Resolve a string name or a ``TensorType`` member to a ``TensorType``."""
        if isinstance(name, str):
            return resolve_tensor_type(name)
        if isinstance(name, TensorType):
            if name.name == "INVALID":  # mirror the string path's INVALID rejection
                raise OvPhysxView.UnknownAttribute(f"{name!r} is not an addressable attribute.")
            return name
        if isinstance(name, Enum):
            # A member of another tensor-type enumeration with the same names, such as the one the
            # ovphysx package defines, addresses the tensor of that name.
            return resolve_tensor_type(name.name.lower())
        raise OvPhysxView.UnknownAttribute(
            f"Attribute key must be a str name or a TensorType member, got {type(name).__name__}."
        )

    def _patterns(self) -> list[str]:
        return list(self._prim_paths) if self._prim_paths is not None else [self._pattern]

    def _family(self, layout: Layout) -> Any:
        """Return the object set a layout addresses, resolving it the first time."""
        kind = _FAMILY_OF_LAYOUT.get(layout)
        if kind is None:
            raise OvPhysxView.AttributeUnavailable(f"OvPhysxView does not pack {layout.value} tensors.")
        family = self._families.get(kind)
        if family is None:
            cls = _ArticulationFamily if kind == "articulation" else _BodyFamily
            family = self._families[kind] = cls(self._context, self._patterns(), self._target_repr())
        return family

    def _create_binding(self, tensor_type: Any, spec: Spec) -> Any:
        """Create the handle of one tensor type. Subclasses add layouts of their own here."""
        family = self._family(spec.layout)
        if spec.layout is Layout.DOF and family.per_instance(spec.layout) == 0:
            return _EmptyBinding(tensor_type, spec, family, self._native_device(tensor_type))
        if spec.layout in (Layout.FIXED_TENDON, Layout.SPATIAL_TENDON) and family.per_instance(spec.layout) == 0:
            raise OvPhysxView.AttributeUnavailable(
                f"Attribute {tensor_type_name(tensor_type)!r} is not available for {self._target_repr()} (no tendon)."
            )
        return AttributeBinding(self, tensor_type, spec, family)

    def _binding(self, tensor_type: Any) -> Any:
        """Return the cached handle for ``tensor_type``, creating it on first use."""
        if self._closed:
            raise OvPhysxView.OvPhysxViewError(f"Cannot access closed {self!r}.")
        binding = self._bindings.get(tensor_type)
        if binding is not None:
            return binding
        create_type = self._key_aliases.get(tensor_type, tensor_type)
        spec = SPECS.get(create_type)
        if spec is None:
            raise OvPhysxView.AttributeUnavailable(
                f"Attribute {tensor_type_name(tensor_type)!r} has no OVPhysX read/write mapping."
            )
        try:
            binding = self._create_binding(create_type, spec)
        except OvPhysxView.OvPhysxViewError:
            raise
        except Exception as exc:  # noqa: BLE001 -- surface the underlying cause below
            # OVPhysX reports both "not applicable to these prims" and genuine failures as task
            # errors, so the underlying error is surfaced in the message (and chained).
            raise OvPhysxView.AttributeUnavailable(
                f"Could not open {tensor_type_name(tensor_type)!r} for {self._target_repr()}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self._bindings[tensor_type] = binding
        self._live_views.add(self)
        return binding

    def _sample(self) -> Any:
        """Return any instantiated handle to read view-level metadata from."""
        if self._closed:
            raise OvPhysxView.OvPhysxViewError(f"Cannot access closed {self!r}.")
        if not self._bindings:
            raise OvPhysxView.AttributeUnavailable(
                "No attribute instantiated yet; access an attribute (or construct with eager=True) "
                "before reading view metadata."
            )
        return next(iter(self._bindings.values()))

    def _native_device(self, tensor_type: Any) -> str:
        """Device a buffer for ``tensor_type`` must live on (CPU for CPU-only types)."""
        return "cpu" if tensor_type in _CPU_ONLY_TYPES else self._device

    def _check_device(self, arr: wp.array, device: str, attr: str, role: str) -> None:
        """Raise if ``arr`` is not on the tensor's native device (no implicit conversion)."""
        if str(arr.device) != device:
            raise OvPhysxView.DeviceMismatch(
                f"{role} for {attr!r} must be on device {device!r}, got {str(arr.device)!r}. "
                "OvPhysxView does not stage between CPU and GPU; move the buffer yourself."
            )

    def _attribute_dtype(self, tensor_type: Any, binding: Any) -> tuple[tuple[int, ...], Any]:
        """Return ``(alloc_shape, dtype)`` for :meth:`get_attribute`.

        Maps an attribute to its structured Warp dtype (see :data:`_ATTR_DTYPE`) when the
        tensor's scalar type and trailing dimension match it, dropping the trailing dimension
        from the allocation shape (e.g. ``[N, 7] -> ([N], wp.transformf)``). Falls back to the
        flat shape with the tensor's scalar type for unmapped attributes.
        """
        scalar = binding.scalar_dtype
        dtype = _ATTR_DTYPE.get(tensor_type_name(tensor_type))
        shape = tuple(binding.shape)
        if (
            dtype is not None
            and getattr(dtype, "_wp_scalar_type_", dtype) is scalar
            and shape
            and shape[-1] == wp.types.type_size_in_bytes(dtype) // wp.types.type_size_in_bytes(scalar)
        ):
            return shape[:-1], dtype
        return shape, scalar

    def _as_wp(self, values: Any, device: str) -> wp.array:
        """Coerce ``values`` to a :class:`warp.array`.

        A :class:`warp.array` is used as-is, keeping its own device (validated by the caller;
        a mismatch raises and is never staged). Device-less host data (numpy arrays, lists)
        carries no device, so it is materialized directly on ``device``.

        This view is Warp-native and does **not** special-case framework tensors: bridge a
        Torch tensor on the caller side with ``view.set_attribute(name, wp.from_torch(t))``.
        """
        if isinstance(values, wp.array):
            return values
        return wp.array(values, device=device)

    def _target_repr(self) -> str:
        return f"prim_paths={self._prim_paths!r}" if self._prim_paths is not None else f"pattern={self._pattern!r}"

    def __repr__(self) -> str:
        return f"OvPhysxView({self._target_repr()}, device={self._device!r}, instantiated={len(self._bindings)})"


# Backward-compatible module-level alias for the error base class.
OvPhysxViewError = OvPhysxView.OvPhysxViewError
