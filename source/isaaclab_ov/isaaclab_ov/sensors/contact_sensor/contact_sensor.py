# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Ignore optional memory usage warning globally
# pyright: reportOptionalSubscript=false

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Sequence
from enum import Enum
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from ovphysx.types import ContactSelection, SimObjectType

from isaaclab import cloner
from isaaclab.sensors.contact_sensor import BaseContactSensor
from isaaclab.sim.utils.queries import path_expr_to_glob, resolve_matching_prims_from_source, split_path_expr
from isaaclab.utils.warp import ProxyArray

import isaaclab_ov.tensor_types as TT
from isaaclab_ov.sim.views.ovphysx_view import (
    OvPhysxView,
    _expand_env_pattern,
    _order_paths,
    _PhysxContext,
    _prim_handles,
    _select,
)

from .contact_sensor_data import ContactSensorData
from .kernels import (
    average_filtered_contact_points,
    compute_first_transition_kernel,
    gather_contact_rows,
    reset_contact_sensor_kernel,
    split_flat_pose_to_pos_quat,
    update_net_forces_ovphysx_kernel,
)

if TYPE_CHECKING:
    from .contact_sensor_cfg import ContactSensorCfg

logger = logging.getLogger(__name__)

# OVPhysX ``CONTACT_SENSOR`` attributes the sensor reads. Forces are impulse / step dt, in the world frame.
_NET_NORMAL_FORCE = "netNormalContactForce"
_NET_FRICTION_FORCE = "netFrictionContactForce"
_NORMAL_FORCE_MATRIX = "normalContactForceMatrix"
_FRICTION_FORCE_MATRIX = "frictionContactForceMatrix"
_FILTERED_CONTACT_COUNT = "filteredContactCount"
_FILTERED_CONTACT_POINT = "filteredContactPoint"
_ATTRIBUTES = (
    _NET_NORMAL_FORCE,
    _NET_FRICTION_FORCE,
    _NORMAL_FORCE_MATRIX,
    _FRICTION_FORCE_MATRIX,
    _FILTERED_CONTACT_COUNT,
    _FILTERED_CONTACT_POINT,
)


def _is_glob(path: str) -> bool:
    return any(char in path for char in "*?[")


class ContactSensor(BaseContactSensor):
    """An ovphysx contact reporting sensor.

    Reports normal, friction, and total contact forces in world frame from an OVPhysX
    ``CONTACT_SENSOR`` query kept for the sensor's lifetime and read with ``PhysX.read``.
    The `PhysxContactReportAPI` USD schema must
    be applied to each sensor body (set
    :attr:`isaaclab.sim.spawners.RigidObjectSpawnerCfg.activate_contact_sensors`
    on the asset spawner).

    Optional features tracked by :attr:`ContactSensorCfg`:

    * ``track_pose`` — sensor body pose via the ``RIGID_BODY_POSE`` binding of an
      :class:`~isaaclab_ov.sim.views.OvPhysxView`.
    * ``filter_prim_paths_expr`` — per-partner filtered forces from the
      ``normalContactForceMatrix`` and ``frictionContactForceMatrix`` attributes.
    * ``track_air_time`` — air/contact time tracking and
      :meth:`compute_first_contact` / :meth:`compute_first_air`.
    * ``track_contact_points`` — average contact positions [m] per sensor/filter pair.
    * ``track_friction_forces`` - aggregate and per-filter friction forces [N], including history.

    Total forces always include normal and friction components. Contact-point tracking
    requires non-empty filters and, for consistency with the other backends, a positive
    ``max_contact_data_count_per_prim``. OVPhysX sizes the contact points of each read
    exactly, so every point is averaged and the value is not a capacity.
    """

    cfg: ContactSensorCfg
    """The configuration parameters."""

    __backend_name__: str = "ovphysx"
    """The name of the backend for the contact sensor."""

    def __init__(self, cfg: ContactSensorCfg):
        """Initializes the contact sensor object.

        Args:
            cfg: The configuration parameters.
        """
        super().__init__(cfg)

        # Validate detailed-contact options after initializing handles needed by teardown.
        self._data: ContactSensorData = ContactSensorData()
        # Backend handles, populated in _initialize_impl.
        self._physx_instance: Any = None
        self._query: Any = None
        self._dictionary: Any = None
        self._pose_binding: Any = None
        # The pose binding (track_pose only) is managed by an OvPhysxView; the contact query is
        # a separate query type the view does not wrap.
        self._root_view: OvPhysxView | None = None
        # Sensor prim paths in slot order (body-major, then environment), and each sensor's
        # filter patterns, resolved during init.
        self._sensor_paths: list[str] = []
        self._filter_paths: list[list[str]] = []
        # Read state, populated in _initialize_impl: attribute token -> name, the sensor prim
        # handles sorted for lookup with their slots, the slot-order row map checked at setup,
        # and the recorded gather launch of each force attribute.
        self._attribute_of: dict[int, str] = {}
        self._sorted_ids: np.ndarray = np.zeros(0, dtype=np.uint64)
        self._id_order: np.ndarray = np.zeros(0, dtype=np.int32)
        self._full_rows: wp.array | None = None
        self._gathers: dict[str, list] = {}
        # Pre-allocated read buffers, populated in _create_buffers.
        self._net_normal_forces_flat_buf: wp.array | None = None
        self._net_friction_forces_flat_buf: wp.array | None = None
        self._normal_force_matrix_flat_buf: wp.array | None = None
        self._friction_force_matrix_flat_buf: wp.array | None = None
        self._poses_flat_buf: wp.array | None = None
        # Body names (resolved during init).
        self._body_names: list[str] = []
        # Default backend tunables matching the PhysX backend.
        if self.cfg.max_contact_data_count_per_prim is None:
            self.cfg.max_contact_data_count_per_prim = 4
        if self.cfg.force_threshold is None:
            self.cfg.force_threshold = 1.0
        if self.cfg.track_contact_points:
            if not self.cfg.filter_prim_paths_expr:
                raise ValueError("'filter_prim_paths_expr' must be non-empty to track contact points.")
            if self.cfg.max_contact_data_count_per_prim < 1:
                raise ValueError("'max_contact_data_count_per_prim' must be positive to track contact points.")

    def __str__(self) -> str:
        """Returns: A string containing information about the instance."""
        return (
            f"Contact sensor @ '{self.cfg.prim_path}': \n"
            f"\tbackend           : ovphysx\n"
            f"\tupdate period (s) : {self.cfg.update_period}\n"
            f"\tnumber of bodies  : {self.num_sensors}\n"
            f"\tbody names        : {self.body_names}\n"
        )

    """
    Properties
    """

    @property
    def num_instances(self) -> int | None:
        if self._query is None:
            return None
        return len(self._sensor_paths)

    @property
    def initialize_event(self) -> Enum:
        """Manager-selected binding event, before the remaining shared-stage render prims are cloned."""
        return self._backend_manager.binding_init_event

    @property
    def data(self) -> ContactSensorData:
        self._update_outdated_buffers()
        return self._data

    @property
    def num_sensors(self) -> int:
        return self._num_sensors

    @property
    def body_names(self) -> list[str]:
        """The leaf-prim names of the sensor bodies.

        Raises:
            RuntimeError: If accessed before the sensor has been initialized
                (matches the eager non-``None`` contract PhysX provides).
        """
        if not self._body_names:
            raise RuntimeError(
                "OvPhysxContactSensor.body_names accessed before initialization. "
                "Step the simulation once (or wait for PhysicsEvent.PHYSICS_READY) so the "
                "sensor can discover its bodies."
            )
        return list(self._body_names)

    @property
    def contact_view(self) -> Any:
        """The underlying OVPhysX ``CONTACT_SENSOR`` :class:`ovphysx.Query` (or ``None`` before init).

        Its rows are the sensor bodies; read it with ``PhysX.read``.

        .. note::
            Use this view with caution. It owns native handles released at
            simulation stop.
        """
        return self._query

    @property
    def pose_binding(self) -> Any:
        """The ``RIGID_BODY_POSE`` binding of the sensor bodies' :class:`~isaaclab_ov.sim.views.OvPhysxView`.

        ``None`` if ``cfg.track_pose`` is False or before initialization.
        """
        return self._pose_binding

    """
    Implementation.
    """

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        physx_instance = self._backend_manager.get_physx_instance()
        if physx_instance is None:
            raise RuntimeError("OvPhysxManager has not been initialized yet.")
        self._physx_instance = physx_instance

        # Discover sensor bodies.  We use ``GetPrimTypeInfo().GetAppliedAPISchemas()``
        # (raw apiSchemas listOp) instead of ``GetAppliedSchemas()`` so that codeless
        # USDs without ``omni.physx``'s plugin loaded still report
        # ``PhysxContactReportAPI``.  Under the kitless ovphysx flow the
        # ``PhysxSchema`` USD plugin is registered by
        # :meth:`OvPhysxManager.initialize` so the wheel-side schema check passes,
        # but the Python-side filtered API still hides ``PhysxContactReportAPI``
        # because the schema TYPE registration only happens when the C++ plugin
        # library is loaded by ``omni.physx``.  The unfiltered API matches what
        # the underlying USD apiSchemas listOp actually carries (verified against
        # :class:`pxr.Sdf.PrimSpec.GetInfo("apiSchemas")`).
        *parent_segments, leaf_pattern = split_path_expr(self.cfg.prim_path)
        parent_expr = "/".join(parent_segments)
        name_pattern = re.compile(leaf_pattern)

        def has_contact_report(prim) -> bool:
            return bool(name_pattern.fullmatch(prim.GetName())) and (
                "PhysxContactReportAPI" in prim.GetPrimTypeInfo().GetAppliedAPISchemas()
            )

        resolve_kwargs = {"raise_if_no_matches": False, "traverse_instance_prims": False}
        body_matches = resolve_matching_prims_from_source(parent_expr, has_contact_report, **resolve_kwargs)
        body_names = [prim.GetPath().pathString.rsplit("/", 1)[-1] for prim, _ in body_matches]
        if not body_names:
            raise RuntimeError(
                f"Sensor at path '{self.cfg.prim_path}' could not find any bodies with contact reporter API."
                "\nHINT: Make sure to enable 'activate_contact_sensors' in the corresponding asset spawn configuration."
            )
        self._body_names = body_names
        self._num_sensors = len(body_names)

        # Build glob patterns: one per (env, sensor body), each from that body's own resolved
        # expression. Building from a shared parent plus leaf names breaks on nested rigid-body
        # hierarchies (child links authored under their parent link prim), where the bodies do
        # not share a parent. IsaacLab path forms map to ovphysx fnmatch globs the same way
        # Articulation does.
        sensor_patterns = [path_expr_to_glob(re.sub(r"\{ENV_REGEX_NS\}", "*", expr)) for _, expr in body_matches]
        plan = self._backend_manager._sim.get_clone_plan()
        sensor_patterns = [path for pattern in sensor_patterns for path in _expand_env_pattern(pattern, plan)]

        context = self._context = _PhysxContext.of(physx_instance)
        sensor_ids = self._discover_sensors(context, sensor_patterns)
        self._filter_paths = self._resolve_filter_paths(self._sensor_paths, plan)
        self._create_query(context, sensor_ids)

        # Validate: the number of sensors must be a non-zero multiple of num_sensors.
        sensor_count = len(self._sensor_paths)
        if sensor_count == 0 or sensor_count % self._num_sensors != 0:
            raise RuntimeError(
                "Failed to initialize the contact sensor for specified bodies."
                f"\n\tInput prim path     : {self.cfg.prim_path}"
                f"\n\tSensor patterns     : {sensor_patterns}"
                f"\n\tNum sensor bodies   : {self._num_sensors}"
                f"\n\tSelected sensors    : {sensor_count}"
            )

        self._check_env_count(sensor_count, self.cfg.prim_path, self._num_sensors)

        # Optional: pose tracking via a RIGID_BODY_POSE view over the sensor bodies.
        # ovphysx fnmatch does not brace-expand, so we cannot match multiple
        # body names with a single glob.  Single-body sensors (the common case
        # — one prim path per sensor) use a tight per-body pattern.  Multi-body
        # sensors are rejected here; they need per-body bindings + an
        # interleaved-read kernel that does not exist yet.
        if self.cfg.track_pose:
            if self._num_sensors != 1:
                raise NotImplementedError(
                    "ovphysx ContactSensor.track_pose is not yet supported for sensors that "
                    f"resolve to more than one body per env (got {self._num_sensors} bodies "
                    f"under '{self.cfg.prim_path}').  Workaround: create one ContactSensor "
                    "per body."
                )
            self._root_view = OvPhysxView(physx_instance, prim_paths=list(self._sensor_paths), device=self._device)
            self._pose_binding = self._root_view.binding_for(TT.RIGID_BODY_POSE)
            if self._pose_binding.count != sensor_count:
                raise RuntimeError(
                    "RIGID_BODY_POSE binding count mismatch."
                    f"\n\tPattern: {self.cfg.prim_path}"
                    f"\n\tBound  : {self._pose_binding.count}"
                    f"\n\tExpect : {sensor_count}"
                )

        self._create_buffers()
        self._validate_rows()

    def _discover_sensors(self, context: _PhysxContext, sensor_patterns: list[str]) -> list[Any]:
        """Find the contact sensors matching ``sensor_patterns`` and order them like the asset views.

        The order is body-major, then numeric along the path (``env_2`` before ``env_10``), so
        slot ``body * num_envs + env`` serves environment ``env`` of body ``body``.

        Returns:
            The prim handles of the sensors, in slot order.
        """
        physx = context.physx
        query = physx.query(SimObjectType.CONTACT_SENSOR, metadata=False).wait()
        try:
            dictionary = self._dictionary = query.dictionary
            found: dict[str, int] = {}
            for ids, _ in context.snapshot(query, [_NET_NORMAL_FORCE])[_NET_NORMAL_FORCE]:
                for path, row in _select(context, dictionary, ids, sensor_patterns).items():
                    found.setdefault(path, int(ids[row]))
        finally:
            query.close()
        expected_paths = {path for path in sensor_patterns if not _is_glob(path)}
        if missing := expected_paths.difference(found):
            raise RuntimeError(
                f"Contact sensor bodies {sorted(missing)} are not reported by OVPhysX; check that they are rigid"
                " bodies or articulation links carrying PhysxContactReportAPI."
            )
        self._engine_rank = {path: rank for rank, path in enumerate(found)}
        self._sensor_paths = _order_paths(list(found), sensor_patterns)
        return _prim_handles(np.array([found[path] for path in self._sensor_paths], dtype=np.uint64))

    def _resolve_filter_paths(self, sensor_paths: list[str], plan: Any) -> list[list[str]]:
        """Return each sensor's filter patterns, one per :attr:`ContactSensorCfg.filter_prim_paths_expr`.

        A filter inside the environment template is rewritten into the sensor's own environment;
        a shared filter keeps its native pattern.
        """
        filter_globs = [path_expr_to_glob(expr) for expr in self.cfg.filter_prim_paths_expr]
        filter_worlds = [None] * len(filter_globs)
        if plan is not None:
            filter_worlds = [cloner.path.match(pattern, plan.env_template) for pattern in filter_globs]
        filter_paths = []
        for sensor_path in sensor_paths:
            sensor_world = None if plan is None else cloner.path.match(sensor_path, plan.env_template)
            filters = []
            for pattern, filter_world in zip(filter_globs, filter_worlds, strict=True):
                if (
                    sensor_world is not None
                    and filter_world is not None
                    and fnmatchcase(sensor_world.instance, filter_world.instance)
                ):
                    pattern = plan.env_template.format(sensor_world.instance) + filter_world.suffix
                filters.append(pattern)
            filter_paths.append(filters)
        return filter_paths

    def _create_query(self, context: _PhysxContext, sensor_ids: list[Any]) -> None:
        """Create the contact query kept for the sensor's lifetime.

        Filters are first passed as path patterns, which OVPhysX resolves against its objects and
        counts: a filter that matches no object fails the query here. Prim handles are not checked,
        and a missing filter would silently read zero. When every sensor shares its filters, one
        selection holds all sensors. Otherwise each sensor has its own filter prims: they are
        checked with one selection per sensor, and the query that is kept then pairs all sensors
        with their filter prims by position in a single selection, which OVPhysX reads faster.
        """
        physx = context.physx
        dictionary = self._dictionary
        # Sensors are handed over in the engine's own order, not in slot order: OVPhysX looks every
        # sensor up again at each read, which is several times cheaper when it walks its objects in
        # the order it stores them. It is also the order a filter pattern matching one body per
        # sensor is paired in. Rows are mapped back to slots when they are gathered.
        order = sorted(range(len(sensor_ids)), key=lambda slot: self._engine_rank[self._sensor_paths[slot]])
        ordered_ids = [sensor_ids[slot] for slot in order]
        shared = all(filters == self._filter_paths[0] for filters in self._filter_paths)
        if shared:
            selections = [ContactSelection(ordered_ids, list(self._filter_paths[0]))]
        else:
            selections = [ContactSelection([sensor_ids[slot]], self._filter_paths[slot]) for slot in order]
        try:
            self._query = physx.query(SimObjectType.CONTACT_SENSOR, contacts=selections, metadata=False).wait()
        except Exception as error:
            raise RuntimeError(
                f"Failed to create the contact query for '{self.cfg.prim_path}'. Each filter expression must match"
                " one prim shared by all sensors, or one prim in each sensor's environment; check the filter paths"
                f" {list(self.cfg.filter_prim_paths_expr)}."
            ) from error
        if not shared and not any(_is_glob(path) for filters in self._filter_paths for path in filters):
            # Every filter path was just checked. Pair the same prims by position in one selection.
            paired = [
                [dictionary.intern_path(self._filter_paths[slot][lane]) for slot in order]
                for lane in range(len(self._filter_paths[0]))
            ]
            checked, self._query = self._query, None
            checked.close()
            context.submitted()
            self._query = physx.query(
                SimObjectType.CONTACT_SENSOR, contacts=[ContactSelection(ordered_ids, paired)], metadata=False
            ).wait()

        # Read targets, keyed by attribute token, and the slot of each sensor prim handle.
        self._attribute_of = {dictionary.intern_token(name).raw_id: name for name in _ATTRIBUTES}
        ids = np.array([sensor_id.raw_id for sensor_id in sensor_ids], dtype=np.uint64)
        self._id_order = np.argsort(ids, kind="stable").astype(np.int32)
        self._sorted_ids = ids[self._id_order]
        self._gathers = {}

    def _create_buffers(self) -> None:
        """Allocate Warp buffers, including the sensor-ordered copies of the OVPhysX read columns."""
        self._num_filter_shapes = len(self.cfg.filter_prim_paths_expr)
        self._device_is_cuda = wp.get_device(self._device).is_cuda
        self._history_length = max(self.cfg.history_length, 1)

        # Sensor data buffers (delegated to the data container).
        self._data._body_names = self.body_names
        self._data.create_buffers(
            num_envs=self._num_envs,
            num_sensors=self._num_sensors,
            num_filter_shapes=self._num_filter_shapes,
            history_length=self.cfg.history_length,
            track_pose=self.cfg.track_pose,
            track_air_time=self.cfg.track_air_time,
            track_contact_points=self.cfg.track_contact_points,
            track_friction_forces=self.cfg.track_friction_forces,
            device=self._device,
        )

        # The read columns are copied into these buffers, in sensor slot order, before each read
        # is released. Shape: [S, 3] for net forces, [S, F, 3] for the force matrices
        # (S = num_envs * num_sensors).
        flat_count = self._num_envs * self._num_sensors
        self._net_normal_forces_flat_buf = wp.zeros((flat_count, 3), dtype=wp.float32, device=self._device)
        self._net_friction_forces_flat_buf = wp.zeros((flat_count, 3), dtype=wp.float32, device=self._device)
        # Destination of each attribute, as a [S, lanes] float32 array.
        self._force_targets = {
            _NET_NORMAL_FORCE: self._net_normal_forces_flat_buf,
            _NET_FRICTION_FORCE: self._net_friction_forces_flat_buf,
        }
        self._force_names = [_NET_NORMAL_FORCE, _NET_FRICTION_FORCE]
        if self._num_filter_shapes > 0:
            matrix_shape = (flat_count, self._num_filter_shapes, 3)
            self._normal_force_matrix_flat_buf = wp.zeros(matrix_shape, dtype=wp.float32, device=self._device)
            self._friction_force_matrix_flat_buf = wp.zeros_like(self._normal_force_matrix_flat_buf)
            lanes = 3 * self._num_filter_shapes
            self._force_targets[_NORMAL_FORCE_MATRIX] = self._normal_force_matrix_flat_buf.reshape((flat_count, lanes))
            self._force_targets[_FRICTION_FORCE_MATRIX] = self._friction_force_matrix_flat_buf.reshape(
                (flat_count, lanes)
            )
            self._force_names += [_NORMAL_FORCE_MATRIX, _FRICTION_FORCE_MATRIX]
        else:
            self._normal_force_matrix_flat_buf = None
            self._friction_force_matrix_flat_buf = None

        # Filtered contact points are read only when the data is accessed: on a GPU scene they
        # make the read wait for the device once, to size the per-sensor arrays.
        self._detail_names = self._force_names
        if self.cfg.track_contact_points:
            self._detail_names = self._force_names + [_FILTERED_CONTACT_COUNT, _FILTERED_CONTACT_POINT]
            self._point_starts = np.full(flat_count, -1, dtype=np.int32)
            self._point_starts_buf = wp.empty(flat_count, dtype=wp.int32, device=self._device)
            self._points_buf = wp.empty(0, dtype=wp.vec3f, device=self._device)
            self._no_count_rows = wp.full(flat_count, -1, dtype=wp.int32, device=self._device)
            self._no_counts = wp.zeros((1, self._num_filter_shapes), dtype=wp.int32, device=self._device)
        # Pose buffer: [S, 7] for RIGID_BODY_POSE (px,py,pz,qx,qy,qz,qw).
        if self.cfg.track_pose:
            self._poses_flat_buf = wp.zeros((flat_count, 7), dtype=wp.float32, device=self._device)
        else:
            self._poses_flat_buf = None

    def _validate_rows(self) -> None:
        """Check once that the query reports every sensor on the sensor's device.

        Every force column must be a float32 ``[rows, lanes]`` array, so it can be gathered as is.
        """
        self._full_rows = None
        flat_count = len(self._sensor_paths)
        result = self._physx_instance.read(self._query, self._force_names).wait()
        try:
            while (group := result.fetch_next().wait()) is not None:
                if not group.tensors:
                    continue
                name = self._attribute_of[group.attribute.raw_id]
                tensor = group.tensors[0]
                lanes = self._force_targets[name].shape[1]
                if str(tensor.device) != str(wp.get_device(self._device)):
                    raise RuntimeError(
                        f"OVPhysX serves contact forces on '{tensor.device}', but the contact sensor runs on"
                        f" '{self._device}'."
                    )
                if tensor.dtype != wp.float32 or tuple(tensor.shape) != (group.prim_count, lanes):
                    raise RuntimeError(
                        f"OVPhysX column '{name}' has shape {tuple(tensor.shape)} and dtype {tensor.dtype};"
                        f" expected ({group.prim_count}, {lanes}) float32."
                    )
                rows = self._build_rows(group)
                if (missing := np.flatnonzero(rows < 0)).size:
                    paths = [self._sensor_paths[slot] for slot in missing[:8]]
                    raise RuntimeError(f"The contact query omitted sensor bodies {paths}; check their filter paths.")
                # A contact query reports its sensors in selection order, so a read that reports
                # them all has every slot at the row found here.
                if group.prim_count == flat_count and self._full_rows is None:
                    self._full_rows = wp.array(rows, dtype=wp.int32, device=self._device)
                del tensor, group
        finally:
            result.close()

    def _build_rows(self, group: Any) -> np.ndarray:
        """Return the row of each sensor slot in a fetched group, or -1 for a sensor it does not report."""
        ids = _PhysxContext.row_ids(self._dictionary, group)
        rows = np.full(len(self._sensor_paths), -1, dtype=np.int32)
        slots = self._slots_of(ids)
        found = slots >= 0
        rows[slots[found]] = np.flatnonzero(found).astype(np.int32)
        return rows

    def _slots_of(self, ids: np.ndarray) -> np.ndarray:
        """Return the sensor slot of each prim handle, or -1 for a prim that is not a sensor of this sensor."""
        if len(ids) == 0 or len(self._sorted_ids) == 0:
            return np.full(len(ids), -1, dtype=np.int32)
        position = np.minimum(np.searchsorted(self._sorted_ids, ids), len(self._sorted_ids) - 1)
        return np.where(self._sorted_ids[position] == ids, self._id_order[position], -1).astype(np.int32)

    def _row_map(self, group: Any) -> wp.array:
        """Return the column row of every sensor slot for a fetched group, as an int32 device array.

        A read that reports every sensor keeps the selection order checked at setup; only a read
        that leaves sensors out (a body that stopped reporting) is mapped through its prim list.
        Those slots read zero.
        """
        if self._full_rows is not None and group.prim_count == len(self._sensor_paths):
            return self._full_rows
        return wp.array(self._build_rows(group), dtype=wp.int32, device=self._device)

    def _read_contacts(self, names: list[str], env_mask: wp.array | None = None) -> None:
        """Read ``names`` in one OVPhysX read and copy them into the sensor-ordered buffers.

        Filtered contact points are averaged into ``contact_pos_w`` for the environments in
        ``env_mask`` (all when None). The columns are only valid until the read is released,
        so every copy is finished before it is.
        """
        result = self._physx_instance.read(self._query, names).wait()
        counts = None
        point_tensors = None
        try:
            while (group := result.fetch_next().wait()) is not None:
                if not group.tensors:
                    continue
                name = self._attribute_of[group.attribute.raw_id]
                if name == _FILTERED_CONTACT_POINT:
                    ids = _PhysxContext.row_ids(self._dictionary, group)
                    point_tensors = (list(group.tensors), self._slots_of(ids))
                    del group
                    continue
                rows = self._row_map(group)
                tensor = group.tensors[0]
                if name == _FILTERED_CONTACT_COUNT:
                    values = wp.array(
                        ptr=tensor.ptr,
                        shape=(group.prim_count, self._num_filter_shapes),
                        dtype=wp.int32,
                        device=tensor.device,
                        copy=False,
                    )
                    counts = (values, rows)
                else:
                    self._gather(name, tensor, rows)
                del tensor, group
            if _FILTERED_CONTACT_POINT in names:
                self._average_contact_points(counts, point_tensors, env_mask)
                del counts, point_tensors
            if self._device_is_cuda:
                # A contact read must not be released while device work still reads its columns.
                wp.synchronize_stream(wp.get_stream(self._device))
        finally:
            result.close()
            self._context.submitted()

    def _gather(self, name: str, column: wp.array, rows: wp.array) -> None:
        """Copy one force column into its sensor-ordered buffer.

        The launch is recorded once per attribute and replayed with the read's column, passed as a
        raw array descriptor so the recorded launch keeps no reference to the read's storage.
        """
        gather = self._gathers.get(name)
        if gather is None:
            dst = self._force_targets[name]
            # Recorded against the destination itself as a stand-in source of the same shape.
            command = wp.launch(
                gather_contact_rows,
                dim=dst.shape,
                inputs=[dst, rows],
                outputs=[dst],
                device=self._device,
                record_cmd=True,
            )
            gather = self._gathers[name] = [command, rows]
        command = gather[0]
        if gather[1] is not rows:
            command.set_param_at_index(1, rows)
            gather[1] = rows
        command.set_param_at_index_from_ctype(0, column.__ctype__())
        command.launch()

    def _average_contact_points(
        self, counts: tuple | None, point_tensors: tuple | None, env_mask: wp.array | None
    ) -> None:
        """Average the filtered contact points of every (env, body, filter) group into ``contact_pos_w``."""
        starts = self._point_starts
        starts.fill(-1)
        points = self._points_buf
        if counts is not None and point_tensors is not None:
            tensors, slots = point_tensors
            lengths = [int(tensor.shape[0]) for tensor in tensors]
            offsets = np.concatenate(([0], np.cumsum(lengths)))
            total = int(offsets[-1])
            valid = slots >= 0
            starts[slots[valid]] = offsets[:-1][valid]
            # The per-sensor arrays of one read usually lie back to back; then they are read in
            # place, otherwise they are packed into one buffer first.
            first = tensors[0].ptr
            stride = 3 * 4
            if all(tensor.ptr == first + offset * stride for tensor, offset in zip(tensors, offsets.tolist())):
                points = wp.array(ptr=first, shape=(total,), dtype=wp.vec3f, device=tensors[0].device, copy=False)
            else:
                if self._points_buf.shape[0] < total:
                    self._points_buf = wp.empty(total, dtype=wp.vec3f, device=self._device)
                points = self._points_buf
                for tensor, offset, length in zip(tensors, offsets.tolist(), lengths):
                    src = wp.array(ptr=tensor.ptr, shape=(length,), dtype=wp.vec3f, device=tensor.device, copy=False)
                    wp.copy(points, src, dest_offset=offset, count=length)
            count_values, count_rows = counts
        else:
            # No sensor has a contact point this step.
            count_values, count_rows = self._no_counts, self._no_count_rows
        self._point_starts_buf.assign(starts)
        wp.launch(
            average_filtered_contact_points,
            dim=(self._num_envs, self._num_sensors, self._num_filter_shapes),
            inputs=[points, self._point_starts_buf, count_values, count_rows, env_mask, self._num_envs],
            outputs=[self._data._contact_pos_w],
            device=self._device,
        )

    def _fetch_ovphysx_buffers(
        self, include_pose: bool = True, include_points: bool = False, env_mask: wp.array | None = None
    ) -> None:
        """Read the contact (and optionally pose) data from ovphysx into the flat buffers.

        All contact attributes of one call come from a single OVPhysX read over the kept query.

        Args:
            include_pose: Whether to also read the body poses when ``track_pose`` is enabled.
                The per-step refresh in :meth:`update` skips them since only the contact
                buffers carry the contact-loss transient. Defaults to True.
            include_points: Whether to also read the filtered contact points when
                ``track_contact_points`` is enabled, and average them into ``contact_pos_w``.
                Defaults to False.
            env_mask: Environments whose contact points are averaged. Defaults to None (all).
        """
        self._read_contacts(self._detail_names if include_points else self._force_names, env_mask)
        if self.cfg.track_pose and include_pose:
            self._backend_manager.update_kinematics()
            # Read pose into [num_envs * num_sensors, 7] float32.
            assert self._root_view is not None
            assert self._poses_flat_buf is not None
            self._root_view.read_into(TT.RIGID_BODY_POSE, self._poses_flat_buf)

    def _update_buffers_impl(self, env_mask: wp.array | None = None) -> None:
        """Read contact data from ovphysx and update sensor buffers."""
        env_mask = self._resolve_indices_and_mask(None, env_mask)

        # Pull aggregate forces into the pre-allocated flat buffer:
        # shape [num_envs * num_sensors, 3] float32 -> [num_envs * num_sensors] vec3f.
        self._fetch_ovphysx_buffers(include_points=self.cfg.track_contact_points, env_mask=env_mask)
        assert self._net_normal_forces_flat_buf is not None
        assert self._net_friction_forces_flat_buf is not None
        normal_forces_flat = self._net_normal_forces_flat_buf.view(wp.vec3f)
        friction_forces_flat = self._net_friction_forces_flat_buf.view(wp.vec3f)
        if self._normal_force_matrix_flat_buf is not None:
            normal_matrix_flat = self._normal_force_matrix_flat_buf.view(wp.vec3f)
            friction_matrix_flat = self._friction_force_matrix_flat_buf.view(wp.vec3f)
        else:
            normal_matrix_flat = None
            friction_matrix_flat = None

        wp.launch(
            update_net_forces_ovphysx_kernel,
            dim=(self._num_envs, self._num_sensors),
            inputs=[
                normal_forces_flat,
                friction_forces_flat,
                normal_matrix_flat,
                friction_matrix_flat,
                env_mask,
                self._num_envs,
                self._num_filter_shapes,
                self._history_length,
                self.cfg.force_threshold,
                self._elapsed_since_update,
            ],
            outputs=[
                self._data._net_normal_forces_w,
                self._data._net_normal_forces_w_history,
                self._data._normal_force_matrix_w,
                self._data._normal_force_matrix_w_history,
                self._data._current_air_time,
                self._data._current_contact_time,
                self._data._last_air_time,
                self._data._last_contact_time,
                self._data._net_forces_w,
                self._data._net_forces_w_history,
                self._data._force_matrix_w,
                self._data._force_matrix_w_history,
                self._data._net_friction_forces_w,
                self._data._net_friction_forces_w_history,
                self._data._friction_force_matrix_w,
                self._data._friction_force_matrix_w_history,
            ],
            device=self._device,
        )

        if self.cfg.track_pose:
            # Read pose into [num_envs * num_sensors, 7] float32 -> view as transformf.
            assert self._poses_flat_buf is not None
            poses_flat = self._poses_flat_buf.view(wp.transformf)
            wp.launch(
                split_flat_pose_to_pos_quat,
                dim=(self._num_envs, self._num_sensors),
                inputs=[poses_flat, env_mask, self._num_sensors],
                outputs=[self._data._pos_w, self._data._quat_w],
                device=self._device,
            )

    """
    Operations
    """

    def update(self, dt: float, force_recompute: bool = False) -> None:
        """Advances the sensor timestamp and refreshes the ovphysx contact buffers.

        PhysX zeroes the net contact force of a body only on the physics step where its contact
        is lost. A sensor that is refreshed lazily (on data access) would skip that step and keep
        reporting the last in-contact force until the next touchdown, so the contact forces are
        read on every physics step. The warp kernels that turn those buffers into sensor data
        remain lazy and only run when :attr:`data` is accessed. The body poses have no such
        transient and are only read on data access.

        Args:
            dt: Time elapsed since the previous sensor update [s].
            force_recompute: Whether to recompute the sensor buffers regardless of their
                configured update period. Defaults to False.
        """
        super().update(dt, force_recompute=force_recompute)
        # Skip the read if the base class already refreshed the buffers on this step, which it
        # does when the sensor carries a history buffer.
        if self._is_initialized and self._data_dirty:
            self._fetch_ovphysx_buffers(include_pose=False)

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        env_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        super().reset(None, env_mask)

        wp.launch(
            reset_contact_sensor_kernel,
            dim=(self._num_envs, self._num_sensors),
            inputs=[
                self._history_length,
                self._num_filter_shapes,
                env_mask,
                self._data._net_normal_forces_w,
                self._data._net_normal_forces_w_history,
                self._data._normal_force_matrix_w,
                self._data._normal_force_matrix_w_history,
            ],
            outputs=[
                self._data._current_air_time,
                self._data._last_air_time,
                self._data._current_contact_time,
                self._data._last_contact_time,
                self._data._friction_force_matrix_w,
                self._data._friction_force_matrix_w_history,
                self._data._contact_pos_w,
                self._data._net_forces_w,
                self._data._net_forces_w_history,
                self._data._force_matrix_w,
                self._data._force_matrix_w_history,
                self._data._net_friction_forces_w,
                self._data._net_friction_forces_w_history,
            ],
            device=self._device,
        )

    def compute_first_contact(self, dt: float, abs_tol: float | None = None) -> ProxyArray:
        """Boolean mask (as float) of bodies that established contact within ``dt`` [s].

        Outdated sensor buffers are refreshed before the comparison.

        Args:
            dt: Time window since contact establishment [s].
            abs_tol: Absolute tolerance for the comparison [s]. Defaults to None, in which case
                half the sensor update interval is used.

        Returns:
            Boolean tensor (1.0/0.0) of shape ``(num_envs, num_sensors)``.

        Raises:
            RuntimeError: If :attr:`ContactSensorCfg.track_air_time` is False.
        """
        if not self.cfg.track_air_time:
            raise RuntimeError(
                "The contact sensor is not configured to track contact time."
                " Please enable 'track_air_time' in the sensor configuration."
            )
        tol = self._resolve_first_transition_tolerance(abs_tol)
        # refresh lazily updated buffers so the timers reflect the current physics step
        self._update_outdated_buffers()
        wp.launch(
            compute_first_transition_kernel,
            dim=(self._num_envs, self._num_sensors),
            inputs=[float(dt + tol), self._data._current_contact_time],
            outputs=[self._data._first_transition],
            device=self._device,
        )
        return self._data._first_transition_ta

    def compute_first_air(self, dt: float, abs_tol: float | None = None) -> ProxyArray:
        """Boolean mask (as float) of bodies that broke contact within ``dt`` [s].

        Outdated sensor buffers are refreshed before the comparison.

        Args:
            dt: Time window since contact break [s].
            abs_tol: Absolute tolerance for the comparison [s]. Defaults to None, in which case
                half the sensor update interval is used.

        Returns:
            Boolean tensor (1.0/0.0) of shape ``(num_envs, num_sensors)``.

        Raises:
            RuntimeError: If :attr:`ContactSensorCfg.track_air_time` is False.
        """
        if not self.cfg.track_air_time:
            raise RuntimeError(
                "The contact sensor is not configured to track air time."
                " Please enable 'track_air_time' in the sensor configuration."
            )
        tol = self._resolve_first_transition_tolerance(abs_tol)
        # refresh lazily updated buffers so the timers reflect the current physics step
        self._update_outdated_buffers()
        wp.launch(
            compute_first_transition_kernel,
            dim=(self._num_envs, self._num_sensors),
            inputs=[float(dt + tol), self._data._current_air_time],
            outputs=[self._data._first_transition],
            device=self._device,
        )
        return self._data._first_transition_ta

    """
    Debug visualization
    """

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        """Toggle contact-marker visibility.

        The kitless OVPhysX flow has no Kit-based renderer, so visualization
        markers are effectively invisible. The hook is still wired so that
        callers setting ``cfg.debug_vis=True`` get an explicit warning rather
        than silent no-op behaviour.
        """
        if debug_vis and not getattr(self, "_warned_debug_vis_unavailable", False):
            logger.warning(
                "OVPhysX ContactSensor: debug visualization markers are not rendered under the "
                "kitless OVPhysX flow (no Kit renderer present). The hook runs but marker "
                "geometry will not appear."
            )
            self._warned_debug_vis_unavailable = True

    def _debug_vis_callback(self, event) -> None:
        """Per-frame visualization update.

        Under kitless OVPhysX this is a no-op -- there is no renderer driving
        the per-frame marker positions. The method exists so the base
        sensor's debug-vis lifecycle hooks have a callable target.
        """
        return

    """
    Internal simulation callbacks.
    """

    def _invalidate_initialize_callback(self, event) -> None:
        """Release native handles when the simulation stops."""
        super()._invalidate_initialize_callback(event)
        # Release the contact query; OVPhysX refuses to shut down while it is alive.
        if self._query is not None:
            with contextlib.suppress(Exception):
                self._query.close()
        self._query = None
        self._dictionary = None
        self._full_rows = None
        self._gathers = {}
        if self._pose_binding is not None:
            with contextlib.suppress(Exception):
                self._pose_binding.destroy()
        self._pose_binding = None
        # Drop the view too: it caches the same (now-destroyed) pose binding, so leaving it set
        # would keep a destroyed handle reachable. _initialize_impl rebuilds a fresh view on play.
        self._root_view = None
        self._physx_instance = None
