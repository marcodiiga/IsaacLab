# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""In-memory stand-in for the OVPhysX ``PhysX.query`` / ``PhysX.read`` / ``PhysX.write`` API.

:class:`FakePhysX` lets unit tests drive :class:`~isaaclab_ov.sim.views.OvPhysxView` without a
simulation. It keeps its data the way the engine hands it out, so that a view which forgets a
conversion or a reordering reads or writes the wrong values:

- every object type has its own rows in "database" order, which :meth:`FakePhysX.shuffle`
  makes differ from both the order objects were added and IsaacLab's path order;
- articulation links have their own rows, in an order unrelated to the articulation's link order;
- joints have one row per degree of freedom, the rows of one joint next to each other, and hold
  angles (and rates, targets, limits) in degrees and gains per degree on rotational axes;
- articulations carry the metadata columns the engine reports (``linkPath``, ``dofJointPath``,
  ``dofAxisIndex``, ``dofAxisKind``, ``dofJointType``, ``linkInboundJoint``, the counts, ...);
- a write session hands out staging columns filled with NaN, and a commit copies only the rows
  its mask selects, so a commit of rows the caller did not fill shows up as NaN in the store.

Prim and token handles are the real ``ovstage`` handle classes; the path dictionary is a fake.
This module needs the ``ovphysx`` and ``ovstage`` wheels and is not imported by the package.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import ovstage
import warp as wp
from ovphysx.types import SimObjectType

ST = SimObjectType

# PhysX joint types and articulation axis ids, as the engine reports them.
PRISMATIC = 1
REVOLUTE = 2
SPHERICAL = 4
TWIST, SWING1, SWING2, AXIS_X, AXIS_Y, AXIS_Z = range(6)

FLOAT_MAX = float(np.finfo(np.float32).max)
"""The value the engine reports for "no limit"."""

# Attribute dtypes other than float32.
_DTYPES: dict[str, Any] = {
    "disableSimulation": np.uint8,
    "disableGravity": np.uint8,
    "isFixedBase": np.uint8,
    "linkPath": np.uint64,
    "linkInboundJoint": np.uint64,
    "dofJointPath": np.uint64,
    "fixedTendonRoot": np.uint64,
    "fixedTendonInstance": np.uint64,
    "spatialTendonRoot": np.uint64,
    "spatialTendonInstance": np.uint64,
    "dofAxisIndex": np.int32,
    "dofAxisKind": np.int32,
    "dofJointType": np.int32,
    "dofCount": np.int32,
    "linkCount": np.int32,
    "jointCount": np.int32,
    "shapeCount": np.int32,
    "fixedTendonCount": np.int32,
    "spatialTendonCount": np.int32,
}

# Columns that live on the simulation device; every other column is served from host memory.
_DEVICE_COLUMNS = frozenset(
    {
        "position",
        "orientation",
        "linearVelocity",
        "angularVelocity",
        "linearAcceleration",
        "angularAcceleration",
        "force",
        "wrench",
        "rootPosition",
        "rootOrientation",
        "rootLinearVelocity",
        "rootAngularVelocity",
        "jointPosition",
        "jointVelocity",
        "jointPositionTarget",
        "jointVelocityTarget",
        "jointActuationForce",
    }
)

_WRITE_ONLY = frozenset({"force", "wrench"})
_READ_ONLY = frozenset(
    {
        "linearAcceleration",
        "angularAcceleration",
        "inverseMass",
        "inverseInertia",
        "shapeCount",
        "jointProjectedForce",
    }
    | {name for name, dtype in _DTYPES.items() if dtype is not np.uint8}
    | {"isFixedBase"}
)
# The body columns the engine accepts on an articulation link; its pose and velocity follow the joints.
_LINK_WRITABLE = frozenset(
    {"mass", "inertia", "centerOfMassPosition", "centerOfMassOrientation", "disableGravity", "force", "wrench"}
)

_BODY_COLUMNS = {
    "position": 3,
    "orientation": 4,
    "linearVelocity": 3,
    "angularVelocity": 3,
    "linearAcceleration": 3,
    "angularAcceleration": 3,
    "mass": 1,
    "inertia": 9,
    "inverseMass": 1,
    "inverseInertia": 9,
    "centerOfMassPosition": 3,
    "centerOfMassOrientation": 4,
    "disableGravity": 1,
    "force": 3,
    "wrench": 9,
}
_JOINT_COLUMNS = {
    "jointPosition": 1,
    "jointVelocity": 1,
    "jointPositionTarget": 1,
    "jointVelocityTarget": 1,
    "jointActuationForce": 1,
    "jointStiffness": 1,
    "jointDamping": 1,
    "jointLimit": 2,
    "jointMaxVelocity": 1,
    "jointMaxForce": 1,
    "jointArmature": 1,
}


class _Done:
    """A finished operation."""

    def __init__(self, value: Any = None) -> None:
        self._value = value

    def wait(self, *, timeout_ns: int | None = None) -> Any:
        return self._value

    @property
    def result(self) -> Any:
        return self._value


class FakePathDictionary:
    """Interns prim paths, tokens and prim lists to integer handles."""

    def __init__(self) -> None:
        self._paths: list[str] = [""]
        self._path_ids: dict[str, int] = {}
        self._tokens: list[str] = [""]
        self._token_ids: dict[str, int] = {}
        self._lists: list[list[int]] = [[]]

    def intern_path(self, path: str) -> ovstage.PrimPath:
        raw_id = self._path_ids.get(path)
        if raw_id is None:
            raw_id = self._path_ids[path] = len(self._paths)
            self._paths.append(path)
        return ovstage.PrimPath(raw_id)

    def path_to_string(self, primpath: ovstage.PrimPath) -> str:
        return self._paths[primpath.raw_id]

    def intern_token(self, string: str) -> ovstage.Token:
        raw_id = self._token_ids.get(string)
        if raw_id is None:
            raw_id = self._token_ids[string] = len(self._tokens)
            self._tokens.append(string)
        return ovstage.Token(raw_id)

    def token_to_string(self, token: ovstage.Token) -> str:
        return self._tokens[token.raw_id]

    def create_path_list(self, raw_ids: list[int]) -> ovstage.PrimPathList:
        self._lists.append(list(raw_ids))
        return ovstage.PrimPathList(len(self._lists) - 1)

    def get_paths(self, path_list: ovstage.PrimPathList) -> list[ovstage.PrimPath]:
        return [ovstage.PrimPath(raw_id) for raw_id in self._lists[path_list.raw_id]]


class _Row:
    """One engine row: the prim it belongs to and its attribute values."""

    __slots__ = ("prim", "values")

    def __init__(self, prim: int, values: dict[str, np.ndarray]) -> None:
        self.prim = prim
        self.values = values


class _Group:
    """A fetched read or write group (the fields the view uses)."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


class FakeQuery:
    """A kept selection of rows of one object type."""

    def __init__(self, physx: FakePhysX, object_type: SimObjectType, rows: list[_Row]) -> None:
        self._physx = physx
        self.object_type = object_type
        self.rows = rows
        self.dictionary = physx.dictionary
        self.prim_list = physx.dictionary.create_path_list([row.prim for row in rows])
        self.closed = False

    def close(self) -> _Done:
        self.closed = True
        self._physx.open_queries.discard(self)
        return _Done()

    def chunks(self) -> list[tuple[int, int]]:
        size = self._physx.group_size or max(len(self.rows), 1)
        return [(start, min(size, len(self.rows) - start)) for start in range(0, len(self.rows), size)]


class _ReadResult:
    def __init__(self, groups: list[_Group]) -> None:
        self._groups = list(groups)

    def fetch_next(self) -> _Done:
        return _Done(self._groups.pop(0) if self._groups else None)

    def close(self) -> _Done:
        self._groups.clear()
        return _Done()


class _WriteSession:
    def __init__(self, physx: FakePhysX, query: FakeQuery, names: list[str], groups: list[_Group]) -> None:
        self._physx = physx
        self._query = query
        self._names = names
        self._groups = list(groups)

    def fetch_next(self) -> _Done:
        return _Done(self._groups.pop(0) if self._groups else None)

    def commit(
        self, group: _Group, cuda_stream: int = 0, cuda_wait_event: int = 0, *, mask: Any = None, **_: Any
    ) -> _Done:
        staging = group.tensors[0]
        if staging.device.is_cuda:
            wp.synchronize_device(staging.device)
        values = staging.numpy().reshape(group.prim_count, -1)
        if mask is None:
            selected = np.ones(group.prim_count, dtype=bool)
        else:
            if isinstance(mask, wp.array):
                if str(mask.device) != str(staging.device):
                    raise ValueError(f"commit mask on {mask.device}, group on {staging.device}")
                if mask.device.is_cuda:
                    wp.synchronize_device(mask.device)
                mask = mask.numpy()
            elif staging.device.is_cuda:
                raise ValueError("commit mask must be on the group's device")
            mask = np.asarray(mask)
            if mask.ndim != 1 or mask.shape[0] != group.prim_count or mask.dtype not in (np.bool_, np.uint8):
                raise ValueError(f"commit mask {mask.dtype}{mask.shape} does not match {group.prim_count} rows")
            selected = mask.astype(bool)
        name = self._names[group.attribute_index]
        rows = self._query.rows[group.prim_offset : group.prim_offset + group.prim_count]
        written = []
        for row, value, chosen in zip(rows, values, selected):
            if chosen:
                row.values[name] = value.astype(row.values[name].dtype).reshape(row.values[name].shape)
                written.append(row)
        self._physx.commits.append((name, [self._physx.dictionary._paths[row.prim] for row in written]))
        return _Done()

    def close(self) -> _Done:
        self._groups.clear()
        return _Done()


class FakePhysX:
    """An engine holding rigid bodies and articulations, served through query / read / write.

    Args:
        device: Device of the simulated state columns (``"cpu"`` or a CUDA device); properties
            such as masses and joint gains stay in host memory, as in the engine.
        group_size: Largest number of rows in one fetched group. A smaller value splits a
            query's rows over several groups that share one prim list.
    """

    def __init__(self, device: str = "cpu", group_size: int | None = None) -> None:
        self.device = device
        self.group_size = group_size
        self.dictionary = FakePathDictionary()
        self._blocks: dict[SimObjectType, list[list[_Row]]] = {}
        self._serial = 0
        self.open_queries: set[FakeQuery] = set()
        self.queries_opened = 0
        self.commits: list[tuple[str, list[str]]] = []
        """``(attribute, prim paths of the committed rows)`` per commit, in order."""

    # -- building the scene ------------------------------------------------------

    def _id(self, path: str) -> int:
        return self.dictionary.intern_path(path).raw_id

    def _defaults(self, widths: dict[str, int]) -> dict[str, np.ndarray]:
        """Distinct values per row, so that a row mix-up is visible."""
        self._serial += 1
        values = {}
        for name, width in widths.items():
            dtype = _DTYPES.get(name, np.float32)
            if dtype is np.uint8:
                values[name] = np.full(width, self._serial % 2, dtype=dtype)
            else:
                values[name] = (self._serial * 10 + np.arange(width)).astype(dtype)
        return values

    def _add(self, object_type: SimObjectType, rows: list[_Row]) -> None:
        self._blocks.setdefault(object_type, []).append(rows)

    def add_rigid_body(self, path: str, **values: Any) -> None:
        """Add a rigid body; ``values`` override attribute values by name."""
        row = self._defaults(_BODY_COLUMNS | {"disableSimulation": 1})
        row["shapeCount"] = np.array([1], dtype=np.int32)
        row.update(
            {name: np.asarray(value, dtype=_DTYPES.get(name, np.float32)).reshape(-1) for name, value in values.items()}
        )
        self._add(ST.RIGID_BODY, [_Row(self._id(path), row)])

    def add_articulation(
        self,
        root: str,
        links: list[str],
        joints: list[tuple[str, str, int, list[int]]],
        *,
        fixed_base: bool = False,
    ) -> None:
        """Add an articulation whose row prim is ``root``.

        Args:
            root: Articulation prim; links and joints are its children.
            links: Link names in the articulation's link order, root link first.
            joints: ``(name, child link, joint type, axis kinds)`` per joint with degrees of freedom,
                in the articulation's degree-of-freedom order.
            fixed_base: Whether the articulation has a fixed base.
        """
        link_ids = [self._id(f"{root}/{link}") for link in links]
        joint_ids = {name: self._id(f"{root}/{name}") for name, *_ in joints}
        inbound = [0] * len(links)
        dof_joint, dof_axis, dof_kind, dof_type = [], [], [], []
        for name, child, joint_type, kinds in joints:
            inbound[links.index(child)] = joint_ids[name]
            for axis, kind in enumerate(kinds):
                dof_joint.append(joint_ids[name])
                dof_axis.append(axis)
                dof_kind.append(kind)
                dof_type.append(joint_type)
        meta = self._defaults(
            {"rootPosition": 3, "rootOrientation": 4, "rootLinearVelocity": 3, "rootAngularVelocity": 3}
        )
        meta.update(
            linkPath=np.array(link_ids, dtype=np.uint64),
            linkInboundJoint=np.array(inbound, dtype=np.uint64),
            dofJointPath=np.array(dof_joint, dtype=np.uint64),
            dofAxisIndex=np.array(dof_axis, dtype=np.int32),
            dofAxisKind=np.array(dof_kind, dtype=np.int32),
            dofJointType=np.array(dof_type, dtype=np.int32),
            dofCount=np.array([len(dof_joint)], dtype=np.int32),
            linkCount=np.array([len(links)], dtype=np.int32),
            jointCount=np.array([len(joints)], dtype=np.int32),
            isFixedBase=np.array([int(fixed_base)], dtype=np.uint8),
            shapeCount=np.array([len(links)], dtype=np.int32),
            fixedTendonCount=np.array([0], dtype=np.int32),
            spatialTendonCount=np.array([0], dtype=np.int32),
            fixedTendonRoot=np.zeros(0, dtype=np.uint64),
            fixedTendonInstance=np.zeros(0, dtype=np.uint64),
            spatialTendonRoot=np.zeros(0, dtype=np.uint64),
            spatialTendonInstance=np.zeros(0, dtype=np.uint64),
        )
        self._add(ST.ARTICULATION, [_Row(self._id(root), meta)])
        for link_id in link_ids:
            row = self._defaults(_BODY_COLUMNS)
            row["shapeCount"] = np.array([1], dtype=np.int32)
            self._add(ST.ARTICULATION_LINK, [_Row(link_id, row)])
        for name, _, _, kinds in joints:
            self._add(ST.ARTICULATION_JOINT, [_Row(joint_ids[name], self._defaults(_JOINT_COLUMNS)) for _ in kinds])

    def shuffle(self, seed: int = 0) -> None:
        """Put every object type's rows in a scrambled database order (a joint's rows stay together)."""
        rng = np.random.default_rng(seed)
        for object_type, blocks in self._blocks.items():
            self._blocks[object_type] = [blocks[index] for index in rng.permutation(len(blocks))]

    # -- inspecting the store ----------------------------------------------------

    def _rows(self, object_type: SimObjectType) -> list[_Row]:
        return [row for block in self._blocks.get(object_type, []) for row in block]

    def row_paths(self, object_type: SimObjectType) -> list[str]:
        """Prim path of every row of ``object_type``, in database order."""
        return [self.dictionary._paths[row.prim] for row in self._rows(object_type)]

    def rows_of(self, path: str, object_type: SimObjectType) -> list[_Row]:
        raw_id = self.dictionary._path_ids[path]
        return [row for row in self._rows(object_type) if row.prim == raw_id]

    def value(self, path: str, name: str, object_type: SimObjectType = ST.RIGID_BODY) -> np.ndarray:
        """Stored value of ``name`` on the rows of ``path`` (one row per degree of freedom for a joint)."""
        rows = self.rows_of(path, object_type)
        return np.stack([row.values[name] for row in rows]) if len(rows) > 1 else rows[0].values[name].copy()

    def set_value(self, path: str, name: str, values: Any, object_type: SimObjectType = ST.RIGID_BODY) -> None:
        """Overwrite ``name`` on the rows of ``path``; a joint takes one value (or row) per degree of freedom."""
        rows = self.rows_of(path, object_type)
        values = np.asarray(values, dtype=_DTYPES.get(name, np.float32)).reshape(len(rows), -1)
        for row, value in zip(rows, values):
            row.values[name] = value.copy()

    # -- the API the view uses -----------------------------------------------------

    def wait_all(self, *, timeout_ns: int | None = None) -> None:
        """Every fake operation finishes when it is submitted."""

    def query(self, object_type: SimObjectType, *, prim_paths: Any = None, metadata: bool = False, **_: Any) -> _Done:
        rows = self._rows(object_type)
        if prim_paths is not None:
            wanted = {int(getattr(prim, "raw_id", prim)) for prim in prim_paths}
            rows = [row for row in rows if row.prim in wanted]
        query = FakeQuery(self, object_type, rows)
        self.open_queries.add(query)
        self.queries_opened += 1
        return _Done(query)

    def _column(self, query: FakeQuery, name: str, start: int, count: int) -> np.ndarray | None:
        rows = query.rows[start : start + count]
        if not rows or name not in rows[0].values:
            return None
        width = max(row.values[name].size for row in query.rows)
        if width == 0:
            return None  # the engine omits a zero-width group
        column = np.zeros((count, width), dtype=rows[0].values[name].dtype)
        for index, row in enumerate(rows):
            column[index, : row.values[name].size] = row.values[name]
        return column[:, 0].copy() if width == 1 else column

    def _device_of(self, name: str) -> str:
        return self.device if name in _DEVICE_COLUMNS else "cpu"

    def read(self, query: FakeQuery, attributes: list[str], **_: Any) -> _Done:
        assert not query.closed, "read on a closed query"
        groups = []
        for name in attributes:
            if name in _WRITE_ONLY:
                continue
            for start, count in query.chunks():
                column = self._column(query, name, start, count)
                if column is None:
                    continue
                groups.append(
                    _Group(
                        attribute=self.dictionary.intern_token(name),
                        prim_list=query.prim_list,
                        prim_offset=start,
                        prim_count=count,
                        is_array=False,
                        is_delete=False,
                        tensors=[wp.array(column, device=self._device_of(name))],
                    )
                )
        return _Done(_ReadResult(groups))

    def write(self, query: FakeQuery, attributes: list[str], **_: Any) -> _Done:
        assert not query.closed, "write on a closed query"
        names = list(attributes)
        groups = []
        for index, name in enumerate(names):
            if name in _READ_ONLY or (query.object_type == ST.ARTICULATION_LINK and name not in _LINK_WRITABLE):
                raise RuntimeError(f"{name!r} cannot be written on {query.object_type.name}")
            for start, count in query.chunks():
                column = self._column(query, name, start, count)
                if column is None:
                    continue
                fill = 255 if column.dtype == np.uint8 else np.nan
                groups.append(
                    _Group(
                        attribute=self.dictionary.intern_token(name),
                        attribute_index=index,
                        prim_list=query.prim_list,
                        prim_offset=start,
                        prim_count=count,
                        tensors=[wp.array(np.full_like(column, fill), device=self._device_of(name))],
                    )
                )
        return _Done(_WriteSession(self, query, names, groups))
