# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How each IsaacLab :class:`~isaaclab_ov.tensor_types.TensorType` maps to OVPhysX read/write attributes.

OVPhysX exposes simulation data as ``(object type, attribute)`` columns: a pose is a
``position`` column plus an ``orientation`` column, joint values come one row per degree of
freedom, and rows follow the engine's own order. The asset classes work with packed tensors
instead, for example ``[N, 7]`` poses or ``[N, D]`` joint values in articulation order. This
module is the table between the two; :class:`~isaaclab_ov.sim.views.OvPhysxView` applies it.

Angular units. On a rotational joint axis OVPhysX reports and accepts joint positions,
velocities, targets, limits and rate bounds in degrees, and drive gains per degree. IsaacLab
works in radians, so each column carries a :class:`Unit` that says how its value on a
rotational axis relates to the radian value. Values on a translational axis are never scaled.
"""

from __future__ import annotations

from enum import Enum
from typing import NamedTuple

from isaaclab_ov.tensor_types import TensorType as TT


class Unit(Enum):
    """How an OVPhysX joint column relates to IsaacLab's radian value on a rotational axis."""

    NONE = 0
    """No conversion."""
    PER_ANGLE = 1
    """The column is an angle or a rate: OVPhysX holds degrees, IsaacLab radians."""
    PER_INVERSE_ANGLE = 2
    """The column is a quantity per angle or per rate: OVPhysX holds it per degree."""


class Layout(Enum):
    """Which objects a tensor's rows and columns address."""

    BODY = "body"
    """``[N, ...]``: one row per rigid body or articulation link matched by the view."""
    BODY_SHAPE = "body_shape"
    """``[N, S, ...]``: one entry per collision shape of each matched body."""
    ROOT = "root"
    """``[N, ...]``: one row per articulation."""
    ROOT_SHAPE = "root_shape"
    """``[N, S, ...]``: one entry per collision shape of each articulation, link by link."""
    LINK = "link"
    """``[N, L, ...]``: one entry per link, in the articulation's link order."""
    DOF = "dof"
    """``[N, D, ...]``: one entry per degree of freedom, in the articulation's order."""
    FIXED_TENDON = "fixed_tendon"
    """``[N, T, ...]``: one entry per fixed tendon."""
    SPATIAL_TENDON = "spatial_tendon"
    """``[N, T, ...]``: one entry per spatial tendon."""
    DEFORMABLE_VOLUME = "deformable_volume"
    """``[N, V, ...]``: one entry per node or element of each volume deformable body."""
    DEFORMABLE_SURFACE = "deformable_surface"
    """``[N, V, ...]``: one entry per node or element of each surface deformable body."""
    DEFORMABLE_MATERIAL = "deformable_material"
    """``[M]``: one entry per deformable material."""


class Column(NamedTuple):
    """One OVPhysX attribute that fills part of a packed tensor's trailing dimension."""

    name: str
    """OVPhysX attribute name."""
    width: int = 1
    """Number of scalars this column contributes to each entry."""
    unit: Unit = Unit.NONE
    """Angular-unit rule of this column (joint columns only)."""


class Spec(NamedTuple):
    """Mapping of one :class:`TensorType` to OVPhysX columns."""

    layout: Layout
    columns: tuple[Column, ...]
    readable: bool = True
    writable: bool = True
    scalar: str = "float32"
    """Scalar element type: ``"float32"``, ``"int32"`` or ``"uint8"``."""
    matrix: bool = False
    """The single column carries its own trailing dimensions (inverse dynamics)."""


def _pose(position: str, orientation: str) -> tuple[Column, ...]:
    return Column(position, 3), Column(orientation, 4)


def _twist(linear: str, angular: str) -> tuple[Column, ...]:
    return Column(linear, 3), Column(angular, 3)


_ANGLE = Unit.PER_ANGLE
_INVERSE = Unit.PER_INVERSE_ANGLE

SPECS: dict[TT, Spec] = {
    # -- rigid bodies and, through a body view, articulation links --
    TT.RIGID_BODY_POSE: Spec(Layout.BODY, _pose("position", "orientation")),
    TT.RIGID_BODY_VELOCITY: Spec(Layout.BODY, _twist("linearVelocity", "angularVelocity")),
    TT.RIGID_BODY_ACCELERATION: Spec(Layout.BODY, _twist("linearAcceleration", "angularAcceleration"), writable=False),
    TT.RIGID_BODY_MASS: Spec(Layout.BODY, (Column("mass"),)),
    TT.RIGID_BODY_INERTIA: Spec(Layout.BODY, (Column("inertia", 9),)),
    TT.RIGID_BODY_COM_POSE: Spec(Layout.BODY, _pose("centerOfMassPosition", "centerOfMassOrientation")),
    TT.RIGID_BODY_INV_MASS: Spec(Layout.BODY, (Column("inverseMass"),), writable=False),
    TT.RIGID_BODY_INV_INERTIA: Spec(Layout.BODY, (Column("inverseInertia", 9),), writable=False),
    TT.RIGID_BODY_DISABLE_SIMULATION: Spec(Layout.BODY, (Column("disableSimulation"),), scalar="uint8"),
    TT.RIGID_BODY_DISABLE_GRAVITY: Spec(Layout.BODY, (Column("disableGravity"),), scalar="uint8"),
    TT.RIGID_BODY_FORCE: Spec(Layout.BODY, (Column("force", 3),), readable=False),
    TT.RIGID_BODY_WRENCH: Spec(Layout.BODY, (Column("wrench", 9),), readable=False),
    TT.RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION: Spec(
        Layout.BODY_SHAPE, (Column("staticFriction"), Column("dynamicFriction"), Column("restitution"))
    ),
    TT.RIGID_BODY_CONTACT_OFFSET: Spec(Layout.BODY_SHAPE, (Column("contactOffset"),)),
    TT.RIGID_BODY_REST_OFFSET: Spec(Layout.BODY_SHAPE, (Column("restOffset"),)),
    # -- whole articulations --
    TT.ARTICULATION_ROOT_POSE: Spec(Layout.ROOT, _pose("rootPosition", "rootOrientation")),
    TT.ARTICULATION_ROOT_VELOCITY: Spec(Layout.ROOT, _twist("rootLinearVelocity", "rootAngularVelocity")),
    TT.ARTICULATION_MASS_CENTER_WORLD: Spec(Layout.ROOT, (Column("centerOfMassWorld", 3),), writable=False),
    TT.ARTICULATION_MASS_CENTER_LOCAL: Spec(Layout.ROOT, (Column("centerOfMassLocal", 3),), writable=False),
    TT.ARTICULATION_CENTROIDAL_MOMENTUM: Spec(
        Layout.ROOT, (Column("centroidalMomentum"),), writable=False, matrix=True
    ),
    TT.ARTICULATION_JACOBIAN: Spec(Layout.ROOT, (Column("jacobian"),), writable=False, matrix=True),
    TT.ARTICULATION_MASS_MATRIX: Spec(Layout.ROOT, (Column("massMatrix"),), writable=False, matrix=True),
    TT.ARTICULATION_CORIOLIS_AND_CENTRIFUGAL_FORCE: Spec(
        Layout.ROOT, (Column("coriolisForce"),), writable=False, matrix=True
    ),
    TT.ARTICULATION_GRAVITY_FORCE: Spec(Layout.ROOT, (Column("gravityForce"),), writable=False, matrix=True),
    TT.ARTICULATION_SHAPE_FRICTION_AND_RESTITUTION: Spec(
        Layout.ROOT_SHAPE, (Column("staticFriction"), Column("dynamicFriction"), Column("restitution"))
    ),
    TT.ARTICULATION_CONTACT_OFFSET: Spec(Layout.ROOT_SHAPE, (Column("contactOffset"),)),
    TT.ARTICULATION_REST_OFFSET: Spec(Layout.ROOT_SHAPE, (Column("restOffset"),)),
    # -- articulation links --
    # OVPhysX cannot write a link's pose or velocity, and a write through an articulation view is
    # refused. The two types stay nominally writable because a rigid object collection addresses
    # its bodies under these names, mapped onto the rigid-body tensors.
    TT.ARTICULATION_LINK_POSE: Spec(Layout.LINK, _pose("position", "orientation")),
    TT.ARTICULATION_LINK_VELOCITY: Spec(Layout.LINK, _twist("linearVelocity", "angularVelocity")),
    TT.ARTICULATION_LINK_ACCELERATION: Spec(
        Layout.LINK, _twist("linearAcceleration", "angularAcceleration"), writable=False
    ),
    TT.ARTICULATION_LINK_WRENCH: Spec(Layout.LINK, (Column("wrench", 9),), readable=False),
    TT.ARTICULATION_LINK_INCOMING_JOINT_FORCE: Spec(
        Layout.LINK, (Column("linkIncomingJointForce", 6),), writable=False
    ),
    TT.ARTICULATION_BODY_MASS: Spec(Layout.LINK, (Column("mass"),)),
    TT.ARTICULATION_BODY_COM_POSE: Spec(Layout.LINK, _pose("centerOfMassPosition", "centerOfMassOrientation")),
    TT.ARTICULATION_BODY_INERTIA: Spec(Layout.LINK, (Column("inertia", 9),)),
    TT.ARTICULATION_BODY_INV_MASS: Spec(Layout.LINK, (Column("inverseMass"),), writable=False),
    TT.ARTICULATION_BODY_INV_INERTIA: Spec(Layout.LINK, (Column("inverseInertia", 9),), writable=False),
    TT.ARTICULATION_BODY_DISABLE_GRAVITY: Spec(Layout.LINK, (Column("disableGravity"),), scalar="uint8"),
    # -- articulation degrees of freedom --
    TT.ARTICULATION_DOF_POSITION: Spec(Layout.DOF, (Column("jointPosition", 1, _ANGLE),)),
    TT.ARTICULATION_DOF_VELOCITY: Spec(Layout.DOF, (Column("jointVelocity", 1, _ANGLE),)),
    TT.ARTICULATION_DOF_POSITION_TARGET: Spec(Layout.DOF, (Column("jointPositionTarget", 1, _ANGLE),)),
    TT.ARTICULATION_DOF_VELOCITY_TARGET: Spec(Layout.DOF, (Column("jointVelocityTarget", 1, _ANGLE),)),
    TT.ARTICULATION_DOF_ACTUATION_FORCE: Spec(Layout.DOF, (Column("jointActuationForce"),)),
    TT.ARTICULATION_DOF_PROJECTED_JOINT_FORCE: Spec(Layout.DOF, (Column("jointProjectedForce"),), writable=False),
    TT.ARTICULATION_DOF_STIFFNESS: Spec(Layout.DOF, (Column("jointStiffness", 1, _INVERSE),)),
    TT.ARTICULATION_DOF_DAMPING: Spec(Layout.DOF, (Column("jointDamping", 1, _INVERSE),)),
    TT.ARTICULATION_DOF_LIMIT: Spec(Layout.DOF, (Column("jointLimit", 2, _ANGLE),)),
    TT.ARTICULATION_DOF_MAX_VELOCITY: Spec(Layout.DOF, (Column("jointMaxVelocity", 1, _ANGLE),)),
    TT.ARTICULATION_DOF_MAX_FORCE: Spec(Layout.DOF, (Column("jointMaxForce"),)),
    TT.ARTICULATION_DOF_ARMATURE: Spec(Layout.DOF, (Column("jointArmature"),)),
    TT.ARTICULATION_DOF_FRICTION_PROPERTIES: Spec(
        Layout.DOF,
        (
            Column("jointStaticFriction"),
            Column("jointDynamicFriction"),
            Column("jointViscousFriction", 1, _INVERSE),
        ),
    ),
    TT.ARTICULATION_DOF_DRIVE_MODEL: Spec(
        Layout.DOF,
        (
            Column("jointSpeedEffortGradient", 1, _ANGLE),
            Column("jointMaxActuatorVelocity", 1, _ANGLE),
            Column("jointVelocityDependentResistance", 1, _INVERSE),
        ),
    ),
    TT.ARTICULATION_DOF_DRIVE_TYPE: Spec(Layout.DOF, (Column("jointDriveType"),), writable=False, scalar="uint8"),
    # -- tendons --
    TT.ARTICULATION_FIXED_TENDON_STIFFNESS: Spec(Layout.FIXED_TENDON, (Column("tendonStiffness"),)),
    TT.ARTICULATION_FIXED_TENDON_DAMPING: Spec(Layout.FIXED_TENDON, (Column("tendonDamping"),)),
    TT.ARTICULATION_FIXED_TENDON_LIMIT_STIFFNESS: Spec(Layout.FIXED_TENDON, (Column("tendonLimitStiffness"),)),
    TT.ARTICULATION_FIXED_TENDON_LIMIT: Spec(Layout.FIXED_TENDON, (Column("tendonLimit", 2),)),
    TT.ARTICULATION_FIXED_TENDON_REST_LENGTH: Spec(Layout.FIXED_TENDON, (Column("tendonRestLength"),)),
    TT.ARTICULATION_FIXED_TENDON_OFFSET: Spec(Layout.FIXED_TENDON, (Column("tendonOffset"),)),
    TT.ARTICULATION_SPATIAL_TENDON_STIFFNESS: Spec(Layout.SPATIAL_TENDON, (Column("tendonStiffness"),)),
    TT.ARTICULATION_SPATIAL_TENDON_DAMPING: Spec(Layout.SPATIAL_TENDON, (Column("tendonDamping"),)),
    TT.ARTICULATION_SPATIAL_TENDON_LIMIT_STIFFNESS: Spec(Layout.SPATIAL_TENDON, (Column("tendonLimitStiffness"),)),
    TT.ARTICULATION_SPATIAL_TENDON_OFFSET: Spec(Layout.SPATIAL_TENDON, (Column("tendonOffset"),)),
    # -- deformable bodies --
    TT.DEFORMABLE_SIM_NODAL_POSITION: Spec(Layout.DEFORMABLE_VOLUME, (Column("points", 3),)),
    TT.DEFORMABLE_SIM_NODAL_VELOCITY: Spec(Layout.DEFORMABLE_VOLUME, (Column("velocities", 3),)),
    TT.DEFORMABLE_SIM_KINEMATIC_TARGET: Spec(Layout.DEFORMABLE_VOLUME, (Column("kinematicTarget", 4),)),
    TT.DEFORMABLE_REST_NODAL_POSITION: Spec(Layout.DEFORMABLE_VOLUME, (Column("restPoints", 3),), writable=False),
    TT.DEFORMABLE_SIM_ELEMENT_INDICES: Spec(
        Layout.DEFORMABLE_VOLUME, (Column("simElementIndices", 4),), writable=False, scalar="int32"
    ),
    TT.DEFORMABLE_COLLISION_ELEMENT_INDICES: Spec(
        Layout.DEFORMABLE_VOLUME, (Column("collisionElementIndices", 4),), writable=False, scalar="int32"
    ),
    TT.SURFACE_DEFORMABLE_SIM_POSITION: Spec(Layout.DEFORMABLE_SURFACE, (Column("points", 3),)),
    TT.SURFACE_DEFORMABLE_SIM_VELOCITY: Spec(Layout.DEFORMABLE_SURFACE, (Column("velocities", 3),)),
    TT.SURFACE_DEFORMABLE_REST_POSITION: Spec(Layout.DEFORMABLE_SURFACE, (Column("restPoints", 3),), writable=False),
    TT.SURFACE_DEFORMABLE_SIM_ELEMENT_INDICES: Spec(
        Layout.DEFORMABLE_SURFACE, (Column("simElementIndices", 3),), writable=False, scalar="int32"
    ),
    # -- deformable materials --
    TT.DEFORMABLE_MATERIAL_DYNAMIC_FRICTION: Spec(Layout.DEFORMABLE_MATERIAL, (Column("deformableDynamicFriction"),)),
    TT.DEFORMABLE_MATERIAL_YOUNGS_MODULUS: Spec(Layout.DEFORMABLE_MATERIAL, (Column("deformableYoungsModulus"),)),
    TT.DEFORMABLE_MATERIAL_POISSONS_RATIO: Spec(Layout.DEFORMABLE_MATERIAL, (Column("deformablePoissonsRatio"),)),
    TT.DEFORMABLE_MATERIAL_ELASTICITY_DAMPING: Spec(
        Layout.DEFORMABLE_MATERIAL, (Column("deformableElasticityDamping"),)
    ),
    TT.DEFORMABLE_MATERIAL_BENDING_STIFFNESS: Spec(Layout.DEFORMABLE_MATERIAL, (Column("deformableBendingStiffness"),)),
    TT.DEFORMABLE_MATERIAL_THICKNESS: Spec(Layout.DEFORMABLE_MATERIAL, (Column("deformableThickness"),)),
    TT.DEFORMABLE_MATERIAL_BENDING_DAMPING: Spec(Layout.DEFORMABLE_MATERIAL, (Column("deformableBendingDamping"),)),
}
"""Every addressable :class:`TensorType` and the OVPhysX columns that make it up."""

LINK_WRITABLE_COLUMNS: frozenset[str] = frozenset(
    {
        "mass",
        "inertia",
        "centerOfMassPosition",
        "centerOfMassOrientation",
        "disableGravity",
        "staticFriction",
        "dynamicFriction",
        "restitution",
        "contactOffset",
        "restOffset",
        "force",
        "wrench",
    }
)
"""Body columns OVPhysX accepts on an articulation link (the rest can be written on rigid bodies only)."""
