# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""IsaacLab's vocabulary of OVPhysX simulation tensors, with short aliases.

Each :class:`TensorType` member names one packed tensor the OVPhysX backend reads or
writes, with the layout the asset classes use, for example ``[N, 7]`` poses or
``[N, D]`` joint values in articulation order. The members are IsaacLab's own:
:class:`~isaaclab_ov.sim.views.OvPhysxView` maps each one to the object type and
attributes of the OVPhysX ``PhysX.query`` / ``PhysX.read`` / ``PhysX.write`` API.

Use the module-level short aliases:
    import isaaclab_ov.tensor_types as TT
    TT.DOF_STIFFNESS  # resolves to TensorType.ARTICULATION_DOF_STIFFNESS

This module is pure Python with no native dependencies, so it is always safe to
import regardless of USD state or native library loading.
"""

from enum import IntEnum


class TensorType(IntEnum):
    """Packed simulation tensors addressed by :class:`~isaaclab_ov.sim.views.OvPhysxView`.

    ``N`` is the number of instances matched by a view, ``L`` links, ``D`` degrees of
    freedom, ``S`` collision shapes, ``T`` tendons and ``V`` simulation nodes.
    """

    INVALID = 0
    # -- Rigid body state --
    RIGID_BODY_POSE = 1  # [N, 7]  world pose (px, py, pz, qx, qy, qz, qw)
    RIGID_BODY_VELOCITY = 2  # [N, 6]  linear then angular velocity
    RIGID_BODY_ACCELERATION = 6  # [N, 6]  read-only
    # -- Rigid body properties --
    RIGID_BODY_MASS = 3  # [N]
    RIGID_BODY_INERTIA = 4  # [N, 9]
    RIGID_BODY_COM_POSE = 5  # [N, 7]  center of mass pose in the body frame
    RIGID_BODY_INV_MASS = 7  # [N]     read-only
    RIGID_BODY_INV_INERTIA = 8  # [N, 9]  read-only
    RIGID_BODY_DISABLE_SIMULATION = 9  # [N]  uint8
    # -- Articulation root --
    ARTICULATION_ROOT_POSE = 10  # [N, 7]
    ARTICULATION_ROOT_VELOCITY = 11  # [N, 6]
    ARTICULATION_MASS_CENTER_WORLD = 12  # [N, 3]  read-only
    ARTICULATION_MASS_CENTER_LOCAL = 13  # [N, 3]  read-only
    ARTICULATION_CENTROIDAL_MOMENTUM = 14  # [N, 6, D+7]  read-only, floating base only
    # -- Articulation links --
    ARTICULATION_LINK_POSE = 20  # [N, L, 7]
    ARTICULATION_LINK_VELOCITY = 21  # [N, L, 6]
    ARTICULATION_LINK_ACCELERATION = 22  # [N, L, 6]  read-only
    # -- Articulation degree-of-freedom state --
    ARTICULATION_DOF_POSITION = 30  # [N, D]
    ARTICULATION_DOF_VELOCITY = 31  # [N, D]
    ARTICULATION_DOF_POSITION_TARGET = 32  # [N, D]
    ARTICULATION_DOF_VELOCITY_TARGET = 33  # [N, D]
    ARTICULATION_DOF_ACTUATION_FORCE = 34  # [N, D]
    # -- Articulation degree-of-freedom properties --
    ARTICULATION_DOF_STIFFNESS = 35  # [N, D]
    ARTICULATION_DOF_DAMPING = 36  # [N, D]
    ARTICULATION_DOF_LIMIT = 37  # [N, D, 2]  (lower, upper)
    ARTICULATION_DOF_MAX_VELOCITY = 38  # [N, D]
    ARTICULATION_DOF_MAX_FORCE = 39  # [N, D]
    ARTICULATION_DOF_ARMATURE = 40  # [N, D]
    ARTICULATION_DOF_FRICTION_PROPERTIES = 41  # [N, D, 3]  (static, dynamic, viscous)
    # [N, D, 3]  (speed-effort gradient, max actuator velocity, velocity-dependent resistance)
    ARTICULATION_DOF_DRIVE_MODEL = 42
    ARTICULATION_DOF_DRIVE_TYPE = 43  # [N, D]  read-only uint8
    # -- External wrenches (write-only) --
    RIGID_BODY_FORCE = 50  # [N, 3]
    RIGID_BODY_WRENCH = 51  # [N, 9]  (fx, fy, fz, tx, ty, tz, px, py, pz)
    ARTICULATION_LINK_WRENCH = 52  # [N, L, 9]
    # -- Articulation body properties --
    ARTICULATION_BODY_MASS = 60  # [N, L]
    ARTICULATION_BODY_COM_POSE = 61  # [N, L, 7]
    ARTICULATION_BODY_INERTIA = 62  # [N, L, 9]
    ARTICULATION_BODY_INV_MASS = 63  # [N, L]     read-only
    ARTICULATION_BODY_INV_INERTIA = 64  # [N, L, 9]  read-only
    ARTICULATION_BODY_DISABLE_GRAVITY = 65  # [N, L]  uint8
    # -- Articulation inverse dynamics (read-only) --
    ARTICULATION_JACOBIAN = 70  # [N, R, C]
    ARTICULATION_MASS_MATRIX = 71  # [N, M, M]
    ARTICULATION_CORIOLIS_AND_CENTRIFUGAL_FORCE = 72  # [N, M]
    ARTICULATION_GRAVITY_FORCE = 73  # [N, M]
    ARTICULATION_LINK_INCOMING_JOINT_FORCE = 74  # [N, L, 6]
    ARTICULATION_DOF_PROJECTED_JOINT_FORCE = 75  # [N, D]
    # -- Articulation fixed tendon properties --
    ARTICULATION_FIXED_TENDON_STIFFNESS = 80  # [N, T]
    ARTICULATION_FIXED_TENDON_DAMPING = 81  # [N, T]
    ARTICULATION_FIXED_TENDON_LIMIT_STIFFNESS = 82  # [N, T]
    ARTICULATION_FIXED_TENDON_LIMIT = 83  # [N, T, 2]
    ARTICULATION_FIXED_TENDON_REST_LENGTH = 84  # [N, T]
    ARTICULATION_FIXED_TENDON_OFFSET = 85  # [N, T]
    # -- Articulation spatial tendon properties --
    ARTICULATION_SPATIAL_TENDON_STIFFNESS = 90  # [N, T]
    ARTICULATION_SPATIAL_TENDON_DAMPING = 91  # [N, T]
    ARTICULATION_SPATIAL_TENDON_LIMIT_STIFFNESS = 92  # [N, T]
    ARTICULATION_SPATIAL_TENDON_OFFSET = 93  # [N, T]
    # -- Shape properties. S is the largest shape count of a rigid body, or of an
    #    articulation summed over its links; shorter rows are zero-padded. --
    RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION = 100  # [N, S, 3]  (static friction, dynamic friction, restitution)
    RIGID_BODY_CONTACT_OFFSET = 101  # [N, S]
    RIGID_BODY_REST_OFFSET = 102  # [N, S]
    RIGID_BODY_DISABLE_GRAVITY = 103  # [N]  uint8
    ARTICULATION_SHAPE_FRICTION_AND_RESTITUTION = 110  # [N, S, 3]
    ARTICULATION_CONTACT_OFFSET = 111  # [N, S]
    ARTICULATION_REST_OFFSET = 112  # [N, S]
    # -- Volume deformable body state --
    DEFORMABLE_SIM_NODAL_POSITION = 120  # [N, V, 3]
    DEFORMABLE_SIM_NODAL_VELOCITY = 121  # [N, V, 3]
    DEFORMABLE_SIM_KINEMATIC_TARGET = 122  # [N, V, 4]  (x, y, z, active flag)
    DEFORMABLE_REST_NODAL_POSITION = 123  # [N, R, 3]  read-only
    DEFORMABLE_SIM_ELEMENT_INDICES = 124  # [N, E, K]  int32, read-only
    DEFORMABLE_COLLISION_ELEMENT_INDICES = 125  # [N, F, K]  int32, read-only
    # -- Deformable material properties --
    DEFORMABLE_MATERIAL_DYNAMIC_FRICTION = 130  # [M]
    DEFORMABLE_MATERIAL_YOUNGS_MODULUS = 131  # [M]
    DEFORMABLE_MATERIAL_POISSONS_RATIO = 132  # [M]
    DEFORMABLE_MATERIAL_ELASTICITY_DAMPING = 133  # [M]
    DEFORMABLE_MATERIAL_BENDING_STIFFNESS = 134  # [M]  surface only
    DEFORMABLE_MATERIAL_THICKNESS = 135  # [M]  surface only
    DEFORMABLE_MATERIAL_BENDING_DAMPING = 136  # [M]  surface only
    # -- Surface deformable body state --
    SURFACE_DEFORMABLE_SIM_POSITION = 140  # [N, V, 3]
    SURFACE_DEFORMABLE_SIM_VELOCITY = 141  # [N, V, 3]
    SURFACE_DEFORMABLE_REST_POSITION = 143  # [N, R, 3]  read-only
    SURFACE_DEFORMABLE_SIM_ELEMENT_INDICES = 144  # [N, E, 3]  int32, read-only


_TT = TensorType  # shorter reference for alias block

# Short aliases -- existing code using ``TT.DOF_STIFFNESS`` etc. continues to work.
# All values are IntEnum members (== plain ints) of TensorType.

# fmt: off  -- aligned columns are intentional; do not reformat

"""
Root state (GPU)
"""

ROOT_POSE = _TT.ARTICULATION_ROOT_POSE
"""Root pose of each articulation instance.

Shape is ``[N, 7]``, dtype ``float32`` (px, py, pz, qx, qy, qz, qw).
"""

ROOT_VELOCITY = _TT.ARTICULATION_ROOT_VELOCITY
"""Root velocity of each articulation instance.

Shape is ``[N, 6]``, dtype ``float32`` (vx, vy, vz, wx, wy, wz).
"""

"""
Link (body) state (GPU)
"""

LINK_POSE = _TT.ARTICULATION_LINK_POSE
"""Pose of every link (body) in each articulation instance.

Shape is ``[N, L, 7]``, dtype ``float32``.
"""

LINK_VELOCITY = _TT.ARTICULATION_LINK_VELOCITY
"""Velocity of every link (body) in each articulation instance.

Shape is ``[N, L, 6]``, dtype ``float32``.
"""

LINK_ACCELERATION = _TT.ARTICULATION_LINK_ACCELERATION
"""Acceleration of every link (body) in each articulation instance.

Shape is ``[N, L, 6]``, dtype ``float32``.
"""

"""
DOF state (GPU)
"""

DOF_POSITION = _TT.ARTICULATION_DOF_POSITION
"""DOF (joint) positions.

Shape is ``[N, D]``, dtype ``float32`` [m or rad].
"""

DOF_VELOCITY = _TT.ARTICULATION_DOF_VELOCITY
"""DOF (joint) velocities.

Shape is ``[N, D]``, dtype ``float32`` [m/s or rad/s].
"""

"""
DOF command targets (GPU, write-only)
"""

DOF_POSITION_TARGET = _TT.ARTICULATION_DOF_POSITION_TARGET
"""DOF position targets for the PD controller.

Shape is ``[N, D]``, dtype ``float32``.
"""

DOF_VELOCITY_TARGET = _TT.ARTICULATION_DOF_VELOCITY_TARGET
"""DOF velocity targets for the PD controller.

Shape is ``[N, D]``, dtype ``float32``.
"""

DOF_ACTUATION_FORCE = _TT.ARTICULATION_DOF_ACTUATION_FORCE
"""DOF actuation (effort) forces applied directly.

Shape is ``[N, D]``, dtype ``float32`` [N or N·m].
"""

"""
DOF properties (CPU)
"""

DOF_STIFFNESS = _TT.ARTICULATION_DOF_STIFFNESS
"""DOF stiffness (spring constant for PD controller).

Shape is ``[N, D]``, dtype ``float32``.
"""

DOF_DAMPING = _TT.ARTICULATION_DOF_DAMPING
"""DOF damping (damper constant for PD controller).

Shape is ``[N, D]``, dtype ``float32``.
"""

DOF_LIMIT = _TT.ARTICULATION_DOF_LIMIT
"""DOF position limits (lower, upper).

Shape is ``[N, D, 2]``, dtype ``float32``.
"""

DOF_MAX_VELOCITY = _TT.ARTICULATION_DOF_MAX_VELOCITY
"""DOF maximum velocity.

Shape is ``[N, D]``, dtype ``float32``.
"""

DOF_MAX_FORCE = _TT.ARTICULATION_DOF_MAX_FORCE
"""DOF maximum force.

Shape is ``[N, D]``, dtype ``float32``.
"""

DOF_ARMATURE = _TT.ARTICULATION_DOF_ARMATURE
"""DOF armature (added inertia on the diagonal of the joint-space mass matrix).

Shape is ``[N, D]``, dtype ``float32``.
"""

DOF_FRICTION_PROPERTIES = _TT.ARTICULATION_DOF_FRICTION_PROPERTIES
"""DOF friction properties (static, dynamic, viscous).

Shape is ``[N, D, 3]``, dtype ``float32``.
"""

DOF_DRIVE_TYPE = _TT.ARTICULATION_DOF_DRIVE_TYPE
"""DOF drive type (0 = none, 1 = force, 2 = acceleration).

Shape is ``[N, D]``, dtype ``uint8``. Read-only.
"""

DOF_DRIVE_MODEL = _TT.ARTICULATION_DOF_DRIVE_MODEL
"""DOF performance-envelope drive model (speed-effort gradient, maximum actuator
velocity, velocity-dependent resistance).

Shape is ``[N, D, 3]``, dtype ``float32``.
"""

"""
External wrench (GPU, write-only)
"""

LINK_WRENCH = _TT.ARTICULATION_LINK_WRENCH
"""External wrench applied to each link.

Shape is ``[N, L, 9]``, dtype ``float32`` (fx, fy, fz, tx, ty, tz, px, py, pz).
"""

"""
Body properties (CPU)
"""

BODY_MASS = _TT.ARTICULATION_BODY_MASS
"""Mass of each body (link).

Shape is ``[N, L]``, dtype ``float32`` [kg].
"""

BODY_COM_POSE = _TT.ARTICULATION_BODY_COM_POSE
"""Center-of-mass pose of each body in local frame.

Shape is ``[N, L, 7]``, dtype ``float32``.
"""

BODY_INERTIA = _TT.ARTICULATION_BODY_INERTIA
"""Inertia tensor of each body about its COM, expressed in the rigid-body-prim frame.

Shape is ``[N, L, 9]``, dtype ``float32`` [kg·m^2].
"""

BODY_INV_MASS = _TT.ARTICULATION_BODY_INV_MASS
"""Inverse mass of each body.

Shape is ``[N, L]``, dtype ``float32``.
"""

BODY_INV_INERTIA = _TT.ARTICULATION_BODY_INV_INERTIA
"""Inverse inertia tensor of each body about its COM, expressed in the rigid-body-prim frame.

Shape is ``[N, L, 9]``, dtype ``float32``.
"""

BODY_DISABLE_GRAVITY = _TT.ARTICULATION_BODY_DISABLE_GRAVITY
"""Per-link gravity disable flag (nonzero disables gravity for that link).

Shape is ``[N, L]``, dtype ``uint8``.
"""

CONTACT_OFFSET = _TT.ARTICULATION_CONTACT_OFFSET
"""Contact offset of each collision shape.

Shape is ``[N, S]``, dtype ``float32`` [m].
"""

REST_OFFSET = _TT.ARTICULATION_REST_OFFSET
"""Rest offset of each collision shape.

Shape is ``[N, S]``, dtype ``float32`` [m].
"""

"""
Rigid-body TensorTypes

Shapes assume N = number of rigid actor instances matched by the binding
pattern. Components and units are stated per alias below.
"""

RIGID_BODY_POSE = _TT.RIGID_BODY_POSE
"""Rigid actor root transform — read/write, GPU. Shape ``(N, 7)``,
components ``(px, py, pz, qx, qy, qz, qw)`` [m, dimensionless]."""

RIGID_BODY_VELOCITY = _TT.RIGID_BODY_VELOCITY
"""Rigid actor root spatial velocity — read/write, GPU. Shape ``(N, 6)``,
components ``(vx, vy, vz, wx, wy, wz)`` [m/s, rad/s]."""

RIGID_BODY_WRENCH = _TT.RIGID_BODY_WRENCH
"""External wrench applied at a world-frame point — write-only, GPU.
Shape ``(N, 9)``, components ``(fx, fy, fz, tx, ty, tz, px, py, pz)``
[N, N·m, m]. Cleared after each sim step (instantaneous semantics)."""

RIGID_BODY_MASS = _TT.RIGID_BODY_MASS
"""Rigid actor mass — read/write, CPU. Shape ``(N,)`` [kg]."""

RIGID_BODY_COM_POSE = _TT.RIGID_BODY_COM_POSE
"""Center-of-mass pose in actor-link frame — read/write, CPU. Shape
``(N, 7)``, components ``(px, py, pz, qx, qy, qz, qw)`` [m, dimensionless]."""

RIGID_BODY_INERTIA = _TT.RIGID_BODY_INERTIA
"""Rigid actor inertia tensor about the COM, expressed in the rigid-body-prim frame — read/write, CPU. Shape
``(N, 9)``, row-major flatten of the 3×3 inertia matrix
``(Ixx, Ixy, Ixz, Iyx, Iyy, Iyz, Izx, Izy, Izz)`` [kg·m²]."""

RIGID_BODY_DISABLE_GRAVITY = _TT.RIGID_BODY_DISABLE_GRAVITY
"""Gravity disable flag — read/write, CPU. Shape ``(N,)``, dtype ``uint8``;
nonzero disables gravity for that actor."""

RIGID_BODY_CONTACT_OFFSET = _TT.RIGID_BODY_CONTACT_OFFSET
"""Contact offset of each collision shape — read/write, CPU. Shape ``(N, S)`` [m]."""

RIGID_BODY_REST_OFFSET = _TT.RIGID_BODY_REST_OFFSET
"""Rest offset of each collision shape — read/write, CPU. Shape ``(N, S)`` [m]."""

RIGID_BODY_ACCELERATION = _TT.RIGID_BODY_ACCELERATION
"""Rigid actor spatial acceleration — read-only, GPU. Shape ``(N, 6)``,
components ``(ax, ay, az, αx, αy, αz)`` [m/s², rad/s²]."""

RIGID_BODY_INV_MASS = _TT.RIGID_BODY_INV_MASS
"""Rigid actor inverse mass — read-only, CPU. Shape ``(N,)`` [1/kg].
Zero indicates an immovable actor."""

RIGID_BODY_INV_INERTIA = _TT.RIGID_BODY_INV_INERTIA
"""Rigid actor inverse inertia tensor about the COM, expressed in the rigid-body-prim frame — read-only, CPU.
Shape ``(N, 9)``, row-major flatten of the 3×3 matrix [1/(kg·m²)].
Zero rows indicate locked rotational DOFs."""

"""
Shape material properties (friction / restitution).
"""

SHAPE_FRICTION_AND_RESTITUTION = _TT.ARTICULATION_SHAPE_FRICTION_AND_RESTITUTION
"""Per-collision-shape material of each articulation instance — read/write, CPU.
Shape ``(N, S, 3)``: ``[0]`` static friction, ``[1]`` dynamic friction, ``[2]``
restitution (all dimensionless)."""

RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION = _TT.RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION
"""Per-collision-shape material of each rigid body — read/write, CPU. Shape
``(N, S, 3)``: ``[0]`` static friction, ``[1]`` dynamic friction, ``[2]`` restitution
(all dimensionless)."""

"""
Dynamics tensors (GPU)
"""

JACOBIAN = _TT.ARTICULATION_JACOBIAN
"""Jacobian matrix of each articulation instance.

Shape is ``[N, L, 6, D+6]``, dtype ``float32``.
"""

MASS_MATRIX = _TT.ARTICULATION_MASS_MATRIX
"""Generalized mass (inertia) matrix.

Shape is ``[N, D+6, D+6]``, dtype ``float32``.
"""

CORIOLIS = _TT.ARTICULATION_CORIOLIS_AND_CENTRIFUGAL_FORCE
"""Coriolis and centrifugal force vector.

Shape is ``[N, D]``, dtype ``float32``.
"""

GRAVITY_FORCE = _TT.ARTICULATION_GRAVITY_FORCE
"""Generalized gravity force vector.

Shape is ``[N, D]``, dtype ``float32``.
"""

"""
Joint force feedback (GPU)
"""

LINK_INCOMING_JOINT_FORCE = _TT.ARTICULATION_LINK_INCOMING_JOINT_FORCE
"""Incoming joint force (constraint force) on each link.

Shape is ``[N, L, 6]``, dtype ``float32``.
"""

DOF_PROJECTED_JOINT_FORCE = _TT.ARTICULATION_DOF_PROJECTED_JOINT_FORCE
"""DOF-projected joint force.

Shape is ``[N, D]``, dtype ``float32``.
"""

"""
Fixed tendon properties (GPU)
"""

FIXED_TENDON_STIFFNESS = _TT.ARTICULATION_FIXED_TENDON_STIFFNESS
"""Stiffness of each fixed tendon.

Shape is ``[N, T_fix]``, dtype ``float32``.
"""

FIXED_TENDON_DAMPING = _TT.ARTICULATION_FIXED_TENDON_DAMPING
"""Damping of each fixed tendon.

Shape is ``[N, T_fix]``, dtype ``float32``.
"""

FIXED_TENDON_LIMIT_STIFFNESS = _TT.ARTICULATION_FIXED_TENDON_LIMIT_STIFFNESS
"""Limit stiffness of each fixed tendon.

Shape is ``[N, T_fix]``, dtype ``float32``.
"""

FIXED_TENDON_LIMIT = _TT.ARTICULATION_FIXED_TENDON_LIMIT
"""Position limits of each fixed tendon (lower, upper).

Shape is ``[N, T_fix, 2]``, dtype ``float32``.
"""

FIXED_TENDON_REST_LENGTH = _TT.ARTICULATION_FIXED_TENDON_REST_LENGTH
"""Rest length of each fixed tendon.

Shape is ``[N, T_fix]``, dtype ``float32``.
"""

FIXED_TENDON_OFFSET = _TT.ARTICULATION_FIXED_TENDON_OFFSET
"""Offset of each fixed tendon.

Shape is ``[N, T_fix]``, dtype ``float32``.
"""

"""
Spatial tendon properties (GPU)
"""

SPATIAL_TENDON_STIFFNESS = _TT.ARTICULATION_SPATIAL_TENDON_STIFFNESS
"""Stiffness of each spatial tendon.

Shape is ``[N, T_spa]``, dtype ``float32``.
"""

SPATIAL_TENDON_DAMPING = _TT.ARTICULATION_SPATIAL_TENDON_DAMPING
"""Damping of each spatial tendon.

Shape is ``[N, T_spa]``, dtype ``float32``.
"""

SPATIAL_TENDON_LIMIT_STIFFNESS = _TT.ARTICULATION_SPATIAL_TENDON_LIMIT_STIFFNESS
"""Limit stiffness of each spatial tendon.

Shape is ``[N, T_spa]``, dtype ``float32``.
"""

SPATIAL_TENDON_OFFSET = _TT.ARTICULATION_SPATIAL_TENDON_OFFSET
"""Offset of each spatial tendon.

Shape is ``[N, T_spa]``, dtype ``float32``.
"""

"""
Deformable body state and connectivity (GPU)
"""

DEFORMABLE_SIM_NODAL_POSITION = _TT.DEFORMABLE_SIM_NODAL_POSITION
DEFORMABLE_SIM_NODAL_VELOCITY = _TT.DEFORMABLE_SIM_NODAL_VELOCITY
DEFORMABLE_SIM_KINEMATIC_TARGET = _TT.DEFORMABLE_SIM_KINEMATIC_TARGET
DEFORMABLE_REST_NODAL_POSITION = _TT.DEFORMABLE_REST_NODAL_POSITION
DEFORMABLE_SIM_ELEMENT_INDICES = _TT.DEFORMABLE_SIM_ELEMENT_INDICES
DEFORMABLE_COLLISION_ELEMENT_INDICES = _TT.DEFORMABLE_COLLISION_ELEMENT_INDICES

"""
Surface deformable state and connectivity (GPU)
"""

SURFACE_DEFORMABLE_SIM_POSITION = _TT.SURFACE_DEFORMABLE_SIM_POSITION
SURFACE_DEFORMABLE_SIM_VELOCITY = _TT.SURFACE_DEFORMABLE_SIM_VELOCITY
SURFACE_DEFORMABLE_REST_POSITION = _TT.SURFACE_DEFORMABLE_REST_POSITION
SURFACE_DEFORMABLE_SIM_ELEMENT_INDICES = _TT.SURFACE_DEFORMABLE_SIM_ELEMENT_INDICES

"""
Deformable material properties (CPU)
"""

DEFORMABLE_MATERIAL_DYNAMIC_FRICTION = _TT.DEFORMABLE_MATERIAL_DYNAMIC_FRICTION
DEFORMABLE_MATERIAL_YOUNGS_MODULUS = _TT.DEFORMABLE_MATERIAL_YOUNGS_MODULUS
DEFORMABLE_MATERIAL_POISSONS_RATIO = _TT.DEFORMABLE_MATERIAL_POISSONS_RATIO
DEFORMABLE_MATERIAL_ELASTICITY_DAMPING = _TT.DEFORMABLE_MATERIAL_ELASTICITY_DAMPING
DEFORMABLE_MATERIAL_BENDING_STIFFNESS = _TT.DEFORMABLE_MATERIAL_BENDING_STIFFNESS
DEFORMABLE_MATERIAL_THICKNESS = _TT.DEFORMABLE_MATERIAL_THICKNESS
DEFORMABLE_MATERIAL_BENDING_DAMPING = _TT.DEFORMABLE_MATERIAL_BENDING_DAMPING

# fmt: on
# DOF/body property tensor types are CPU-resident even in GPU simulations.
# Write helpers check this set to route data through CPU, not self._device.
#
# Tendon tensor types are NOT in this set: PhysX exposes tendons on the
# simulation device (its ``set_fixed_tendon_properties`` takes ``data.warp``
# without a ``device="cpu"`` clone, unlike ``set_dof_stiffnesses``), and the
# OVPhysX serves tendon attributes on the simulation device as well.
_CPU_ONLY_TYPES_CANDIDATES: tuple = (
    DOF_STIFFNESS,
    DOF_DAMPING,
    DOF_LIMIT,
    DOF_MAX_VELOCITY,
    DOF_MAX_FORCE,
    DOF_ARMATURE,
    DOF_FRICTION_PROPERTIES,
    DOF_DRIVE_TYPE,
    DOF_DRIVE_MODEL,
    BODY_MASS,
    BODY_COM_POSE,
    BODY_INERTIA,
    BODY_INV_MASS,
    BODY_INV_INERTIA,
    BODY_DISABLE_GRAVITY,
    CONTACT_OFFSET,
    REST_OFFSET,
    # Rigid-body CPU-only entries (always available)
    RIGID_BODY_MASS,
    RIGID_BODY_COM_POSE,
    RIGID_BODY_INERTIA,
    RIGID_BODY_DISABLE_GRAVITY,
    RIGID_BODY_CONTACT_OFFSET,
    RIGID_BODY_REST_OFFSET,
    DEFORMABLE_MATERIAL_DYNAMIC_FRICTION,
    DEFORMABLE_MATERIAL_YOUNGS_MODULUS,
    DEFORMABLE_MATERIAL_POISSONS_RATIO,
    DEFORMABLE_MATERIAL_ELASTICITY_DAMPING,
    DEFORMABLE_MATERIAL_BENDING_STIFFNESS,
    DEFORMABLE_MATERIAL_THICKNESS,
    DEFORMABLE_MATERIAL_BENDING_DAMPING,
)
# Further CPU-native entries, listed by name; each is included when this module defines it.
_OPTIONAL_CPU_TYPES: tuple = tuple(
    globals()[name]
    for name in (
        "RIGID_BODY_INV_MASS",
        "RIGID_BODY_INV_INERTIA",
        "SHAPE_FRICTION_AND_RESTITUTION",
        "RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION",
    )
    if name in globals()
)
_CPU_ONLY_TYPES: frozenset[TensorType] = frozenset(_CPU_ONLY_TYPES_CANDIDATES + _OPTIONAL_CPU_TYPES)
