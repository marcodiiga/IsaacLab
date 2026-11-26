# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for :class:`OvPhysxView` against an in-memory OVPhysX engine.

The fake engine (:mod:`isaaclab_ov.test.fixtures.views.fake_ovphysx`) serves rigid bodies and
articulations through ``PhysX.query`` / ``read`` / ``write`` the way OVPhysX lays them out: rows
in a database order unrelated to IsaacLab's, joint rows per degree of freedom in degrees, and write
staging columns that hold NaN until the caller fills them. The tests check what the view hands to
and takes from the caller: packing, ordering, unit conversion, subset writes, the device / dtype /
shape policy, and the lifetime of the engine queries.
"""

from __future__ import annotations

import gc
import math
import weakref

import numpy as np
import pytest

pytest.importorskip("ovphysx", reason="ovphysx wheel not installed")
pytest.importorskip("ovstage", reason="ovstage wheel not installed")

import warp as wp  # noqa: E402
from isaaclab_ov.sim.views.ovphysx_view import (  # noqa: E402
    OvPhysxView,
    OvPhysxViewError,
    attribute_vocabulary,
    is_cpu_only,
    is_read_only,
    resolve_tensor_type,
    tensor_type_name,
)
from isaaclab_ov.tensor_types import TensorType  # noqa: E402
from isaaclab_ov.test.fixtures.views.fake_ovphysx import (  # noqa: E402
    AXIS_X,
    FLOAT_MAX,
    PRISMATIC,
    REVOLUTE,
    SPHERICAL,
    ST,
    SWING1,
    SWING2,
    TWIST,
    FakePhysX,
)

from isaaclab.test.utils import DeviceScope, test_devices  # noqa: E402

pytestmark = pytest.mark.ov

wp.init()
wp.set_device("cpu")
_HAS_CUDA = wp.get_cuda_device_count() > 0
_BOTH = test_devices(DeviceScope.CPU_AND_DEFAULT_CUDA)
_CUDA = test_devices(DeviceScope.DEFAULT_CUDA)

_EXPECTED_READ_ONLY_NAMES = frozenset(
    {
        "rigid_body_acceleration",
        "rigid_body_inv_mass",
        "rigid_body_inv_inertia",
        "articulation_link_acceleration",
        "articulation_body_inv_mass",
        "articulation_body_inv_inertia",
        "articulation_dof_projected_joint_force",
        "articulation_dof_drive_type",
        "articulation_link_incoming_joint_force",
        "articulation_mass_center_world",
        "articulation_mass_center_local",
        "articulation_jacobian",
        "articulation_mass_matrix",
        "articulation_centroidal_momentum",
        "articulation_coriolis_and_centrifugal_force",
        "articulation_gravity_force",
        "deformable_rest_nodal_position",
        "deformable_sim_element_indices",
        "deformable_collision_element_indices",
        "surface_deformable_rest_position",
        "surface_deformable_sim_element_indices",
    }
)

# CPU-resident on a GPU sim. Each name was measured, not assumed: with DirectGPU
# (``suppressReadback=True``) the residency of every tensor type was determined by counting
# CUDA memcpys around a read into a host buffer and into a device buffer.
_EXPECTED_CPU_ONLY_NAMES = frozenset(
    {
        "articulation_body_com_pose",
        "articulation_body_disable_gravity",
        "articulation_body_inertia",
        "articulation_body_inv_inertia",
        "articulation_body_inv_mass",
        "articulation_body_mass",
        "articulation_contact_offset",
        "articulation_dof_armature",
        "articulation_dof_damping",
        "articulation_dof_drive_model",
        "articulation_dof_drive_type",
        "articulation_dof_friction_properties",
        "articulation_dof_limit",
        "articulation_dof_max_force",
        "articulation_dof_max_velocity",
        "articulation_dof_stiffness",
        "articulation_rest_offset",
        "articulation_shape_friction_and_restitution",
        "deformable_material_bending_damping",
        "deformable_material_bending_stiffness",
        "deformable_material_dynamic_friction",
        "deformable_material_elasticity_damping",
        "deformable_material_poissons_ratio",
        "deformable_material_thickness",
        "deformable_material_youngs_modulus",
        "rigid_body_com_pose",
        "rigid_body_contact_offset",
        "rigid_body_disable_gravity",
        "rigid_body_inertia",
        "rigid_body_inv_inertia",
        "rigid_body_inv_mass",
        "rigid_body_mass",
        "rigid_body_rest_offset",
        "rigid_body_shape_friction_and_restitution",
    }
)

# A small robot: link order base, arm, hand, tool; a revolute, a prismatic and a two-axis
# spherical joint, so four degrees of freedom of which three are rotational.
LINKS = ["base", "arm", "hand", "tool"]
JOINTS = [
    ("shoulder", "arm", REVOLUTE, [TWIST]),
    ("slider", "hand", PRISMATIC, [AXIS_X]),
    ("wrist", "tool", SPHERICAL, [SWING1, SWING2]),
]
CUBES = "/World/env_*/cube"
ROBOTS = "/World/env_*/Robot"


def _scene(device: str = "cpu", envs: int = 3, robots: bool = True, group_size: int | None = None) -> FakePhysX:
    """Cubes and robots in ``envs`` environments, stored in a scrambled database order."""
    physx = FakePhysX(device=device, group_size=group_size)
    for env in reversed(range(envs)):
        physx.add_rigid_body(f"/World/env_{env}/cube")
        if robots:
            physx.add_articulation(f"/World/env_{env}/Robot", LINKS, JOINTS)
    physx.shuffle(seed=1)
    return physx


def _make_view(n: int = 3, device: str = "cpu", physx: FakePhysX | None = None) -> OvPhysxView:
    return OvPhysxView(physx or _scene(envs=n, robots=False), pattern=CUBES, device=device)


def _pose(physx: FakePhysX, path: str, object_type=ST.RIGID_BODY) -> np.ndarray:
    return np.concatenate([physx.value(path, "position", object_type), physx.value(path, "orientation", object_type)])


@pytest.fixture(autouse=True)
def _close_live_views():
    existing_views = set(OvPhysxView._live_views)
    yield
    for view in tuple(OvPhysxView._live_views - existing_views):
        view.close()


# -----------------------------------------------------------------------------
# Pure helpers
# -----------------------------------------------------------------------------


def test_vocabulary_is_lowercased_enum_without_invalid():
    vocab = attribute_vocabulary()
    assert "articulation_dof_stiffness" in vocab
    assert "rigid_body_pose" in vocab
    assert "invalid" not in vocab
    assert vocab == sorted(vocab)


def test_resolve_roundtrips_name_and_enum():
    tt = resolve_tensor_type("articulation_dof_stiffness")
    assert tt is TensorType.ARTICULATION_DOF_STIFFNESS
    assert tensor_type_name(tt) == "articulation_dof_stiffness"
    assert resolve_tensor_type("RIGID_BODY_POSE") is TensorType.RIGID_BODY_POSE  # case-insensitive


@pytest.mark.parametrize(
    "key",
    ["not_a_real_attribute", "invalid", 123, TensorType.INVALID],
    ids=["unknown_name", "invalid_name", "non_str", "invalid_enum"],
)
def test_resolve_unknown_name_raises(key):
    with pytest.raises(OvPhysxView.UnknownAttribute):
        _make_view().get_attribute(key)


def test_read_only_and_cpu_only_classification_match_measured_inventory():
    # The expected inventories are measured, so both directions matter: a missing name and a
    # misclassified one both fail.
    vocabulary = attribute_vocabulary()
    assert {name for name in vocabulary if is_read_only(name)} == _EXPECTED_READ_ONLY_NAMES
    assert {name for name in vocabulary if is_cpu_only(name)} == _EXPECTED_CPU_ONLY_NAMES


# -----------------------------------------------------------------------------
# Construction and key aliases
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pattern": "/p", "prim_paths": ["/p"]}, None),
        ({}, None),
        ({"prim_paths": []}, None),
        ({"pattern": ""}, None),
        ({"pattern": "/p", "tensor_types": [TensorType.RIGID_BODY_POSE]}, "eager"),
        # LINK_POSE is GPU state; RIGID_BODY_MASS is CPU-only -> the device guard would be wrong.
        (
            {"pattern": "/p", "key_aliases": {TensorType.ARTICULATION_LINK_POSE: TensorType.RIGID_BODY_MASS}},
            "residency",
        ),
        # A writable key must not be served by a read-only tensor (the write guard keys on the request).
        (
            {"pattern": "/p", "key_aliases": {"rigid_body_velocity": "rigid_body_acceleration"}},
            "read-only",
        ),
    ],
    ids=[
        "pattern_and_prim_paths",
        "no_target",
        "empty_prim_paths",
        "empty_pattern",
        "types_without_eager",
        "alias_residency",
        "alias_read_only",
    ],
)
def test_invalid_construction_raises_value_error(kwargs, match):
    physx = _scene()
    with pytest.raises(ValueError, match=match):
        OvPhysxView(physx, device="cpu", **kwargs)
    assert physx.queries_opened == 0


def test_eager_creates_requested_and_exposes_metadata():
    view = OvPhysxView(
        _scene(envs=5, robots=False),
        pattern=CUBES,
        device="cpu",
        tensor_types=[TensorType.RIGID_BODY_POSE, TensorType.RIGID_BODY_MASS],
        eager=True,
    )
    assert view.available_attributes == ["rigid_body_mass", "rigid_body_pose"]
    assert view.count == 5  # metadata works without an explicit get_attribute call


def test_eager_default_sweep_empty_view_raises():
    # Default sweep (no tensor_types) on a pattern that matches nothing -> aggregate raise.
    physx = _scene()
    with pytest.raises(OvPhysxView.AttributeUnavailable, match="no data"):
        OvPhysxView(physx, pattern="/no/match", device="cpu", eager=True)
    assert not physx.open_queries
    # When the caller names exact types, a failing one is surfaced (not silently dropped).
    with pytest.raises(OvPhysxView.AttributeUnavailable, match="tendon"):
        OvPhysxView(
            physx,
            pattern=ROBOTS,
            device="cpu",
            tensor_types=[TensorType.ARTICULATION_ROOT_POSE, TensorType.ARTICULATION_FIXED_TENDON_STIFFNESS],
            eager=True,
        )
    assert not physx.open_queries  # the failed eager view released what it opened


@pytest.mark.parametrize("explicit", [False, True])
def test_prim_order_is_pattern_then_numeric_environment(explicit):
    """Views list prims by pattern, then numerically along the path, whatever the engine's row order."""
    physx = FakePhysX()
    for env in (0, 1, 2, 4, 3, 10, 5):
        for body in ("sphere", "cube"):
            physx.add_rigid_body(f"/World/env_{env}/{body}")
        physx.add_articulation(f"/World/env_{env}/Robot", LINKS, JOINTS)
    physx.shuffle(seed=3)
    envs = (0, 1, 2, 3, 4, 5, 10)
    if explicit:
        view = OvPhysxView(physx, prim_paths=["/World/env_*/sphere", "/World/env_*/cube", ROBOTS])
        expected = [f"/World/env_{i}/{body}" for body in ("sphere", "cube") for i in envs]
    else:
        view = OvPhysxView(physx, pattern="/World/env_*/[cs]*")
        expected = [f"/World/env_{i}/{body}" for i in envs for body in ("cube", "sphere")]
    pose = view.get_attribute("rigid_body_pose").numpy()
    assert view.prim_paths == expected
    np.testing.assert_array_equal(pose, np.stack([_pose(physx, path) for path in expected]))
    if explicit:
        # The articulation family resolves its own prims from the same patterns.
        roots = view.binding_for("articulation_root_pose")
        assert roots.prim_paths == [f"/World/env_{i}/Robot" for i in envs]


def test_prim_paths_with_key_alias_creates_remapped_type():
    physx = FakePhysX()
    for env in range(3):
        physx.add_rigid_body(f"/World/env_{env}/cube")
        physx.add_rigid_body(f"/World/env_{env}/sphere")
    physx.shuffle()
    view = OvPhysxView(
        physx,
        prim_paths=["/World/env_*/cube", "/World/env_*/sphere"],
        device="cpu",
        key_aliases={TensorType.ARTICULATION_LINK_POSE: TensorType.RIGID_BODY_POSE},
    )
    binding = view.binding_for("articulation_link_pose")
    # Created as a rigid-body pose over both bodies, cached under the requested key.
    assert binding.tensor_type is TensorType.RIGID_BODY_POSE
    assert binding.shape == (6, 7)
    assert view.binding_for(TensorType.ARTICULATION_LINK_POSE) is binding
    values = np.arange(42, dtype=np.float32).reshape(6, 7)
    view.set_attribute("articulation_link_pose", wp.array(values, device="cpu"))
    for path, row in zip(view.prim_paths, values):
        np.testing.assert_array_equal(_pose(physx, path), row)


def test_string_keyed_aliases_are_honored():
    view = OvPhysxView(
        _scene(robots=False),
        prim_paths=[CUBES],
        device="cpu",
        key_aliases={"articulation_link_pose": "rigid_body_pose"},
    )
    assert view.binding_for("articulation_link_pose").tensor_type is TensorType.RIGID_BODY_POSE


# -----------------------------------------------------------------------------
# Reads: packing, order and units
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("device", _BOTH)
def test_read_packs_position_and_orientation_in_view_order(device):
    # Groups of two rows: the three bodies come in two groups that share one prim list.
    physx = _scene(device, robots=False, group_size=2)
    view = _make_view(device=device, physx=physx)
    pose = view.get_attribute("rigid_body_pose")
    assert physx.row_paths(ST.RIGID_BODY) != view.prim_paths  # the engine order really differs
    expected = np.stack([_pose(physx, path) for path in view.prim_paths])
    assert pose.dtype == wp.transformf and str(pose.device) == device
    np.testing.assert_array_equal(pose.numpy(), expected)
    # A second, caller-owned buffer of the same kind is filled too.
    other = wp.zeros(3, dtype=wp.transformf, device=device)
    view.read_into("rigid_body_pose", other)
    np.testing.assert_array_equal(other.numpy(), expected)


@pytest.mark.parametrize("device", _BOTH)
def test_articulation_reads_follow_articulation_order_and_radians(device):
    physx = _scene(device)
    for env in range(3):
        root = f"/World/env_{env}/Robot"
        physx.set_value(f"{root}/shoulder", "jointPosition", [90.0 * (env + 1)], ST.ARTICULATION_JOINT)
        physx.set_value(f"{root}/slider", "jointPosition", [0.5 * (env + 1)], ST.ARTICULATION_JOINT)
        physx.set_value(f"{root}/wrist", "jointPosition", [30.0, -60.0], ST.ARTICULATION_JOINT)
        physx.set_value(f"{root}/shoulder", "jointStiffness", [2.0], ST.ARTICULATION_JOINT)
        physx.set_value(f"{root}/slider", "jointStiffness", [3.0], ST.ARTICULATION_JOINT)
        physx.set_value(f"{root}/wrist", "jointStiffness", [4.0, 5.0], ST.ARTICULATION_JOINT)
    view = OvPhysxView(physx, pattern=ROBOTS, device=device)

    # Joint state (on the simulation device): degrees become radians on rotational axes only.
    position = view.get_attribute("articulation_dof_position").numpy()
    expected = [[math.pi / 2 * (env + 1), 0.5 * (env + 1), math.pi / 6, -math.pi / 3] for env in range(3)]
    np.testing.assert_allclose(position, expected, rtol=1e-6)
    # Joint gains (host memory): per degree becomes per radian on rotational axes only.
    stiffness = view.get_attribute("articulation_dof_stiffness")
    assert str(stiffness.device) == "cpu"
    deg = 180.0 / math.pi
    np.testing.assert_allclose(stiffness.numpy(), [[2.0 * deg, 3.0, 4.0 * deg, 5.0 * deg]] * 3, rtol=1e-6)

    # Link poses come in the articulation's link order, not the engine's link-row order.
    links = view.get_attribute("articulation_link_pose").numpy()
    assert links.shape == (3, len(LINKS), 7)
    for env, root in enumerate(view.prim_paths):
        expected_links = [_pose(physx, f"{root}/{link}", ST.ARTICULATION_LINK) for link in LINKS]
        np.testing.assert_array_equal(links[env], expected_links)


def test_no_limit_values_pass_through_unscaled():
    physx = _scene()
    for env in range(3):
        root = f"/World/env_{env}/Robot"
        physx.set_value(f"{root}/shoulder", "jointLimit", [[-FLOAT_MAX, FLOAT_MAX]], ST.ARTICULATION_JOINT)
        physx.set_value(f"{root}/slider", "jointLimit", [[-1.0, 1.0]], ST.ARTICULATION_JOINT)
        physx.set_value(f"{root}/wrist", "jointLimit", [[-45.0, 45.0], [-90.0, 90.0]], ST.ARTICULATION_JOINT)
    view = OvPhysxView(physx, pattern=ROBOTS, device="cpu")

    limits = view.get_attribute("articulation_dof_limit").numpy()
    assert limits.shape == (3, 4, 2)
    np.testing.assert_array_equal(limits[:, 0], [[-FLOAT_MAX, FLOAT_MAX]] * 3)  # not scaled, not infinite
    np.testing.assert_allclose(
        limits[:, 1:], [[[-1.0, 1.0], [-math.pi / 4, math.pi / 4], [-math.pi / 2, math.pi / 2]]] * 3
    )

    # Writing the values back restores the engine's degrees and keeps "no limit" as the largest float.
    view.set_attribute("articulation_dof_limit", wp.array(limits, device="cpu"))
    shoulder = physx.value("/World/env_1/Robot/shoulder", "jointLimit", ST.ARTICULATION_JOINT)
    np.testing.assert_array_equal(shoulder, [-FLOAT_MAX, FLOAT_MAX])
    wrist = physx.value("/World/env_1/Robot/wrist", "jointLimit", ST.ARTICULATION_JOINT)
    np.testing.assert_allclose(wrist, [[-45.0, 45.0], [-90.0, 90.0]], rtol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "attribute"),
    [(wp.uint8, "rigid_body_disable_simulation"), (wp.float32, "rigid_body_mass")],
)
def test_get_attribute_uses_the_tensor_scalar_dtype(dtype, attribute):
    physx = _scene(envs=2, robots=False)
    values = _make_view(physx=physx).get_attribute(attribute)
    assert values.dtype == dtype and tuple(values.shape) == (2,)
    column = "disableSimulation" if dtype == wp.uint8 else "mass"
    np.testing.assert_array_equal(values.numpy(), [physx.value(f"/World/env_{i}/cube", column)[0] for i in range(2)])


def test_uint8_attribute_accepts_uint8_and_rejects_float32():
    view = _make_view(n=2)
    view.read_into("rigid_body_disable_simulation", wp.zeros(2, dtype=wp.uint8, device="cpu"))
    with pytest.raises(OvPhysxView.DtypeMismatch, match="uint8"):
        view.read_into("rigid_body_disable_simulation", wp.zeros(2, dtype=wp.float32, device="cpu"))


def test_get_attribute_types_pose_and_velocity_falls_back_to_float32():
    view = _make_view(n=3)
    assert view.get_attribute("rigid_body_pose").dtype == wp.transformf
    assert view.get_attribute("rigid_body_velocity").dtype == wp.spatial_vectorf
    # An attribute absent from the structured-dtype map stays flat float32.
    mass = view.get_attribute("rigid_body_mass")
    assert mass.dtype == wp.float32 and tuple(mass.shape) == (3,)


@pytest.mark.parametrize("device", _CUDA)
def test_get_attribute_without_out_does_not_grow_a_cache(device):
    # get_attribute without ``out`` allocates a fresh buffer per call. Caching anything keyed on
    # that buffer could never hit again and would grow by one entry per call in a step loop.
    # The results are kept alive so that a freed buffer's id is not reused for the next one.
    view = _make_view(device=device, physx=_scene(device, robots=False))
    binding = view.binding_for("rigid_body_pose")
    results = [view.get_attribute("rigid_body_pose")]
    entries = len(binding._device_views)
    for _ in range(5):
        results.append(view.get_attribute("rigid_body_pose"))
    assert len(binding._device_views) == entries


def test_get_attribute_out_param_is_filled_and_returned():
    physx = _scene(envs=2, robots=False)
    view = _make_view(physx=physx)
    out = wp.zeros((2, 7), dtype=wp.float32, device="cpu")
    ret = view.get_attribute("rigid_body_pose", out=out)
    assert ret is out
    np.testing.assert_array_equal(out.numpy(), [_pose(physx, path) for path in view.prim_paths])


def test_read_into_shape_mismatch_raises():
    view = _make_view(n=3)
    with pytest.raises(OvPhysxView.ShapeMismatch):
        view.read_into("rigid_body_pose", wp.zeros((3, 6), dtype=wp.float32, device="cpu"))


def test_read_into_revalidates_shape_when_destination_crosses_attributes():
    view = _make_view(n=3)
    dst = wp.zeros((3,), dtype=wp.transformf, device="cpu")
    view.read_into("rigid_body_pose", dst)
    before = dst.numpy().copy()
    with pytest.raises(OvPhysxView.ShapeMismatch):
        view.read_into("rigid_body_velocity", dst)
    np.testing.assert_array_equal(dst.numpy(), before)


def test_get_attribute_out_revalidates_dtype_when_destination_crosses_attributes():
    # The same [N] uint8 buffer fits the disable-simulation flags but not the float32 masses.
    view = _make_view(n=2)
    dst = wp.zeros(2, dtype=wp.uint8, device="cpu")
    view.get_attribute("rigid_body_disable_simulation", out=dst)
    with pytest.raises(OvPhysxView.DtypeMismatch, match="float32"):
        view.get_attribute("rigid_body_mass", out=dst)


# -----------------------------------------------------------------------------
# Device policy (no implicit CPU<->GPU conversion)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("operation", ["read_into", "get_attribute_out", "set_attribute"])
@pytest.mark.parametrize("device", _CUDA)
def test_cpu_array_for_device_state_on_gpu_sim_raises(device, operation):
    # GPU sim, but a CPU buffer is supplied for a device-resident state attribute. Each entry
    # point has its own device check.
    physx = _scene(device, robots=False)
    view = _make_view(device=device, physx=physx)
    view.binding_for("rigid_body_pose")
    before = [_pose(physx, path) for path in view.prim_paths]
    cpu_buf = wp.zeros((3, 7), dtype=wp.float32, device="cpu")
    with pytest.raises(OvPhysxView.DeviceMismatch, match=device):
        if operation == "read_into":
            view.read_into("rigid_body_pose", cpu_buf)
        elif operation == "get_attribute_out":
            view.get_attribute("rigid_body_pose", out=cpu_buf)
        else:
            view.set_attribute("rigid_body_pose", cpu_buf)
    np.testing.assert_array_equal([_pose(physx, path) for path in view.prim_paths], before)


def test_cpu_only_property_uses_cpu_buffers_on_gpu_sim():
    # GPU sim, CPU-only property (mass): a CPU buffer is correct, and a fresh one is allocated on the CPU.
    physx = _scene("cuda:0", robots=False)
    view = _make_view(device="cuda:0", physx=physx)
    cpu_buf = wp.zeros((3,), dtype=wp.float32, device="cpu")
    view.read_into("rigid_body_mass", cpu_buf)
    np.testing.assert_array_equal(cpu_buf.numpy(), [physx.value(path, "mass")[0] for path in view.prim_paths])
    assert str(view.get_attribute("rigid_body_mass").device) == "cpu"


@pytest.mark.parametrize("device", _CUDA)
def test_gpu_array_for_cpu_only_property_raises(device):
    view = _make_view(device=device, physx=_scene(device, robots=False))
    with pytest.raises(OvPhysxView.DeviceMismatch, match="cpu"):
        view.read_into("rigid_body_mass", wp.zeros((3,), dtype=wp.float32, device=device))


@pytest.mark.parametrize("device", _CUDA)
def test_device_cuda_alias_is_canonicalized(device):
    # A view built with the bare "cuda" alias must accept a canonical "cuda:0" buffer.
    physx = _scene(device, robots=False)
    view = _make_view(device="cuda", physx=physx)
    gpu_buf = wp.zeros((3, 7), dtype=wp.float32, device=device)
    view.read_into("rigid_body_pose", gpu_buf)
    np.testing.assert_array_equal(gpu_buf.numpy(), [_pose(physx, path) for path in view.prim_paths])


# -----------------------------------------------------------------------------
# Writes
# -----------------------------------------------------------------------------


def test_set_attribute_writes_structured_source_in_view_order():
    physx = _scene(robots=False)
    view = _make_view(physx=physx)
    values = np.arange(21, dtype=np.float32).reshape(3, 7)
    view.set_attribute("rigid_body_pose", wp.array(values.reshape(3, 7), dtype=wp.transformf, device="cpu"))
    for path, row in zip(view.prim_paths, values):
        np.testing.assert_array_equal(_pose(physx, path), row)


@pytest.mark.parametrize("selection", ["indices", "mask", "both"])
@pytest.mark.parametrize("device", _BOTH)
def test_subset_write_commits_only_selected_instances(device, selection):
    # Instances 0 and 2 are selected; with both arguments, the mask wins over indices=[1].
    physx = _scene(device)
    view = OvPhysxView(physx, pattern=ROBOTS, device=device)
    roots = view.binding_for("articulation_root_pose").prim_paths
    indices = wp.array([1] if selection == "both" else [0, 2], dtype=wp.int32, device=device)
    mask = wp.array([True, False, True], dtype=wp.bool, device=device)
    chosen = {
        "indices": {"indices": indices},
        "mask": {"mask": mask},
        "both": {"indices": indices, "mask": mask},
    }[selection]
    old_root = physx.value(roots[1], "rootPosition", ST.ARTICULATION)
    old_joints = physx.value(f"{roots[1]}/wrist", "jointPosition", ST.ARTICULATION_JOINT)

    pose = np.arange(21, dtype=np.float32).reshape(3, 7) + 0.5
    view.set_attribute("articulation_root_pose", wp.array(pose, device=device), **chosen)
    radians = np.tile(np.array([math.pi / 2, 0.25, math.pi / 6, -math.pi / 4], dtype=np.float32), (3, 1))
    physx.commits.clear()
    view.set_attribute("articulation_dof_position", wp.array(radians, device=device), **chosen)

    for env in (0, 2):
        root = roots[env]
        np.testing.assert_array_equal(physx.value(root, "rootPosition", ST.ARTICULATION), pose[env, :3])
        np.testing.assert_array_equal(physx.value(root, "rootOrientation", ST.ARTICULATION), pose[env, 3:])
        joint = lambda name: physx.value(f"{root}/{name}", "jointPosition", ST.ARTICULATION_JOINT)  # noqa: E731
        np.testing.assert_allclose(joint("shoulder"), [90.0], rtol=1e-6)
        np.testing.assert_allclose(joint("slider"), [0.25], rtol=1e-6)
        np.testing.assert_allclose(joint("wrist"), [[30.0], [-45.0]], rtol=1e-6)
    # The unselected robot keeps its values: none of its rows was committed.
    np.testing.assert_array_equal(physx.value(roots[1], "rootPosition", ST.ARTICULATION), old_root)
    np.testing.assert_array_equal(physx.value(f"{roots[1]}/wrist", "jointPosition", ST.ARTICULATION_JOINT), old_joints)
    committed = sorted(path for _, paths in physx.commits for path in paths)
    expected = sorted(f"{roots[env]}/{joint}" for env in (0, 2) for joint in ("shoulder", "slider", "wrist", "wrist"))
    assert committed == expected


def test_body_view_over_articulation_links_reads_but_refuses_pose_writes():
    physx = _scene()
    view = OvPhysxView(physx, pattern="/World/env_*/Robot/arm", device="cpu")
    pose = view.get_attribute("rigid_body_pose").numpy()
    np.testing.assert_array_equal(pose, [_pose(physx, path, ST.ARTICULATION_LINK) for path in view.prim_paths])
    with pytest.raises(OvPhysxView.ReadOnlyAttribute, match="articulation links"):
        view.set_attribute("rigid_body_pose", wp.zeros(3, dtype=wp.transformf, device="cpu"))
    # Properties the engine accepts on a link are written.
    view.set_attribute("rigid_body_mass", wp.array([1.0, 2.0, 3.0], dtype=wp.float32, device="cpu"))
    assert [physx.value(path, "mass", ST.ARTICULATION_LINK)[0] for path in view.prim_paths] == [1.0, 2.0, 3.0]


def test_set_attribute_read_only_raises_and_opens_nothing():
    # Read-only membership per name is owned by the classification test above.
    view = _make_view(n=3)
    with pytest.raises(OvPhysxView.ReadOnlyAttribute, match="read-only"):
        view.set_attribute("articulation_jacobian", wp.zeros((3, 1), dtype=wp.float32, device="cpu"))
    assert view.available_attributes == []
    assert view._physx.queries_opened == 0


def test_as_wp_accepts_numpy_float32_and_rejects_float64():
    physx = _scene(envs=2, robots=False)
    view = _make_view(physx=physx)
    # float32 host data is materialized on the native device and written.
    view.set_attribute("rigid_body_pose", np.ones((2, 7), dtype=np.float32))
    np.testing.assert_array_equal(_pose(physx, "/World/env_1/cube"), np.ones(7))
    # float64 is not float32-bit-equivalent; reject rather than silently reinterpret.
    with pytest.raises(OvPhysxView.DtypeMismatch, match="float32 scalar"):
        view.set_attribute("rigid_body_pose", np.zeros((2, 7), dtype=np.float64))


@pytest.mark.parametrize("dtype", [wp.int32, wp.float16])
def test_set_attribute_rejects_non_float32_scalar_dtype(dtype):
    # int32 has the same 4-byte width as float32: it would pass a byte-count-only guard
    # and get bit-reinterpreted into garbage. float16 is narrower. Both must be rejected.
    physx = _scene(robots=False)
    view = _make_view(physx=physx)
    with pytest.raises(OvPhysxView.DtypeMismatch, match="float32 scalar"):
        view.set_attribute("rigid_body_pose", wp.zeros((3, 7), dtype=dtype, device="cpu"))
    assert physx.commits == []


def test_set_attribute_rejects_non_contiguous_source():
    # A strided slice has the right element count but non-contiguous memory.
    view = _make_view(n=3)
    strided = wp.zeros((3, 14), dtype=wp.float32, device="cpu")[:, :7]
    assert not strided.is_contiguous
    with pytest.raises(OvPhysxView.ShapeMismatch, match="contiguous"):
        view.set_attribute("rigid_body_pose", strided)


# -----------------------------------------------------------------------------
# Errors / discoverability / metadata
# -----------------------------------------------------------------------------


def test_unavailable_family_reports_clear_error_and_releases_queries():
    physx = _scene(robots=False)
    view = _make_view(physx=physx)
    with pytest.raises(OvPhysxView.AttributeUnavailable, match="No articulation matches"):
        view.get_attribute("articulation_root_pose")
    assert not physx.open_queries


def test_try_binding_for_returns_none_for_tendons_on_a_robot_without_tendons():
    view = OvPhysxView(_scene(), pattern=ROBOTS, device="cpu")
    assert view.try_binding_for("articulation_root_pose") is view.binding_for("articulation_root_pose")
    assert view.try_binding_for("articulation_fixed_tendon_stiffness") is None
    assert view.try_binding_for("articulation_spatial_tendon_damping") is None
    # An invalid name is still a hard error, not an availability question.
    with pytest.raises(OvPhysxView.UnknownAttribute):
        view.try_binding_for("not_a_real_attribute")


def test_binding_for_is_idempotent_and_unguarded():
    view = _make_view(n=3)
    # Returns a handle even for a read-only attribute (raw access bypasses the write guard)...
    b1 = view.binding_for("rigid_body_acceleration")
    opened = view._physx.queries_opened
    assert view.binding_for("rigid_body_acceleration") is b1  # ...and creates it once
    assert view._physx.queries_opened == opened


def test_discoverability_surface():
    view = _make_view()
    assert "rigid_body_pose" in view
    assert view.has_attribute("articulation_dof_stiffness")
    assert not view.has_attribute("nope")
    assert "rigid_body_pose" in view.attribute_names
    assert view.available_attributes == []
    view.get_attribute("rigid_body_pose")
    assert view.available_attributes == ["rigid_body_pose"]


def test_body_metadata():
    view = _make_view(n=5)
    with pytest.raises(OvPhysxView.AttributeUnavailable):
        _ = view.count  # metadata before any access raises a clear error
    view.get_attribute("rigid_body_pose")
    assert view.count == 5
    assert view.prim_paths == [f"/World/env_{i}/cube" for i in range(5)]
    assert view.body_names == ["cube"]
    assert view.dof_names == [] and view.joint_count == 0 and view.fixed_tendon_count == 0


def test_articulation_metadata():
    view = OvPhysxView(_scene(), pattern=ROBOTS, device="cpu")
    position = view.binding_for("articulation_dof_position")
    assert position.shape == (3, 4)
    assert view.binding_for("articulation_link_pose").shape == (3, 4, 7)
    assert view.count == 3
    assert view.prim_paths == [f"/World/env_{i}/Robot" for i in range(3)]
    assert view.dof_names == ["shoulder", "slider", "wrist:1", "wrist:2"]
    assert view.body_names == LINKS
    assert view.joint_names == ["shoulder", "slider", "wrist"]
    assert (view.dof_count, view.body_count, view.joint_count) == (4, 4, 3)
    assert view.is_fixed_base is False
    assert (view.fixed_tendon_count, view.spatial_tendon_count) == (0, 0)


# -----------------------------------------------------------------------------
# Lifecycle
# -----------------------------------------------------------------------------


def test_close_releases_queries_and_refuses_further_access():
    physx = _scene()
    view = OvPhysxView(physx, pattern=ROBOTS, device="cpu")
    view.get_attribute("articulation_root_pose")
    view.get_attribute("articulation_dof_position")
    assert physx.open_queries

    view.close()
    view.close()

    assert not physx.open_queries
    assert view.available_attributes == []
    assert view._physx is None
    with pytest.raises(OvPhysxViewError, match="closed"):
        view.binding_for("articulation_root_pose")


def test_close_all_for_only_closes_views_from_matching_runtime():
    first_physx, second_physx = _scene(robots=False), _scene(robots=False)
    first_view = _make_view(physx=first_physx)
    second_view = _make_view(physx=second_physx)
    first_view.get_attribute("rigid_body_pose")
    second_binding = second_view.binding_for("rigid_body_pose")
    second_view.get_attribute("rigid_body_pose")

    OvPhysxView._close_all_for(first_physx)

    assert not first_physx.open_queries
    assert second_physx.open_queries
    assert second_view.binding_for("rigid_body_pose") is second_binding
    second_view.get_attribute("rigid_body_pose")  # still readable


def test_raw_binding_keeps_owning_view_registered_until_runtime_close():
    physx = _scene(robots=False)
    view = _make_view(physx=physx)
    binding = view.binding_for("rigid_body_pose")
    view_ref = weakref.ref(view)

    del view
    gc.collect()

    assert view_ref() is not None
    binding.read(wp.zeros((3, 7), dtype=wp.float32, device="cpu"))  # the handle still works
    OvPhysxView._close_all_for(physx)
    assert not physx.open_queries

    del binding
    gc.collect()
    assert view_ref() is None
