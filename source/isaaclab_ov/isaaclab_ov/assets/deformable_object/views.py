# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVPhysX views over deformable bodies and deformable materials."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ovphysx.types import SimObjectType

from pxr import Sdf, Usd, UsdGeom

import isaaclab.sim as sim_utils

from isaaclab_ov.sim.views.ovphysx_attribute_map import Layout, Spec
from isaaclab_ov.sim.views.ovphysx_view import OvPhysxView
from isaaclab_ov.tensor_types import TensorType

from .attributes import (
    DeformableBodyAttribute,
    DeformableBodyFamily,
    DeformableMaterialAttribute,
    DeformableMaterialFamily,
)

_BODY_TYPES: dict[Layout, SimObjectType] = {
    Layout.DEFORMABLE_VOLUME: SimObjectType.DEFORMABLE_VOLUME,
    Layout.DEFORMABLE_SURFACE: SimObjectType.DEFORMABLE_SURFACE,
}


def usd_world_transforms(stage: Any, prim_paths: list[str]) -> np.ndarray:
    """Return each prim's local-to-world transform on ``stage`` as ``[N, 4, 4]`` USD row-vector matrices.

    Raises:
        RuntimeError: If a prim does not exist on ``stage``.
    """
    cache = UsdGeom.XformCache()
    matrices = np.empty((len(prim_paths), 4, 4), dtype=np.float64)
    for index, path in enumerate(prim_paths):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError(f"Deformable simulation mesh {path!r} is not on the stage that places it.")
        matrices[index] = np.asarray(cache.GetLocalToWorldTransform(prim))
    return matrices


def exported_stage_world_transforms(stage_usda: str, prim_paths: list[str]) -> np.ndarray:
    """Return each prim's local-to-world transform on a stage exported as USDA text.

    Only ``prim_paths`` and their ancestors are composed.

    Args:
        stage_usda: The stage the simulation was created from, as USDA text.
        prim_paths: Prims to resolve.

    Returns:
        ``[N, 4, 4]`` USD row-vector matrices.
    """
    layer = Sdf.Layer.CreateAnonymous("deformable_frames.usda")
    layer.ImportFromString(stage_usda)
    mask = Usd.StagePopulationMask()
    for path in prim_paths:
        mask.Add(Sdf.Path(path))
    return usd_world_transforms(Usd.Stage.OpenMasked(layer, mask), prim_paths)


class OvPhysxDeformableBodyView(OvPhysxView):
    """OVPhysX view over volume or surface deformable bodies.

    Deformable tensors are packed ``[N, count, lanes]`` in the view's body order. Positions,
    rest positions and kinematic targets are world-frame: OVPhysX reports them in each
    body's simulation-mesh frame, and the view maps them through the mesh's world
    transform, which the runtime fixes when it creates the body. Velocities are world-frame
    in OVPhysX already. Every body of the view must have the same number of simulation
    nodes. A body is selected when its simulation-mesh prim, or an ancestor of it, matches.

    Args:
        physx: OVPhysX instance exposing ``query``, ``read`` and ``write``.
        simulation_nodal_position_type: Tensor type used for simulation-node positions.
        simulation_element_indices_type: Tensor type used for simulation-element connectivity.
        collision_element_indices_type: Optional tensor type used for collision-element connectivity.
        world_transforms: Returns the mesh-to-world transform of each listed simulation-mesh
            prim as ``[N, 4, 4]`` USD row-vector matrices, taken from the stage the simulation
            was created from. Defaults to the current USD stage.
        **kwargs: Additional arguments forwarded to the generic OVPhysX view.

    Raises:
        ValueError: If the matched deformable bodies have different simulation-node counts.
    """

    def __init__(
        self,
        physx: Any,
        *,
        simulation_nodal_position_type: TensorType,
        simulation_element_indices_type: TensorType | None = None,
        collision_element_indices_type: TensorType | None = None,
        world_transforms: Callable[[list[str]], np.ndarray] | None = None,
        **kwargs: Any,
    ) -> None:
        self._simulation_nodal_position_type = simulation_nodal_position_type
        self._simulation_element_indices_type = simulation_element_indices_type
        self._collision_element_indices_type = collision_element_indices_type
        self._world_transforms = world_transforms or (
            lambda paths: usd_world_transforms(sim_utils.get_current_stage(), paths)
        )
        self._max_collision_nodes_per_body: int | None = None
        super().__init__(physx, **kwargs)
        # Resolve the bodies, and with them the node-count check, before the view is used.
        self.binding_for(simulation_nodal_position_type)

    def _create_binding(self, tensor_type: Any, spec: Spec) -> Any:
        object_type = _BODY_TYPES.get(spec.layout)
        if object_type is None:
            raise OvPhysxView.AttributeUnavailable(
                f"OvPhysxDeformableBodyView does not serve {spec.layout.value} tensors."
            )
        family = self._families.get(spec.layout.value)
        if family is None:
            family = self._families[spec.layout.value] = DeformableBodyFamily(
                self._context, object_type, self._patterns(), self._target_repr(), self._world_transforms
            )
        return DeformableBodyAttribute(self, tensor_type, spec, family)

    @property
    def simulation_node_counts_per_body(self) -> tuple[int, ...]:
        """Simulation-node counts for each deformable body."""
        return tuple(self.binding_for(self._simulation_nodal_position_type)._family.node_counts)

    @property
    def max_simulation_nodes_per_body(self) -> int:
        """Maximum number of simulation nodes per deformable body."""
        return int(self.binding_for(self._simulation_nodal_position_type).shape[1])

    @property
    def max_simulation_elements_per_body(self) -> int:
        """Maximum number of simulation elements per deformable body."""
        if self._simulation_element_indices_type is None:
            return 0
        return int(self.binding_for(self._simulation_element_indices_type).shape[1])

    @property
    def max_collision_elements_per_body(self) -> int:
        """Maximum number of collision elements per deformable body."""
        if self._collision_element_indices_type is None:
            return 0
        return int(self.binding_for(self._collision_element_indices_type).shape[1])

    @property
    def max_collision_nodes_per_body(self) -> int:
        """Maximum number of collision nodes per deformable body."""
        if self._collision_element_indices_type is None:
            return 0
        if self._max_collision_nodes_per_body is None:
            element_indices = self.get_attribute(self._collision_element_indices_type).numpy()
            self._max_collision_nodes_per_body = int(element_indices.max()) + 1 if element_indices.size else 0
        return self._max_collision_nodes_per_body


class OvPhysxDeformableMaterialView(OvPhysxView):
    """OVPhysX view over deformable materials, one row per material prim, in CPU memory.

    Surface-only properties (bending stiffness, thickness, bending damping) read zero for a
    volume material, and a write leaves a volume material unchanged.
    """

    def _create_binding(self, tensor_type: Any, spec: Spec) -> Any:
        if spec.layout is not Layout.DEFORMABLE_MATERIAL:
            raise OvPhysxView.AttributeUnavailable(
                f"OvPhysxDeformableMaterialView does not serve {spec.layout.value} tensors."
            )
        family = self._families.get("deformable_material")
        if family is None:
            family = self._families["deformable_material"] = DeformableMaterialFamily(
                self._context, self._patterns(), self._target_repr()
            )
        return DeformableMaterialAttribute(self, tensor_type, spec, family)
