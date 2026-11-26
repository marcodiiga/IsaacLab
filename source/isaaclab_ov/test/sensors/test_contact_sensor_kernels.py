# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for OvPhysx contact-sensor Warp kernels."""

import numpy as np
import pytest
import warp as wp
from isaaclab_ov.sensors.contact_sensor.kernels import average_filtered_contact_points, gather_contact_rows

from isaaclab.test.utils import DeviceScope, test_devices


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("use_mask, absent", [(False, False), (True, True)])
def test_average_filtered_contact_points_pattern_major(device: str, use_mask: bool, absent: bool):
    """Preserve body/environment order, masked values and partial or absent contact positions."""
    num_envs, num_sensors, num_filters = 2, 2, 2
    positions = np.array(
        [[1, 2, 3], [3, 4, 5], [5, 6, 7], [7, 8, 9], [9, 10, 11], [11, 12, 13], [13, 14, 15], [15, 16, 17]],
        dtype=np.float32,
    )
    # Sensor slots are pattern-major (slot = body * num_envs + env); each slot's points are one
    # run, split per filter by the counts. The counts come in the engine's row order.
    point_starts = np.array([0, 2, 4, 6], dtype=np.int32)
    counts = wp.array([[1, 1], [0, 2], [1, 1], [2, 0]], dtype=wp.int32, device=device)
    count_rows = np.array([3, 2, 1, 0], dtype=np.int32)
    absent_value = [np.nan, np.nan, np.nan]
    expected = np.array(
        [
            [[[2, 3, 4], absent_value], [absent_value, [10, 11, 12]]],
            [[[5, 6, 7], [7, 8, 9]], [[13, 14, 15], [15, 16, 17]]],
        ],
        dtype=np.float32,
    )
    if absent:
        # A slot without points (start -1) or without a count row (-1) reads NaN.
        point_starts[3] = -1
        count_rows[1] = -1
        expected[1] = np.nan
    if use_mask:
        expected[1] = -1.0
    mask = wp.array([True, False], dtype=wp.bool, device=device) if use_mask else None
    output = wp.full((num_envs, num_sensors, num_filters), value=wp.vec3f(-1.0), dtype=wp.vec3f, device=device)
    wp.launch(
        average_filtered_contact_points,
        dim=(num_envs, num_sensors, num_filters),
        inputs=[
            wp.array(positions, dtype=wp.vec3f, device=device),
            wp.array(point_starts, dtype=wp.int32, device=device),
            counts,
            wp.array(count_rows, dtype=wp.int32, device=device),
            mask,
            num_envs,
        ],
        outputs=[output],
        device=device,
    )
    np.testing.assert_allclose(output.numpy(), expected, equal_nan=True)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_gather_contact_rows_maps_slots_and_zeroes_missing(device: str):
    """Copy each slot's column row in slot order and zero the slots the column does not report."""
    src = np.arange(12, dtype=np.float32).reshape(4, 3)
    rows = np.array([2, -1, 0, 3], dtype=np.int32)
    dst = wp.full((4, 3), value=-1.0, dtype=wp.float32, device=device)
    wp.launch(
        gather_contact_rows,
        dim=dst.shape,
        inputs=[wp.array(src, device=device), wp.array(rows, dtype=wp.int32, device=device)],
        outputs=[dst],
        device=device,
    )
    expected = np.stack([src[2], np.zeros(3, dtype=np.float32), src[0], src[3]])
    np.testing.assert_array_equal(dst.numpy(), expected)
