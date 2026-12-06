"""Functions for creating antenna array coordinates.

Coordinate convention:
- x: range direction for the single-panel baseline;
- y: horizontal/lateral direction;
- z: vertical direction.

Every returned element-position array has shape (M, 3).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def _unit(vector: ArrayLike) -> FloatArray:
    """Return a unit-length copy of a three-dimensional vector."""
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,):
        raise ValueError("A direction vector must have shape (3,).")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("A direction vector cannot be zero.")
    return vector / norm


def make_panel(
    center: ArrayLike,
    horizontal_axis: ArrayLike,
    vertical_axis: ArrayLike,
    num_horizontal: int,
    num_vertical: int,
    spacing: float,
) -> FloatArray:
    """Create element positions for a single planar panel."""
    norm_horizontal_axis = _unit(horizontal_axis)
    norm_vertical_axis = _unit(vertical_axis)
    if abs(np.dot(norm_horizontal_axis, norm_vertical_axis)) > 1.0e-10:
        raise ValueError("The horizontal and vertical axis must be perpendicular.")
    h_offsets = (np.arange(num_horizontal) - (num_horizontal - 1) / 2) * spacing
    v_offsets = (np.arange(num_vertical) - (num_vertical - 1) / 2) * spacing
    H, V = np.meshgrid(h_offsets, v_offsets)
    center_arr = np.asarray(center, dtype=float)
    positions = (
        center_arr
        + (H[..., np.newaxis] * norm_horizontal_axis)
        + (V[..., np.newaxis] * norm_vertical_axis)
    )
    return positions.reshape(-1, 3)


def triangle_vertices(side_length: float, height: float) -> FloatArray:
    """Return the three vertices of an equilateral triangle centered around the z-axis."""
    radius = side_length / np.sqrt(3)
    angles = np.array([np.pi / 2, 7 * np.pi / 6, 11 * np.pi / 6])
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    z = np.full(3, height)
    return np.column_stack((x, y, z))


def panel_axes_from_boresight(boresight: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Return horizontal and vertical axes for a vertical panel given a horizontal boresight."""
    normal = _unit(boresight)
    vertical = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(normal, vertical)) > 1.0e-10:
        raise ValueError("Expected a horizontal boresight vector.")
    horizontal = _unit(np.cross(vertical, normal))
    return horizontal, vertical


def make_triangular_tower(
    side_length: float,
    height: float,
    side_fractions: ArrayLike,
    num_horizontal: int,
    num_vertical: int,
    spacing: float,
) -> tuple[FloatArray, NDArray[np.int64], FloatArray, FloatArray]:
    """Create three vertex panels and two panels along each side of a triangular tower."""
    fractions = np.asarray(side_fractions, dtype=float)
    if fractions.shape != (3, 2):
        raise ValueError("side_fractions must have shape (3, 2).")
    if np.any(fractions <= 0.0) or np.any(fractions >= 1.0):
        raise ValueError("Every side fraction must lie strictly between 0 and 1.")
    if np.any(fractions[:, 0] >= fractions[:, 1]):
        raise ValueError("On each side, the first panel must precede the second.")

    vertices = triangle_vertices(side_length, height)
    vertex_xy = vertices - np.array([0.0, 0.0, height])

    vertex_panel_list = []
    vertex_boresight_list = []
    for i in range(len(vertices)):
        vertex_boresight = _unit(vertex_xy[i])
        vertex_boresight_list.append(vertex_boresight)
        vertex_horizontal, vertex_vertical = panel_axes_from_boresight(vertex_boresight)
        vertex_panel_list.append(
            make_panel(
                vertices[i],
                vertex_horizontal,
                vertex_vertical,
                num_horizontal,
                num_vertical,
                spacing,
            )
        )

    vertex_panels = np.vstack(vertex_panel_list)
    vertex_boresights = np.vstack(vertex_boresight_list)

    side_boresight_list = []
    side_panel_list = []
    side_center_list = []

    for v in range(len(vertices)):
        v_start = vertices[v]
        v_end = vertices[(v + 1) % 3]
        side_boresight = _unit((v_start + v_end) / 2 - np.array([0.0, 0.0, height]))
        side_horizontal, side_vertical = panel_axes_from_boresight(side_boresight)

        for frac in side_fractions[v]:
            side_boresight_list.append(side_boresight)
            side_center = v_start + frac * (v_end - v_start)
            side_center_list.append(side_center)
            side_panel_list.append(
                make_panel(
                    side_center,
                    side_horizontal,
                    side_vertical,
                    num_horizontal,
                    num_vertical,
                    spacing,
                )
            )

    side_boresights = np.vstack(side_boresight_list)
    side_panels = np.vstack(side_panel_list)
    side_centers = np.vstack(side_center_list)

    element_positions = np.vstack((vertex_panels, side_panels))
    panel_centers = np.vstack((vertices, side_centers))
    panel_boresights = np.vstack((vertex_boresights, side_boresights))

    elements_per_panel = num_horizontal * num_vertical
    panel_ids = np.repeat(np.arange(9, dtype=np.int64), elements_per_panel)

    return element_positions, panel_ids, panel_centers, panel_boresights


def make_uniform_triangular_tower(
    side_length: float,
    height: float,
    num_horizontal: int,
    num_vertical: int,
    spacing: float,
) -> tuple[FloatArray, NDArray[np.int64], FloatArray, FloatArray]:
    """Convenience wrapper for uniform placement fractions (1/3 and 2/3)."""
    fractions = np.tile(np.array([1.0 / 3.0, 2.0 / 3.0]), (3, 1))
    return make_triangular_tower(
        side_length,
        height,
        fractions,
        num_horizontal,
        num_vertical,
        spacing,
    )
