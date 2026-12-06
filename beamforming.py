"""Beamforming weights for point and multi-point focusing."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from channel import steering_vector


ComplexArray = NDArray[np.complex128]


def focus_weights(
    focus_point: ArrayLike,
    element_positions: ArrayLike,
    wavelength: float,
    include_pathloss: bool = False,
) -> ComplexArray:
    """Create unit-norm weights that focus at one point."""
    a = steering_vector(focus_point, element_positions, wavelength, include_pathloss)
    a_conj = np.conjugate(a)
    norm = np.linalg.norm(a_conj)
    if norm > 0:
        return a_conj / norm
    return a_conj


def multi_focus_weights(
    anchor_points: ArrayLike,
    coefficients: ArrayLike,
    element_positions: ArrayLike,
    wavelength: float,
) -> ComplexArray:
    """Combine several point-focusing vectors into a single normalized beam."""
    anchor_points = np.asarray(anchor_points, dtype=float)
    coefficients = np.asarray(coefficients, dtype=complex)
    if anchor_points.ndim != 2 or anchor_points.shape[1] != 3:
        raise ValueError("anchor_points must have shape (L, 3).")
    if coefficients.shape != (anchor_points.shape[0],):
        raise ValueError("coefficients must have shape (L,).")

    num_elements = len(element_positions)
    combined_weights = np.zeros(num_elements, dtype=complex)
    for anchor, coeff in zip(anchor_points, coefficients):
        sv = np.conj(steering_vector(anchor, element_positions, wavelength))
        combined_weights += sv * coeff

    norm = np.linalg.norm(combined_weights)
    if norm > 0:
        combined_weights /= norm
    return combined_weights
