"""Numerical measurements for focal regions and unwanted lobes."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def power_to_db(power: ArrayLike, reference_power: float | None = None) -> np.ndarray:
    """Convert non-negative power values to dB relative to reference_power (or peak)."""
    power_arr = np.asarray(power, dtype=float)
    if reference_power is None:
        reference_power = float(np.max(power_arr))
    safe_power = np.clip(power_arr, a_min=1e-12, a_max=None)
    safe_ref = max(float(reference_power), 1e-12)
    return 10.0 * np.log10(safe_power / safe_ref)


def focal_width_1d(
    coordinate: ArrayLike,
    power: ArrayLike,
    threshold_db: float = -3.0,
) -> float:
    """Width of the connected above-threshold interval containing the peak."""
    coord_arr = np.asarray(coordinate, dtype=float)
    power_db = power_to_db(np.asarray(power, dtype=float))
    peak = int(np.argmax(power_db))

    left = peak
    while left > 0 and power_db[left - 1] >= threshold_db:
        left -= 1

    right = peak
    while right < len(power_db) - 1 and power_db[right + 1] >= threshold_db:
        right += 1

    return float(abs(coord_arr[right] - coord_arr[left]))


def strongest_outside_lobe_db(
    power: ArrayLike,
    points: ArrayLike,
    focus_point: ArrayLike,
    guard_radius: float,
) -> float:
    """Strongest normalized power (in dB) outside a spherical guard region around the focus."""
    power_arr = np.asarray(power, dtype=float)
    points_arr = np.asarray(points, dtype=float)
    focus_arr = np.asarray(focus_point, dtype=float)

    distance = np.linalg.norm(points_arr - focus_arr, axis=-1)
    outside_mask = distance > guard_radius
    max_outside = float(np.max(power_arr[outside_mask]))
    max_all = max(float(np.max(power_arr)), 1e-12)
    return float(10.0 * np.log10(max(max_outside, 1e-12) / max_all))


def volume_margin_db(
    power: ArrayLike,
    inside_mask: ArrayLike,
    outside_mask: ArrayLike,
) -> float:
    """Minimum-inside to maximum-outside power margin in dB."""
    power_arr = np.asarray(power, dtype=float)
    min_inside = max(float(np.min(power_arr[inside_mask])), 1e-12)
    max_outside = max(float(np.max(power_arr[outside_mask])), 1e-12)
    return float(10.0 * np.log10(min_inside / max_outside))
