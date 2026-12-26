"""Bimodality detection for grain size distributions: peak detection and the
Pearson/Rock bimodality coefficient.

Reference: Rock, N. M. S. (1988). Numerical geology. Springer.
"""

from __future__ import annotations

import numpy as np

from sedstat import _core


def detect_modes(
    classes_um: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    min_pct: float = 2.0,
    smooth_window: int = 3,
    min_prominence: float | None = None,
    min_separation: int | None = None,
) -> list[tuple[float, float]]:
    """Return (size_µm, volume_%) for each significant local maximum.

    Peaks are searched in the values smoothed by a centred moving average.
    A peak is a strict local maximum; on a plateau of equal values it is the
    middle class (the left one of two). The first and last class are never
    peaks. The filters apply in the order ``min_separation``,
    ``min_prominence``, ``min_pct``.

    Args:
        classes_um: Upper class boundaries in µm, length N.
        values: Volume % per class, length N.
        min_pct: Minimum volume % (of the *raw*, unsmoothed value at a
            candidate peak's own class) a peak must have to qualify as a
            mode.
        smooth_window: Moving-average window size applied before peak
            search. Set to 1 to skip smoothing. A window longer than the
            data also skips it.
        min_prominence: Minimum prominence (in the smoothed curve's own
            volume-% units) a peak must have: its height above the higher
            of the lowest points on either side before the curve rises
            above the peak. ``None`` (the default) applies no prominence
            filter.
        min_separation: Minimum index distance between two reported
            peaks. Of two peaks closer than this, the lower one is dropped,
            the higher peaks being placed first. ``None`` (the default)
            applies no separation constraint.

    Returns:
        List of (size_µm, volume_%) tuples, sorted by grain size ascending.

    Raises:
        ValueError: If the two inputs differ in length, or ``min_separation``
            is below 1.
    """
    return _core.detect_modes(
        np.asarray(classes_um, dtype=float).tolist(),
        np.asarray(values, dtype=float).tolist(),
        min_pct,
        smooth_window,
        min_prominence,
        min_separation,
    )


def bimodality_coefficient(skewness: float, kurtosis: float) -> float:
    """Pearson bimodality coefficient (BC).

    BC = (skewness² + 1) / kurtosis

    Values above 0.555 suggest bimodality (the BC of a uniform distribution).
    Pass logarithmic-moment statistics for standard sediment applications.

    Returns NaN if kurtosis is zero.
    """
    return _core.bimodality_coefficient(skewness, kurtosis)
