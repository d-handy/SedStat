"""Grain size statistics — all five methods from Blott & Pye (2001) Table II.

Reference: Blott, S. J. & Pye, K. (2001). GRADISTAT: a grain size
distribution and statistics package for the analysis of unconsolidated
sediments. Earth Surface Processes and Landforms, 26, 1237–1248.
DOI: 10.1002/esp.261
"""

from __future__ import annotations

import numpy as np

from sedstat import _core
from sedstat.core.classification import ClassificationScheme
from sedstat.core.conventions import ArithmeticMidpoint, PercentileInterpolation
from sedstat.core.results import (
    FolkWardStats,
    Fractions,
    GrainSizeResult,
    MomentStats,
    Percentiles,
)

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compute_percentile(
    classes_um: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    pct: float,
    *,
    finest_lower_um: float | None = None,
    percentile_interpolation: PercentileInterpolation = PercentileInterpolation.PHI,
) -> float:
    """Interpolate one arbitrary percentile grain diameter (µm), e.g. P1 or P99.

    Interpolated linearly along the cumulative curve, in phi by default as
    GRADISTAT v9.1 does. ``compute_all()``'s own ``result.percentiles`` only ever has the fixed
    GRADISTAT Table II set (P5-P95); this is the entry point for anything
    outside it. Does its own validation/normalization/anchoring — safe to
    call standalone, not just from inside ``compute_all``.

    Args:
        classes_um: Class boundaries or upper bounds in µm — same shape
            ``compute_all`` takes.
        values: Weight or volume percentage per class — same shape
            ``compute_all`` takes.
        pct: The target percentile, 0-100 (e.g. ``1.0`` for P1, ``99.0``
            for P99). Not restricted to GRADISTAT's fixed P5-P95 set.
        finest_lower_um: As for :func:`compute_all`.
        percentile_interpolation: As for :func:`compute_all`.

    Returns:
        The interpolated grain diameter in µm.

    Raises:
        ValueError: If either argument contains NaN or inf, if *values* is
            empty, has negative entries or sums to zero or outside 100 ± 10,
            or if *classes_um* has neither N nor N+1 entries or is not
            strictly increasing and positive, or if *finest_lower_um* is
            invalid as described for :func:`compute_all`.

    Example:
        >>> classes_um = [63.0, 125.0, 250.0, 500.0, 1000.0]
        >>> values = [10.0, 25.0, 35.0, 20.0, 10.0]
        >>> round(compute_percentile(classes_um, values, 99.0), 1)
        933.0
    """
    return _core.compute_percentile(
        np.asarray(classes_um, dtype=float).tolist(),
        np.asarray(values, dtype=float).tolist(),
        pct,
        finest_lower_um,
        percentile_interpolation.name,
    )


def compute_all(
    classes_um: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    scheme: ClassificationScheme = ClassificationScheme.GRADISTAT,
    *,
    finest_lower_um: float | None = None,
    percentile_interpolation: PercentileInterpolation = PercentileInterpolation.PHI,
    arithmetic_midpoint: ArithmeticMidpoint = ArithmeticMidpoint.ARITHMETIC,
) -> GrainSizeResult:
    """Compute grain size statistics using all five methods.

    Args:
        classes_um: Class boundaries or upper bounds in µm. Length N+1
            (boundaries) or N (upper bounds). Must be monotonically
            increasing.
        values: Weight or volume percentage per class. Length N. Must sum
            to ~100.
        scheme: Classification scheme used for the grain-size fraction
            boundaries and the textural descriptions (sorting, skewness,
            kurtosis, grade class).
        finest_lower_um: Lower boundary in µm of the finest class, when
            *classes_um* holds upper bounds only. Without it, the boundary is
            assumed to lie one class width below the finest upper bound, in
            phi (``upper[0]**2 / upper[1]``; half the upper bound for a
            single class). This is a SedStat convention without a literature
            source, and percentiles, Folk and Ward statistics and moments
            that fall into the finest class depend on it; GRADISTAT v9.1
            handles the pan differently (see :doc:`gradistat`). Passing N+1
            boundaries gives the real lower boundary instead.
        percentile_interpolation: Size axis along which the cumulative curve
            is interpolated within a class, for the percentiles, the Folk and
            Ward statistics and the fractions. ``PHI`` (linear in phi) follows
            GRADISTAT v9.1; ``UM`` (linear in µm) reproduces the Beckman
            Coulter LS 13 320 software (see :doc:`gradistat`).
        arithmetic_midpoint: Class midpoint of the arithmetic method of
            moments. ``ARITHMETIC``, the mean of the class boundaries, follows
            Blott & Pye (2001); ``LOGARITHMIC``, their geometric mean, is the
            channel centre the LS 13 320 software uses.

    Returns:
        GrainSizeResult: Dataclass with results for all five methods,
        percentiles, fractions, and textural descriptions.
        ``finest_lower_assumed`` is true when the statistics depend on the
        assumed lower boundary; fractions with a limit inside that class are
        then NaN.

    Raises:
        ValueError: If either argument contains NaN or inf, if *values* is
            empty, has negative entries or sums to zero or outside 100 ± 10,
            or if *classes_um* has neither N nor N+1 entries or is not
            strictly increasing and positive, or if *finest_lower_um* is not
            finite and positive, not below the finest upper bound, or given
            together with N+1 boundaries.

    Example:
        >>> classes_um = [63.0, 125.0, 250.0, 500.0, 1000.0]
        >>> values = [10.0, 25.0, 35.0, 20.0, 10.0]
        >>> result = compute_all(classes_um, values)
        >>> round(result.percentiles.p50, 1)
        168.2
    """
    classes_arr: np.ndarray = np.asarray(classes_um, dtype=float)
    normalized, methods, pct_values, frac_values, desc, finest = _core.compute_all(
        classes_arr.tolist(),
        np.asarray(values, dtype=float).tolist(),
        scheme.name,
        finest_lower_um,
        percentile_interpolation.name,
        arithmetic_midpoint.name,
    )
    arith, geo, log_ = (MomentStats(*m) for m in methods[:3])
    fw_log, fw_geo = (FolkWardStats(*m) for m in methods[3:])

    return GrainSizeResult(
        classes_um=classes_arr.tolist(),
        values=normalized,
        arithmetic=arith,
        geometric=geo,
        logarithmic=log_,
        folk_ward_log=fw_log,
        folk_ward_geo=fw_geo,
        percentiles=Percentiles(*pct_values),
        fractions=Fractions(*frac_values),
        finest_lower_um=finest[0],
        finest_lower_assumed=finest[1],
        descriptions=dict(desc),
        scheme=scheme,
        percentile_interpolation=percentile_interpolation,
        arithmetic_midpoint=arithmetic_midpoint,
    )
