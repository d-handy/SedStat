"""Grain size statistics — all five methods from Blott & Pye (2001) Table II.

Reference: Blott, S. J. & Pye, K. (2001). GRADISTAT: a grain size
distribution and statistics package for the analysis of unconsolidated
sediments. Earth Surface Processes and Landforms, 26, 1237–1248.
DOI: 10.1002/esp.261
"""

from __future__ import annotations

import numpy as np

from sedstat import _core
from sedstat.core.classification import ClassificationScheme, Classifier
from sedstat.core.fractions import compute_fractions
from sedstat.core.results import (
    FolkWardStats,
    GrainSizeResult,
    MomentStats,
    Percentiles,
)

# ---------------------------------------------------------------------------
# Method (a): Arithmetic method of moments  [Table IIa]
# ---------------------------------------------------------------------------


def moments_arithmetic(midpoints_um: np.ndarray, values: np.ndarray) -> MomentStats:
    """Arithmetic method of moments (Table IIa).

    All calculations in metric (µm) units assuming a normal distribution.
    Seldom used in sedimentology but provided for completeness.

    Raises:
        ValueError: If *midpoints_um* and *values* differ in length.
    """
    mean, std, skewness, kurtosis = _core.moments_arithmetic(
        np.asarray(midpoints_um, dtype=float).tolist(), np.asarray(values, dtype=float).tolist()
    )
    return MomentStats(mean=mean, std=std, skewness=skewness, kurtosis=kurtosis)


# ---------------------------------------------------------------------------
# Method (b): Geometric method of moments  [Table IIb]
# ---------------------------------------------------------------------------


def moments_geometric(midpoints_um: np.ndarray, values: np.ndarray) -> MomentStats:
    """Geometric method of moments (Table IIb).

    Based on a log-normal distribution with metric (µm) size values.

    Raises:
        ValueError: If *midpoints_um* and *values* differ in length.
    """
    mean, std, skewness, kurtosis = _core.moments_geometric(
        np.asarray(midpoints_um, dtype=float).tolist(), np.asarray(values, dtype=float).tolist()
    )
    return MomentStats(mean=mean, std=std, skewness=skewness, kurtosis=kurtosis)


# ---------------------------------------------------------------------------
# Method (c): Logarithmic method of moments  [Table IIc]
# ---------------------------------------------------------------------------


def moments_logarithmic(midpoints_phi: np.ndarray, values: np.ndarray) -> MomentStats:
    """Logarithmic method of moments (Table IIc).

    Based on a log-normal distribution with phi size values.

    Raises:
        ValueError: If *midpoints_phi* and *values* differ in length.
    """
    mean, std, skewness, kurtosis = _core.moments_logarithmic(
        np.asarray(midpoints_phi, dtype=float).tolist(), np.asarray(values, dtype=float).tolist()
    )
    return MomentStats(mean=mean, std=std, skewness=skewness, kurtosis=kurtosis)


# ---------------------------------------------------------------------------
# Method (d): Folk & Ward logarithmic (phi)  [Table IId]
# ---------------------------------------------------------------------------


def folk_ward_logarithmic(cumul: np.ndarray, phi: np.ndarray) -> FolkWardStats:
    """Folk & Ward (1957) graphical measures, logarithmic/phi (Table IId).

    phi must be the upper-class-boundary phi values sorted fine-to-coarse
    (i.e. phi decreasing as index increases).  cumul is % finer from the
    fine end, so phi5 > phi95 numerically.

    Raises:
        ValueError: If *cumul* is empty or its length differs from *phi*.
    """
    mean, std, skewness, kurtosis = _core.folk_ward_logarithmic(
        np.asarray(cumul, dtype=float).tolist(), np.asarray(phi, dtype=float).tolist()
    )
    return FolkWardStats(mean=mean, std=std, skewness=skewness, kurtosis=kurtosis)


# ---------------------------------------------------------------------------
# Method (e): Folk & Ward geometric (metric)  [Table IIe]
# ---------------------------------------------------------------------------


def folk_ward_geometric(cumul: np.ndarray, um: np.ndarray) -> FolkWardStats:
    """Folk & Ward graphical measures, geometric/metric (Table IIe).

    Modified formulation using natural logarithms of metric (µm) percentiles.
    Note: skewness sign convention is reversed relative to the phi method —
    positive skewness in µm corresponds to a coarse tail (Folk & Ward Table IIe).

    Percentiles are obtained via phi-space interpolation (matching
    folk_ward_logarithmic and the standard convention of reading a
    percentile off a cumulative curve plotted on a log size axis), then
    converted back to µm before taking natural logs — not interpolated
    directly in µm space, which gives a measurably different and internally
    inconsistent result (would disagree with folk_ward_logarithmic's own
    phi-derived percentiles for the same sample). Confirmed both
    analytically and against a live GRADISTAT v9.1 run, which also
    interpolates in phi/log space throughout and converts to a linear size
    unit only at the very end.

    Raises:
        ValueError: If *cumul* is empty or its length differs from *um*.
    """
    mean, std, skewness, kurtosis = _core.folk_ward_geometric(
        np.asarray(cumul, dtype=float).tolist(), np.asarray(um, dtype=float).tolist()
    )
    return FolkWardStats(mean=mean, std=std, skewness=skewness, kurtosis=kurtosis)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compute_percentile(
    classes_um: list[float] | np.ndarray, values: list[float] | np.ndarray, pct: float
) -> float:
    """Interpolate one arbitrary percentile grain diameter (µm), e.g. P1 or P99.

    ``compute_all()``'s own ``result.percentiles`` only ever has the fixed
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

    Returns:
        The interpolated grain diameter in µm.

    Raises:
        ValueError: If either argument contains NaN or inf, if *values* is
            empty, has negative entries or sums to zero or outside 100 ± 10,
            or if *classes_um* has neither N nor N+1 entries or is not
            strictly increasing and positive.

    Example:
        >>> classes_um = [63.0, 125.0, 250.0, 500.0, 1000.0]
        >>> values = [10.0, 25.0, 35.0, 20.0, 10.0]
        >>> round(compute_percentile(classes_um, values, 99.0), 1)
        933.0
    """
    return _core.compute_percentile_from_distribution(
        np.asarray(classes_um, dtype=float).tolist(),
        np.asarray(values, dtype=float).tolist(),
        pct,
    )


def compute_all(
    classes_um: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    scheme: ClassificationScheme = ClassificationScheme.GRADISTAT,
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

    Returns:
        GrainSizeResult: Dataclass with results for all five methods,
        percentiles, fractions, and textural descriptions.

    Raises:
        ValueError: If either argument contains NaN or inf, if *values* is
            empty, has negative entries or sums to zero or outside 100 ± 10,
            or if *classes_um* has neither N nor N+1 entries or is not
            strictly increasing and positive.

    Example:
        >>> classes_um = [63.0, 125.0, 250.0, 500.0, 1000.0]
        >>> values = [10.0, 25.0, 35.0, 20.0, 10.0]
        >>> result = compute_all(classes_um, values)
        >>> round(result.percentiles.d50, 1)
        168.2
    """
    classes_arr: np.ndarray = np.asarray(classes_um, dtype=float)
    normalized, methods, pct_values = _core.compute_all(
        classes_arr.tolist(), np.asarray(values, dtype=float).tolist()
    )
    values_arr: np.ndarray = np.asarray(normalized)
    arith, geo, log_ = (MomentStats(*m) for m in methods[:3])
    fw_log, fw_geo = (FolkWardStats(*m) for m in methods[3:])
    pct = Percentiles(*pct_values)

    # --- Fractions ---
    # Use class upper bounds for fraction assignment (matches GRADISTAT)
    upper_bounds = classes_arr if len(classes_arr) == len(values_arr) else classes_arr[1:]
    frac = compute_fractions(upper_bounds, values_arr, scheme)

    # --- Textural descriptions ---
    clf = Classifier(scheme)
    desc = {
        "mean_wentworth": clf.mean_wentworth_phi(fw_log.mean),
        "fw_log_sorting": clf.sorting_fw_log(fw_log.std),
        "fw_log_skewness": clf.skewness_fw_log(fw_log.skewness),
        "fw_log_kurtosis": clf.kurtosis_fw_log(fw_log.kurtosis),
        "fw_geo_mean_wentworth": clf.mean_wentworth_um(fw_geo.mean),
        "fw_geo_sorting": clf.sorting_fw_geo(fw_geo.std),
        "fw_geo_skewness": clf.skewness_fw_geo(fw_geo.skewness),
        "fw_geo_kurtosis": clf.kurtosis_fw_geo(fw_geo.kurtosis),
        "geo_sorting": clf.sorting_moments_geo(geo.std),
        "geo_skewness": clf.skewness_moments_geo(geo.skewness),
        "geo_kurtosis": clf.kurtosis_moments_geo(geo.kurtosis),
        "log_sorting": clf.sorting_moments_log(log_.std),
        "log_skewness": clf.skewness_moments_log(log_.skewness),
        "log_kurtosis": clf.kurtosis_moments_log(log_.kurtosis),
    }

    return GrainSizeResult(
        classes_um=classes_arr.tolist(),
        values=values_arr.tolist(),
        arithmetic=arith,
        geometric=geo,
        logarithmic=log_,
        folk_ward_log=fw_log,
        folk_ward_geo=fw_geo,
        percentiles=pct,
        fractions=frac,
        descriptions=desc,
        scheme=scheme,
    )
