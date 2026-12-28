"""Core grain-size computations.

The numerics run in the Rust extension ``sedstat._core``; this package wraps
them and holds the result dataclasses. Works with a bare
``pip install sedstat`` (no extras).
"""

from __future__ import annotations

from sedstat.core.bimodality import bimodality_coefficient, detect_modes
from sedstat.core.classification import ClassificationScheme, Classifier
from sedstat.core.conventions import ArithmeticMidpoint, PercentileInterpolation
from sedstat.core.fractions import compute_fractions
from sedstat.core.results import (
    FolkWardStats,
    Fractions,
    GrainSizeResult,
    MomentStats,
    Percentiles,
)
from sedstat.core.statistics import compute_all, compute_percentile
from sedstat.core.stokes import stokes_settling_diameter_um

__all__ = [
    "ArithmeticMidpoint",
    "ClassificationScheme",
    "Classifier",
    "FolkWardStats",
    "Fractions",
    "GrainSizeResult",
    "MomentStats",
    "PercentileInterpolation",
    "Percentiles",
    "bimodality_coefficient",
    "compute_all",
    "compute_fractions",
    "compute_percentile",
    "detect_modes",
    "stokes_settling_diameter_um",
]
