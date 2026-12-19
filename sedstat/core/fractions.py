"""Aggregate a grain size distribution into Wentworth fractions (clay/silt/sand/gravel).

The silt/sand boundary is 63 µm for GRADISTAT/Folk & Ward/ISO 14688, and
50 µm for USDA — see ``sedstat.core.classification`` for scheme details.
"""

from __future__ import annotations

import numpy as np

from sedstat import _core
from sedstat.core.classification import ClassificationScheme
from sedstat.core.results import Fractions

_SILT_SAND_BOUNDARY_UM: dict[ClassificationScheme, float] = {
    ClassificationScheme.GRADISTAT: 63.0,
    ClassificationScheme.FOLK_WARD_1957: 63.0,
    ClassificationScheme.USDA: 50.0,
    ClassificationScheme.ISO14688: 63.0,
}


def compute_fractions(
    upper_bounds_um: np.ndarray,
    values: np.ndarray,
    scheme: ClassificationScheme = ClassificationScheme.GRADISTAT,
) -> Fractions:
    """Aggregate values into Wentworth fractions.

    Args:
        upper_bounds_um: Upper class boundary in µm for each class, length N.
        values: Weight / volume percentage per class, length N.
        scheme: Controls the silt/sand boundary (63 µm for
            GRADISTAT/Wentworth, 50 µm for USDA).

    Returns:
        Fractions: Percentages summing to 100 %.

    Raises:
        ValueError: If the two inputs differ in length, or the values sum to
            zero over the classes that fall into a fraction.
    """
    (
        clay,
        fine_silt,
        medium_silt,
        coarse_silt,
        fine_sand,
        medium_sand,
        coarse_sand,
        gravel,
    ) = _core.compute_fractions(
        np.asarray(upper_bounds_um, dtype=float).tolist(),
        np.asarray(values, dtype=float).tolist(),
        _SILT_SAND_BOUNDARY_UM[scheme],
    )
    return Fractions(
        clay=clay,
        fine_silt=fine_silt,
        medium_silt=medium_silt,
        coarse_silt=coarse_silt,
        fine_sand=fine_sand,
        medium_sand=medium_sand,
        coarse_sand=coarse_sand,
        gravel=gravel,
    )
