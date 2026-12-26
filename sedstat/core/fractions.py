"""Aggregate a grain size distribution into Wentworth fractions (clay/silt/sand/gravel).

The silt/sand boundary is 63 µm for GRADISTAT/Folk & Ward/ISO 14688, and
50 µm for USDA — see ``sedstat.core.classification`` for scheme details.
"""

from __future__ import annotations

import numpy as np

from sedstat import _core
from sedstat.core.classification import ClassificationScheme
from sedstat.core.results import Fractions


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
        scheme.name,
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
