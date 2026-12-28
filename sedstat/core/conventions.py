"""Conventions on which grain-size software differs, selectable in ``compute_all``.

The defaults follow GRADISTAT v9.1 and Blott & Pye (2001). The alternatives
reproduce the statistics of the Beckman Coulter LS 13 320 software (see
:doc:`gradistat`).
"""

from __future__ import annotations

from enum import Enum


class PercentileInterpolation(Enum):
    """Size axis along which the cumulative curve is interpolated within a class.

    Sets the percentiles, the Folk & Ward statistics, which are built from
    them, and the fractions where a fraction limit falls inside a class.
    """

    PHI = "phi"  # linear in phi, as GRADISTAT v9.1
    UM = "µm"  # linear in µm, as the LS 13 320 software


class ArithmeticMidpoint(Enum):
    """Class midpoint used by the arithmetic method of moments."""

    ARITHMETIC = "arithmetic"  # (lower + upper) / 2, Blott & Pye (2001)
    LOGARITHMIC = "logarithmic"  # sqrt(lower * upper), as the LS 13 320 software
