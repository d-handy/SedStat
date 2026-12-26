"""Textural classification of grain size statistics: sorting, skewness,
kurtosis, and Wentworth grade names.

Four classification schemes are provided — see ``ClassificationScheme`` for
what each one controls. Use ``Classifier(scheme)`` for a single object with
all classification methods for that scheme; the standalone ``classify_*``
functions below remain for backward compatibility. Every function returns
``None`` for a NaN statistic, which has no class.
"""

from __future__ import annotations

from enum import Enum

from sedstat import _core

# ---------------------------------------------------------------------------
# Classification scheme
# ---------------------------------------------------------------------------


class ClassificationScheme(Enum):
    """Grain-size classification scheme: controls fraction boundaries and sorting-class labels.

    GRADISTAT, FOLK_WARD_1957, and ISO14688 share the Wentworth/EU 63 µm
    silt/sand boundary and GRADISTAT sorting labels; USDA uses the 50 µm
    US soil-science boundary.
    """

    GRADISTAT = "GRADISTAT"  # Blott & Pye (2001): silt < 63 µm
    FOLK_WARD_1957 = "Folk & Ward (1957)"  # FW 1957: silt < 63 µm, 6-class sort
    USDA = "USDA"  # US soil science: silt < 50 µm
    ISO14688 = "ISO 14688-1:2017"  # ISO 14688-1:2017 Table 1: silt < 63 µm


class Classifier:
    """Applies all textural classification thresholds for one scheme.

    Args:
        scheme: Which classification scheme to use. Defaults to GRADISTAT.
    """

    def __init__(self, scheme: ClassificationScheme = ClassificationScheme.GRADISTAT) -> None:
        self.scheme = scheme

    # ── Wentworth mean class ───────────────────────────────────────────

    def mean_wentworth_phi(self, mean_phi: float) -> str | None:
        """Wentworth (or ISO 14688) grade name for a mean grain size in phi units."""
        return _core.classify("mean_wentworth_phi", mean_phi, self.scheme.name)

    def mean_wentworth_um(self, mean_um: float) -> str | None:
        """Wentworth (or ISO 14688) grade name for a mean grain size in µm."""
        return _core.classify("mean_wentworth_um", mean_um, self.scheme.name)

    # ── Sorting ───────────────────────────────────────────────────────

    def sorting_fw_log(self, std: float) -> str | None:
        """Sorting class name for a Folk & Ward logarithmic (phi) standard deviation."""
        return _core.classify("sorting_fw_log", std, self.scheme.name)

    def sorting_fw_geo(self, std: float) -> str | None:
        """Sorting class name for a Folk & Ward geometric standard deviation."""
        return _core.classify("sorting_fw_geo", std, self.scheme.name)

    def sorting_moments_log(self, std: float) -> str | None:
        """Sorting class name for a logarithmic-moments standard deviation."""
        return _core.classify("sorting_moments_log", std, self.scheme.name)

    def sorting_moments_geo(self, std: float) -> str | None:
        """Sorting class name for a geometric-moments standard deviation."""
        return _core.classify("sorting_moments_geo", std, self.scheme.name)

    # ── Skewness ──────────────────────────────────────────────────────

    def skewness_fw_log(self, sk: float) -> str | None:
        """Skewness class name for a Folk & Ward logarithmic (phi) skewness value."""
        return _core.classify("skewness_fw_log", sk, self.scheme.name)

    def skewness_fw_geo(self, sk: float) -> str | None:
        """Skewness class name for a Folk & Ward geometric skewness value."""
        return _core.classify("skewness_fw_geo", sk, self.scheme.name)

    def skewness_moments_log(self, sk: float) -> str | None:
        """Skewness class name for a logarithmic-moments skewness value."""
        return _core.classify("skewness_moments_log", sk, self.scheme.name)

    def skewness_moments_geo(self, sk: float) -> str | None:
        """Skewness class name for a geometric-moments skewness value."""
        return _core.classify("skewness_moments_geo", sk, self.scheme.name)

    # ── Kurtosis ──────────────────────────────────────────────────────

    def kurtosis_fw_log(self, kg: float) -> str | None:
        """Kurtosis class name for a Folk & Ward logarithmic kurtosis value."""
        return _core.classify("kurtosis_fw_log", kg, self.scheme.name)

    def kurtosis_fw_geo(self, kg: float) -> str | None:
        """Kurtosis class name for a Folk & Ward geometric kurtosis value."""
        return _core.classify("kurtosis_fw_geo", kg, self.scheme.name)

    def kurtosis_moments_log(self, k: float) -> str | None:
        """Kurtosis class name for a logarithmic-moments kurtosis value."""
        return _core.classify("kurtosis_moments_log", k, self.scheme.name)

    def kurtosis_moments_geo(self, k: float) -> str | None:
        """Kurtosis class name for a geometric-moments kurtosis value."""
        return _core.classify("kurtosis_moments_geo", k, self.scheme.name)

    # ── Utility ───────────────────────────────────────────────────────

    @property
    def sorting_class_names(self) -> list[str]:
        """Ordered list of sorting class names (finest → coarsest)."""
        return _core.sorting_class_names(self.scheme.name)


# ---------------------------------------------------------------------------
# Standalone functions — kept for backward compatibility and direct use
# ---------------------------------------------------------------------------


def classify_mean_wentworth_phi(
    mean_phi: float, scheme: ClassificationScheme = ClassificationScheme.GRADISTAT
) -> str | None:
    """Wentworth (or ISO 14688) grade name for a mean grain size in phi units."""
    return _core.classify("mean_wentworth_phi", mean_phi, scheme.name)


def classify_mean_wentworth_um(
    mean_um: float, scheme: ClassificationScheme = ClassificationScheme.GRADISTAT
) -> str | None:
    """Wentworth (or ISO 14688) grade name for a mean grain size in µm."""
    return _core.classify("mean_wentworth_um", mean_um, scheme.name)


def classify_sorting_fw_log(
    std: float, scheme: ClassificationScheme = ClassificationScheme.GRADISTAT
) -> str | None:
    """Sorting class name for a Folk & Ward logarithmic (phi) standard deviation."""
    return _core.classify("sorting_fw_log", std, scheme.name)


def classify_skewness_fw_log(skewness: float) -> str | None:
    """Skewness class name for a Folk & Ward logarithmic (phi) skewness value."""
    return _core.classify("skewness_fw_log", skewness, ClassificationScheme.GRADISTAT.name)


def classify_kurtosis_fw_log(kurtosis: float) -> str | None:
    """Kurtosis class name for a Folk & Ward logarithmic kurtosis value."""
    return _core.classify("kurtosis_fw_log", kurtosis, ClassificationScheme.GRADISTAT.name)


def classify_sorting_fw_geo(
    std: float, scheme: ClassificationScheme = ClassificationScheme.GRADISTAT
) -> str | None:
    """Sorting class name for a Folk & Ward geometric standard deviation."""
    return _core.classify("sorting_fw_geo", std, scheme.name)


def classify_skewness_fw_geo(skewness: float) -> str | None:
    """Skewness class name for a Folk & Ward geometric skewness value."""
    return _core.classify("skewness_fw_geo", skewness, ClassificationScheme.GRADISTAT.name)


def classify_kurtosis_fw_geo(kurtosis: float) -> str | None:
    """Kurtosis class name for a Folk & Ward geometric kurtosis value."""
    return _core.classify("kurtosis_fw_geo", kurtosis, ClassificationScheme.GRADISTAT.name)


def classify_sorting_moments_geo(
    std: float, scheme: ClassificationScheme = ClassificationScheme.GRADISTAT
) -> str | None:
    """Sorting class name for a geometric-moments standard deviation."""
    return _core.classify("sorting_moments_geo", std, scheme.name)


def classify_skewness_moments_geo(skewness: float) -> str | None:
    """Skewness class name for a geometric-moments skewness value."""
    return _core.classify("skewness_moments_geo", skewness, ClassificationScheme.GRADISTAT.name)


def classify_kurtosis_moments_geo(kurtosis: float) -> str | None:
    """Kurtosis class name for a geometric-moments kurtosis value."""
    return _core.classify("kurtosis_moments_geo", kurtosis, ClassificationScheme.GRADISTAT.name)


def classify_sorting_moments_log(
    std: float, scheme: ClassificationScheme = ClassificationScheme.GRADISTAT
) -> str | None:
    """Sorting class name for a logarithmic-moments standard deviation."""
    return _core.classify("sorting_moments_log", std, scheme.name)


def classify_skewness_moments_log(skewness: float) -> str | None:
    """Skewness class name for a logarithmic-moments skewness value."""
    return _core.classify("skewness_moments_log", skewness, ClassificationScheme.GRADISTAT.name)


def classify_kurtosis_moments_log(kurtosis: float) -> str | None:
    """Kurtosis class name for a logarithmic-moments kurtosis value."""
    return _core.classify("kurtosis_moments_log", kurtosis, ClassificationScheme.GRADISTAT.name)
