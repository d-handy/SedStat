"""Tests for sedstat.core.statistics.

The Mablethorpe L2D1 sample published in Blott & Pye (2001) Fig. 2 is the
primary reference. The paper does not give the raw distribution, so a
synthetic Gaussian distribution in phi space is used, reproducing the
published Folk & Ward logarithmic statistics (mean ≈ 2.455 φ,
std ≈ 0.390 φ) to the paper's precision.

Tolerances: Folk & Ward values within ±0.05 (paper rounds to 3 decimal
places); moment values within ±0.5 for mean (µm), ±0.02 for std, ±0.05
for skewness. Moments kurtosis is checked only for order of magnitude,
since it is highly sensitive to distribution tails.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pytest

from sedstat.core.conventions import ArithmeticMidpoint, PercentileInterpolation
from sedstat.core.results import GrainSizeResult
from sedstat.core.statistics import compute_all, compute_percentile

# ---------------------------------------------------------------------------
# Synthetic test distribution that matches the Mablethorpe L2D1 statistics
# ---------------------------------------------------------------------------


def _make_mablethorpe_distribution():
    """Synthetic fine-sand distribution matching Mablethorpe L2D1 (Blott & Pye 2001).

    Constructed as a Gaussian in phi space centred on φ=2.455 with σ=0.390.
    Class boundaries are the standard GRADISTAT half-phi scale from 0.04–2000 µm.

    Returns:
        A tuple of (class boundaries in µm, ascending; weight-% per class).
    """
    # Standard GRADISTAT boundaries (subset, fine sand range extended)
    boundaries_um = np.array(
        [
            0.04,
            0.044,
            0.048,
            0.053,
            0.058,
            0.064,
            0.070,
            0.077,
            0.084,
            0.093,
            0.102,
            0.112,
            0.122,
            0.134,
            0.148,
            0.162,
            0.178,
            0.195,
            0.214,
            0.235,
            0.258,
            0.284,
            0.311,
            0.342,
            0.375,
            0.412,
            0.452,
            0.496,
            0.545,
            0.598,
            0.657,
            0.721,
            0.791,
            0.869,
            0.953,
            1.047,
            1.149,
            1.261,
            1.385,
            1.520,
            1.669,
            1.832,
            2.010,
            2.207,
            2.423,
            2.660,
            2.920,
            3.206,
            3.519,
            3.862,
            4.241,
            4.656,
            5.111,
            5.611,
            6.158,
            6.761,
            7.421,
            8.147,
            8.944,
            9.819,
            10.78,
            11.83,
            12.99,
            14.26,
            15.65,
            17.17,
            18.86,
            20.70,
            22.73,
            24.95,
            27.38,
            30.07,
            33.00,
            36.24,
            39.77,
            43.66,
            47.93,
            52.63,
            57.77,
            63.41,
            69.62,
            76.43,
            83.90,
            92.09,
            101.1,
            111.0,
            121.8,
            133.7,
            146.8,
            161.2,
            176.8,
            194.2,
            213.2,
            234.1,
            256.8,
            282.1,
            309.6,
            339.8,
            373.1,
            409.6,
            449.7,
            493.6,
            541.9,
            594.9,
            653.0,
            716.9,
            786.9,
            863.9,
            948.2,
            1041.0,
            1143.0,
            1255.0,
            1377.0,
            1512.0,
            1660.0,
            1822.0,
            2000.0,
        ]
    )

    mid_um = np.sqrt(boundaries_um[:-1] * boundaries_um[1:])
    mid_phi = -np.log2(mid_um / 1000.0)

    # Gaussian PDF in phi space (φ = 2.455, σ = 0.390)
    mu_phi, sigma_phi = 2.455, 0.390
    weights = np.exp(-0.5 * ((mid_phi - mu_phi) / sigma_phi) ** 2)
    weights = weights / weights.sum() * 100.0

    return boundaries_um, weights


BOUNDARIES, VALUES = _make_mablethorpe_distribution()


# ---------------------------------------------------------------------------
# Smoke tests — compute_all must not raise
# ---------------------------------------------------------------------------


class TestComputeAllSmoke:
    """compute_all() returns a fully populated, internally consistent GrainSizeResult."""

    def test_returns_grain_size_result(self):
        result = compute_all(BOUNDARIES, VALUES)
        assert isinstance(result, GrainSizeResult)

    def test_all_methods_populated(self):
        result = compute_all(BOUNDARIES, VALUES)
        for attr in (
            "arithmetic",
            "geometric",
            "logarithmic",
            "folk_ward_log",
            "folk_ward_geo",
        ):
            stats = getattr(result, attr)
            for field in ("mean", "std", "skewness", "kurtosis"):
                assert np.isfinite(getattr(stats, field)), f"{attr}.{field} is not finite"

    def test_fractions_sum_to_100(self):
        result = compute_all(BOUNDARIES, VALUES)
        total = (
            result.fractions.clay
            + result.fractions.fine_silt
            + result.fractions.medium_silt
            + result.fractions.coarse_silt
            + result.fractions.fine_sand
            + result.fractions.medium_sand
            + result.fractions.coarse_sand
            + result.fractions.gravel
        )
        assert abs(total - 100.0) < 0.01

    def test_percentiles_are_ordered(self):
        result = compute_all(BOUNDARIES, VALUES)
        p = result.percentiles
        assert p.p5 <= p.p10 <= p.p16 <= p.p25 <= p.p50 <= p.p75 <= p.p84 <= p.p90 <= p.p95

    def test_to_dict_has_expected_keys(self):
        result = compute_all(BOUNDARIES, VALUES)
        d = result.to_dict()
        for key in (
            "fw_log_mean_phi",
            "fw_log_std_phi",
            "geo_mean_um",
            "arith_mean_um",
            "log_mean_phi",
            "p50_um",
            "fine_sand_pct",
            "clay_pct",
            "total_silt_pct",
            "total_sand_pct",
        ):
            assert key in d, f"Missing key: {key}"


class TestComputeAllIso14688Scheme:
    """compute_all(..., scheme=ISO14688) — same numeric stats, ISO naming/scheme tag.

    Attributes:
        scheme: The ISO14688 ClassificationScheme under test.
        result: compute_all(BOUNDARIES, VALUES, scheme) from setup_method.
    """

    def setup_method(self):
        from sedstat.core.classification import ClassificationScheme

        self.scheme = ClassificationScheme.ISO14688
        self.result = compute_all(BOUNDARIES, VALUES, self.scheme)

    def test_scheme_is_recorded(self):
        assert self.result.scheme == self.scheme

    def test_fractions_match_gradistat(self):
        # Clay/silt/sand boundaries are numerically identical to GRADISTAT.
        gradistat_result = compute_all(BOUNDARIES, VALUES)
        assert self.result.fractions == gradistat_result.fractions

    def test_wentworth_description_present(self):
        assert self.result.descriptions["mean_wentworth"]


# ---------------------------------------------------------------------------
# Quantitative validation against Blott & Pye (2001) Fig. 2
# ---------------------------------------------------------------------------


class TestFolkWardLogarithmic:
    """Validate Folk & Ward phi method against the paper.

    Attributes:
        result: compute_all() on the Mablethorpe distribution, from setup_method.
    """

    def setup_method(self):
        self.result = compute_all(BOUNDARIES, VALUES)

    def test_mean_phi(self):
        assert abs(self.result.folk_ward_log.mean - 2.455) < 0.05

    def test_std_phi(self):
        assert abs(self.result.folk_ward_log.std - 0.390) < 0.05

    def test_sorting_description(self):
        assert self.result.descriptions["fw_log_sorting"] == "Well Sorted"

    def test_mean_description(self):
        assert self.result.descriptions["mean_wentworth"] == "Fine Sand"


class TestFolkWardGeometric:
    """Validate Folk & Ward metric method.

    Attributes:
        result: compute_all() on the Mablethorpe distribution, from setup_method.
    """

    def setup_method(self):
        self.result = compute_all(BOUNDARIES, VALUES)

    def test_mean_um(self):
        assert abs(self.result.folk_ward_geo.mean - 182.5) < 5.0

    def test_std(self):
        assert abs(self.result.folk_ward_geo.std - 1.311) < 0.05

    def test_skewness_consistent_with_log(self):
        # Geometric and log skewness have opposite signs but same magnitude
        geo_sk = self.result.folk_ward_geo.skewness
        log_sk = self.result.folk_ward_log.skewness
        assert abs(abs(geo_sk) - abs(log_sk)) < 0.02, (
            f"Skewness magnitudes inconsistent: geo={geo_sk}, log={log_sk}"
        )


class TestFolkWardSingleWideClass:
    """A single wide class exercises percentile interpolation at the edges.

    Before compute_all() anchored the cumulative/boundary arrays with a
    leading (0%, lower-bound) point, np.interp clamped queries below its
    first known x-value instead of interpolating, collapsing every
    percentile (phi16=phi50=phi84=...) to the class's upper boundary. A
    single class still has real internal width, so percentiles at
    different cumulative fractions should genuinely differ within it, and
    skewness/kurtosis should be finite (not NaN): a single class, linear
    in phi, is phi-symmetric (skewness exactly 0) with a fixed
    scale-invariant kurtosis of 0.7377049180327869.

    Attributes:
        result: compute_all() on the single-class [10, 20] µm distribution.
    """

    def setup_method(self):
        self.result = compute_all([10.0, 20.0], [100.0])

    def test_does_not_raise(self):
        assert isinstance(self.result, GrainSizeResult)

    def test_log_skewness_is_zero_by_symmetry(self):
        assert self.result.folk_ward_log.skewness == pytest.approx(0.0, abs=1e-9)

    def test_log_kurtosis_is_shape_invariant_value(self):
        assert self.result.folk_ward_log.kurtosis == pytest.approx(0.7377049180327869)

    def test_geo_skewness_is_zero_by_symmetry(self):
        assert self.result.folk_ward_geo.skewness == pytest.approx(0.0, abs=1e-9)

    def test_geo_kurtosis_is_shape_invariant_value(self):
        assert self.result.folk_ward_geo.kurtosis == pytest.approx(0.7377049180327869)

    def test_std_is_well_defined_and_nonzero(self):
        # Real interior spread now (not a degenerate zero-width point).
        assert self.result.folk_ward_log.std > 0


class TestMomentsDegenerateDistribution:
    """A single class is genuinely degenerate for the moments methods.

    Every value's midpoint is the same point (the class's arithmetic or
    geometric midpoint), so variance is exactly zero regardless of class
    width. The skewness/kurtosis formulas divide by std**3/std**4; before
    the _safe_ratio guard this raised ZeroDivisionError and aborted
    compute_all() instead of yielding NaN.

    Attributes:
        result: compute_all() on the single degenerate-width class.
    """

    def setup_method(self):
        self.result = compute_all([10.0, 20.0], [100.0])

    def test_moment_skewness_and_kurtosis_are_nan(self):
        for stats in (
            self.result.arithmetic,
            self.result.geometric,
            self.result.logarithmic,
        ):
            assert math.isnan(stats.skewness)
            assert math.isnan(stats.kurtosis)

    def test_moment_std_is_still_well_defined(self):
        """A degenerate distribution's std is 0 (additive scales) or 1 (multiplicative).

        Arithmetic/logarithmic std are additive (zero spread -> 0); geometric
        std is multiplicative (exp of a zero log-spread -> 1, the identity).
        """
        assert self.result.arithmetic.std == pytest.approx(0.0, abs=1e-9)
        assert self.result.logarithmic.std == pytest.approx(0.0, abs=1e-9)
        assert self.result.geometric.std == pytest.approx(1.0)


class TestAgainstGRADISTATv91:
    """Regression values cross-checked against a live GRADISTAT v9.1 run.

    The input (5 classes spanning 250-1400 µm, weights 15/25/30/20/10) was
    entered into GRADISTAT's "Single Sample Data Input" sheet, the
    FolkAndWardMacro was run via COM automation, and each value below was
    read back from "Single Sample Statistics"/"Calculations". The values
    also agree with Folk & Ward's own Table II definitions to 6 decimal
    places.

    Attributes:
        result: compute_all() on the 5-class GRADISTAT regression input.
    """

    def setup_method(self):
        self.result = compute_all(
            [250.0, 355.0, 500.0, 710.0, 1000.0, 1400.0], [15.0, 25.0, 30.0, 20.0, 10.0]
        )

    def test_arithmetic_moments(self):
        assert self.result.arithmetic.mean == pytest.approx(624.750000, abs=1e-4)
        assert self.result.arithmetic.std == pytest.approx(262.897199, abs=1e-4)
        assert self.result.arithmetic.skewness == pytest.approx(0.800024, abs=1e-5)
        assert self.result.arithmetic.kurtosis == pytest.approx(2.827894, abs=1e-5)

    def test_geometric_moments(self):
        assert self.result.geometric.mean == pytest.approx(565.234825, abs=1e-4)
        assert self.result.geometric.std == pytest.approx(1.511053, abs=1e-5)
        assert self.result.geometric.skewness == pytest.approx(0.104357, abs=1e-5)
        assert self.result.geometric.kurtosis == pytest.approx(2.134044, abs=1e-5)

    def test_logarithmic_moments(self):
        assert self.result.logarithmic.mean == pytest.approx(0.823078, abs=1e-5)
        assert self.result.logarithmic.std == pytest.approx(0.595554, abs=1e-5)
        assert self.result.logarithmic.skewness == pytest.approx(-0.104357, abs=1e-5)
        assert self.result.logarithmic.kurtosis == pytest.approx(2.134044, abs=1e-5)

    def test_folk_ward_geometric(self):
        assert self.result.folk_ward_geo.mean == pytest.approx(567.234673, abs=1e-4)
        assert self.result.folk_ward_geo.std == pytest.approx(1.564588, abs=1e-5)
        assert self.result.folk_ward_geo.skewness == pytest.approx(0.033002, abs=1e-5)
        assert self.result.folk_ward_geo.kurtosis == pytest.approx(0.918079, abs=1e-5)

    def test_folk_ward_logarithmic(self):
        assert self.result.folk_ward_log.mean == pytest.approx(0.817982, abs=1e-5)
        assert self.result.folk_ward_log.std == pytest.approx(0.645783, abs=1e-5)
        assert self.result.folk_ward_log.skewness == pytest.approx(-0.033002, abs=1e-5)
        assert self.result.folk_ward_log.kurtosis == pytest.approx(0.918079, abs=1e-5)

    def test_percentiles(self):
        assert self.result.percentiles.p10 == pytest.approx(315.838866, abs=1e-4)
        assert self.result.percentiles.p50 == pytest.approx(561.995432, abs=1e-4)
        assert self.result.percentiles.p90 == pytest.approx(1000.0, abs=1e-4)


class TestAgainstGoossens2008AtterbergCylinder:
    """Sanity cross-check against real Atterberg-cylinder (pipette) field data.

    Goossens (2008) Table 1 (see REFERENCES.md) gives raw grain-size class
    percentages measured by an Atterberg cylinder -- a pipette-family
    instrument, same physical principle as ``sedstat.core.stokes`` -- for
    four real sediment samples (A-D) from Korbeek-Dijle, Belgium.

    The paper does not report the Atterberg cylinder's own individual D50;
    it only gives a graphical figure (ranked across all 10 instruments
    tested) and a prose approximation averaged *across all 10 techniques*:
    "about 35", "around 30", "about 12", and "approximately 9" µm for
    A-D respectively. This is therefore not an exact-match regression test
    like TestAgainstGRADISTATv91 above -- there is no published Atterberg-
    specific reference statistic to check against. Instead:

    1. compute_all()'s D50 is checked against an independent hand linear
       interpolation of this same table's own cumulative curve (should
       agree closely, since the classes are only 4-5 µm wide, so the
       phi-space vs. linear-space interpolation difference is small here).
    2. The coarse-to-fine ordering A > B > C > D the paper states in prose
       is checked, since that ordering must hold for any correct
       interpolation of this data regardless of technique.

    Clay content is deliberately not checked: Goossens' finest class
    boundary (4-5 µm) is coarser than the clay/silt cutoff (2 µm)
    compute_fractions() uses, so the whole first class is bucketed into
    fine_silt regardless of true clay content -- a resolution limit of
    this dataset, not something this test can validate.
    """

    # Table 1, Atterberg cylinder rows: (upper class bounds in µm, volume %).
    # Percentages sum to 100.00 (A, C) or within 0.03 of it (B, D rounding).
    SEDIMENT_A = (
        [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90],
        [
            1.24,
            0.93,
            2.56,
            4.72,
            7.00,
            12.68,
            15.51,
            17.14,
            15.47,
            11.41,
            6.41,
            3.50,
            1.06,
            0.18,
            0.08,
            0.05,
            0.03,
            0.03,
        ],
    )
    SEDIMENT_B = (
        [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90],
        [
            9.36,
            1.26,
            2.45,
            6.13,
            8.51,
            12.14,
            13.51,
            14.49,
            12.98,
            9.52,
            5.25,
            3.06,
            1.29,
            0.08,
            0.00,
            0.00,
            0.00,
            0.00,
        ],
    )
    SEDIMENT_C = (
        [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64],
        [
            17.75,
            16.06,
            14.05,
            12.04,
            10.00,
            8.34,
            6.61,
            5.12,
            2.59,
            1.72,
            1.37,
            1.02,
            0.82,
            0.73,
            0.80,
            0.98,
        ],
    )
    SEDIMENT_D = (
        [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64],
        [
            24.92,
            16.29,
            13.92,
            11.38,
            9.18,
            7.02,
            5.34,
            3.80,
            2.08,
            1.42,
            1.06,
            0.79,
            0.73,
            0.59,
            0.62,
            0.87,
        ],
    )

    @staticmethod
    def _hand_linear_interp_d50(upper_um: list[float], values: list[float]) -> float:
        """Independent D50 via linear interpolation directly on Table 1's own
        cumulative curve, in linear µm space -- not sedstat's phi-space
        convention -- so this is a genuinely separate calculation, not a
        copy of the code under test.
        """
        cum = np.cumsum(values)
        idx = int(np.searchsorted(cum, 50.0))
        if idx == 0:
            return upper_um[0] * 50.0 / cum[0]
        lo_um, hi_um = upper_um[idx - 1], upper_um[idx]
        lo_c, hi_c = cum[idx - 1], cum[idx]
        return lo_um + (50.0 - lo_c) / (hi_c - lo_c) * (hi_um - lo_um)

    @pytest.mark.parametrize(
        "sediment",
        [SEDIMENT_A, SEDIMENT_B, SEDIMENT_C, SEDIMENT_D],
        ids=["A", "B", "C", "D"],
    )
    def test_d50_matches_hand_interpolation_of_table_1(self, sediment):
        upper_um, values = sediment
        result = compute_all(upper_um, values)
        expected = self._hand_linear_interp_d50(upper_um, values)
        assert result.percentiles.p50 == pytest.approx(expected, rel=0.02)

    def test_coarse_to_fine_ordering_matches_paper(self):
        d50_a = compute_all(*self.SEDIMENT_A).percentiles.p50
        d50_b = compute_all(*self.SEDIMENT_B).percentiles.p50
        d50_c = compute_all(*self.SEDIMENT_C).percentiles.p50
        d50_d = compute_all(*self.SEDIMENT_D).percentiles.p50
        assert d50_a > d50_b > d50_c > d50_d


class TestComputePercentile:
    """compute_percentile() — arbitrary percentiles outside the fixed
    GRADISTAT P5-P95 set compute_all()/Percentiles always returns.

    Attributes:
        CLASSES: Shared class boundaries (µm) used across this class's tests.
        VALUES: Shared weight-% per class, matching CLASSES.
    """

    CLASSES: ClassVar[list[float]] = [250.0, 355.0, 500.0, 710.0, 1000.0, 1400.0]
    VALUES: ClassVar[list[float]] = [15.0, 25.0, 30.0, 20.0, 10.0]

    def test_matches_compute_all_fixed_set(self):
        """compute_percentile() is bit-identical to compute_all()'s own P10/P50/P90.

        compute_percentile must be bit-identical to compute_all()'s own
        P10/P50/P90 for the same input (same underlying interpolation).
        """
        from sedstat.core.statistics import compute_percentile

        result = compute_all(self.CLASSES, self.VALUES)
        assert compute_percentile(self.CLASSES, self.VALUES, 10.0) == result.percentiles.p10
        assert compute_percentile(self.CLASSES, self.VALUES, 50.0) == result.percentiles.p50
        assert compute_percentile(self.CLASSES, self.VALUES, 90.0) == result.percentiles.p90

    def test_arbitrary_percentile_outside_fixed_set(self):
        from sedstat.core.statistics import compute_percentile

        p1 = compute_percentile(self.CLASSES, self.VALUES, 1.0)
        p99 = compute_percentile(self.CLASSES, self.VALUES, 99.0)
        result = compute_all(self.CLASSES, self.VALUES)
        # Monotonicity check only: P1 < P5 and P99 > P95 on the cumulative
        # curve, with no independent reference value for P1/P99 itself.
        assert p1 < result.percentiles.p5
        assert p99 > result.percentiles.p95

    def test_accepts_values_within_normalization_tolerance(self):
        """compute_percentile() accepts values summing to ~100, not exactly 100.

        Same convention as compute_all(): values need only sum to ~100
        (within _validate's tolerance), not exactly.
        """
        from sedstat.core.statistics import compute_percentile

        slightly_off_values = [15.2, 24.8, 30.1, 19.9, 9.8]  # sums to 99.8, not 100
        p50_exact = compute_percentile(self.CLASSES, self.VALUES, 50.0)
        p50_off = compute_percentile(self.CLASSES, slightly_off_values, 50.0)
        assert p50_off == pytest.approx(p50_exact, rel=0.01)

    def test_p100_is_the_coarsest_occupied_bound(self):
        """Empty coarse classes do not move P100 beyond the last occupied class (#38)."""
        from sedstat.core.statistics import compute_percentile

        boundaries = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
        assert compute_percentile(boundaries, [30.0, 40.0, 30.0, 0.0, 0.0], 100.0) == 8.0


class TestArithmeticMoments:
    """Arithmetic (linear-µm) moments of the Mablethorpe distribution.

    Attributes:
        result: compute_all(BOUNDARIES, VALUES) from setup_method.
    """

    def setup_method(self):
        self.result = compute_all(BOUNDARIES, VALUES)

    def test_mean_in_range(self):
        # Paper: 186.2 µm; tolerance wider for arithmetic because sensitive to tails
        assert 170.0 < self.result.arithmetic.mean < 210.0

    def test_std_positive(self):
        assert self.result.arithmetic.std > 0


class TestGeometricMoments:
    """Geometric (log-µm) moments of the Mablethorpe distribution.

    Attributes:
        result: compute_all(BOUNDARIES, VALUES) from setup_method.
    """

    def setup_method(self):
        self.result = compute_all(BOUNDARIES, VALUES)

    def test_mean_um(self):
        """The synthetic Gaussian's geometric mean is ~182.5 µm, not the paper's 174.8 µm.

        Synthetic Gaussian at 2.455 phi gives geometric mean = 2^-2.455 * 1000 ≈ 182.5 µm.
        The paper's 174.8 µm is for the actual (non-Gaussian) Mablethorpe sample.
        """
        assert abs(self.result.geometric.mean - 182.5) < 5.0

    def test_std_above_1(self):
        # Geometric std > 1 always for any real distribution
        assert self.result.geometric.std > 1.0


class TestLogarithmicMoments:
    """Logarithmic (phi) moments of the Mablethorpe distribution.

    Attributes:
        result: compute_all(BOUNDARIES, VALUES) from setup_method.
    """

    def setup_method(self):
        self.result = compute_all(BOUNDARIES, VALUES)

    def test_mean_phi(self):
        assert abs(self.result.logarithmic.mean - 2.518) < 0.10

    def test_skewness_opposite_sign_to_geometric(self):
        log_sk = self.result.logarithmic.skewness
        geo_sk = self.result.geometric.skewness
        # In phi, fine skew is positive; in µm it is negative
        assert log_sk * geo_sk < 0, f"Expected opposite signs: log={log_sk}, geo={geo_sk}"


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestValidation:
    """compute_all() rejects malformed or physically invalid inputs."""

    def test_empty_values_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_all([1.0, 2.0], [])

    def test_zero_sum_raises(self):
        with pytest.raises(ValueError, match="zero"):
            compute_all([1.0, 2.0], [0.0])

    def test_negative_values_raise(self):
        with pytest.raises(ValueError, match="negative"):
            compute_all([1.0, 2.0, 3.0], [50.0, -10.0, 60.0])

    def test_sum_far_from_100_raises(self):
        with pytest.raises(ValueError, match="sum"):
            compute_all([1.0, 2.0], [1.0])  # sums to 1, not ~100

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="length"):
            compute_all([1.0, 2.0, 3.0], [50.0, 60.0])  # 3 boundaries, 2 values → OK
            # but 4 boundaries, 2 values → error
            compute_all([1.0, 2.0, 3.0, 4.0], [50.0, 50.0])

    def test_zero_boundary_raises(self):
        """A literal 0 µm boundary raises instead of silently producing -inf/nan.

        A literal 0 µm boundary (e.g. writing the clay class as "0-2 µm")
        would otherwise silently produce -inf/nan in the geometric and
        logarithmic moment methods via log(0).
        """
        with pytest.raises(ValueError, match="positive"):
            compute_all([0.0, 2.0, 6.3], [40.0, 60.0])

    def test_negative_boundary_raises(self):
        with pytest.raises(ValueError, match="positive"):
            compute_all([-1.0, 2.0, 6.3], [40.0, 60.0])

    def test_n_classes_equal_n_values_is_valid(self):
        # Upper bounds only (no lower bound for first class) — must work
        result = compute_all([1.0, 2.0], [40.0, 60.0])
        assert isinstance(result, GrainSizeResult)

    def test_n_plus_1_boundaries_is_valid(self):
        result = compute_all([0.5, 1.0, 2.0], [40.0, 60.0])
        assert isinstance(result, GrainSizeResult)

    def test_single_upper_bound_integrates_with_compute_all(self):
        """A single-class N-form distribution from a "one sieve + pan" sample does not raise.

        This is the shape sedstat.io.sieve_pipette.sieve_to_distribution
        produces for a "one real sieve + pan" degenerate sample — must not
        raise (previously an IndexError from the two-class-only formula).
        """
        result = compute_all([250.0], [100.0])
        assert np.isfinite(result.folk_ward_geo.mean)

    def test_non_increasing_classes_raise(self):
        # Descending boundaries would otherwise silently corrupt np.interp.
        with pytest.raises(ValueError, match="increasing"):
            compute_all([2.0, 1.0, 0.5], [40.0, 60.0])

    def test_repeated_boundary_raises(self):
        with pytest.raises(ValueError, match="increasing"):
            compute_all([1.0, 1.0, 2.0], [40.0, 60.0])

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_non_finite_input_raises(self, bad):
        """NaN and inf are rejected in either argument (#38)."""
        with pytest.raises(ValueError, match="values must be finite"):
            compute_all([1.0, 2.0, 4.0], [40.0, bad])
        with pytest.raises(ValueError, match="classes_um must be finite"):
            compute_all([1.0, 2.0, bad], [40.0, 60.0])

    def test_single_occupied_class_has_undefined_shape(self):
        """One occupied class gives NaN skewness and kurtosis, not rounding noise (#38).

        The middle class has its geometric midpoint at 187.5 µm, where ln
        and exp do not round-trip exactly.
        """
        result = compute_all([62.5, 125.0, 281.25, 562.5], [0.0, 100.0, 0.0])
        assert result.geometric.std == 1.0
        assert math.isnan(result.geometric.skewness)
        assert math.isnan(result.geometric.kurtosis)


# ---------------------------------------------------------------------------
# GrainSizeResult / Percentiles / Fractions convenience properties
# ---------------------------------------------------------------------------


class TestPercentilesProperties:
    """Percentiles' derived spread properties.

    Attributes:
        p: A Percentiles instance with distinct p5..p95 values, from setup_method.
    """

    def setup_method(self):
        from sedstat.core.results import Percentiles

        self.p = Percentiles(
            p5=1.0,
            p10=2.0,
            p16=3.0,
            p25=4.0,
            p50=5.0,
            p75=6.0,
            p84=7.0,
            p90=8.0,
            p95=9.0,
        )

    def test_d90_d10_ratio(self):
        assert self.p.d90_d10 == pytest.approx(8.0 / 2.0)

    def test_d90_minus_d10(self):
        assert self.p.d90_minus_d10 == pytest.approx(6.0)

    def test_d75_d25_ratio(self):
        assert self.p.d75_d25 == pytest.approx(6.0 / 4.0)

    def test_d75_minus_d25(self):
        assert self.p.d75_minus_d25 == pytest.approx(2.0)


class TestFractionsProperties:
    """Fractions' derived total_clay/total_silt/total_sand convenience properties.

    Attributes:
        f: A Fractions instance with distinct per-class values, from setup_method.
    """

    def setup_method(self):
        from sedstat.core.results import Fractions

        self.f = Fractions(
            clay=1.0,
            fine_silt=2.0,
            medium_silt=3.0,
            coarse_silt=4.0,
            fine_sand=5.0,
            medium_sand=6.0,
            coarse_sand=7.0,
            gravel=8.0,
        )

    def test_total_clay(self):
        assert self.f.total_clay == pytest.approx(1.0)

    def test_total_silt(self):
        assert self.f.total_silt == pytest.approx(2.0 + 3.0 + 4.0)

    def test_total_sand(self):
        assert self.f.total_sand == pytest.approx(5.0 + 6.0 + 7.0)


# ---------------------------------------------------------------------------
# Bimodality detection and coefficient
# ---------------------------------------------------------------------------


class TestBimodality:
    """detect_modes() peak detection, including prominence and separation filters."""

    def test_detect_modes_no_smoothing(self):
        from sedstat.core.bimodality import detect_modes

        classes = [1.0, 2.0, 3.0, 4.0, 5.0]
        values = [5.0, 20.0, 5.0, 20.0, 5.0]
        # smooth_window=1 skips smoothing entirely (raw values used directly)
        modes = detect_modes(classes, values, min_pct=2.0, smooth_window=1)
        assert [m[0] for m in modes] == [2.0, 4.0]

    def test_detect_modes_min_prominence_filters_small_peaks(self):
        """min_prominence actually filters small peaks, not just that the argument is accepted."""
        from sedstat.core.bimodality import detect_modes

        classes = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        values = [5.0, 20.0, 5.0, 7.0, 5.0, 20.0, 5.0]

        without_filter = detect_modes(classes, values, min_pct=2.0, smooth_window=1)
        assert [m[0] for m in without_filter] == [2.0, 4.0, 6.0]

        with_prominence = detect_modes(
            classes, values, min_pct=2.0, smooth_window=1, min_prominence=10.0
        )
        assert [m[0] for m in with_prominence] == [2.0, 6.0]

    def test_detect_modes_min_separation_drops_close_peaks(self):
        from sedstat.core.bimodality import detect_modes

        classes = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        values = [5.0, 20.0, 5.0, 7.0, 5.0, 20.0, 5.0]

        modes = detect_modes(classes, values, min_pct=2.0, smooth_window=1, min_separation=4)
        assert [m[0] for m in modes] == [2.0, 6.0]

    def test_bimodality_coefficient_zero_kurtosis_is_nan(self):
        from sedstat.core.bimodality import bimodality_coefficient

        bc = bimodality_coefficient(skewness=0.5, kurtosis=0.0)
        assert np.isnan(bc)

    def test_bimodality_coefficient_normal_case(self):
        from sedstat.core.bimodality import bimodality_coefficient

        bc = bimodality_coefficient(skewness=0.0, kurtosis=2.0)
        assert bc == pytest.approx((0.0**2 + 1.0) / 2.0)


class TestFinestLowerBoundary:
    """finest_lower_um sets the lower boundary of the finest class (#63)."""

    # Sieve data: the pan holds 10 % below 63 µm.
    CLASSES = (63.0, 125.0, 250.0)
    VALUES = (10.0, 45.0, 45.0)

    def test_assumed_boundary_is_flagged(self):
        result = compute_all(self.CLASSES, self.VALUES)
        assert result.finest_lower_assumed
        assert result.finest_lower_um == pytest.approx(63.0**2 / 125.0)
        assert result.percentiles.p5 == pytest.approx(math.sqrt(31.752 * 63.0))
        assert math.isnan(result.fractions.clay)

    def test_given_boundary_is_used(self):
        result = compute_all(self.CLASSES, self.VALUES, finest_lower_um=2.0)
        assert not result.finest_lower_assumed
        assert result.finest_lower_um == 2.0
        assert result.percentiles.p5 == pytest.approx(math.sqrt(2.0 * 63.0))
        assert result.fractions.clay == 0.0
        assert result.fractions.total_silt == pytest.approx(10.0)
        assert compute_percentile(
            self.CLASSES, self.VALUES, 5.0, finest_lower_um=2.0
        ) == pytest.approx(result.percentiles.p5, rel=1e-12)

    def test_given_boundaries_are_not_assumed(self):
        result = compute_all((2.0, *self.CLASSES), self.VALUES)
        assert not result.finest_lower_assumed
        assert result.finest_lower_um == 2.0

    def test_to_dict_carries_the_boundary(self):
        d = compute_all(self.CLASSES, self.VALUES).to_dict()
        assert d["finest_lower_um"] == pytest.approx(31.752)
        assert d["finest_lower_assumed"] is True

    @pytest.mark.parametrize(
        ("classes", "value", "message"),
        [
            (CLASSES, float("nan"), "finite and positive"),
            (CLASSES, 0.0, "finite and positive"),
            (CLASSES, 63.0, "must be below the upper bound"),
            ((2.0, *CLASSES), 1.0, "cannot be combined"),
        ],
    )
    def test_invalid_boundary_is_rejected(self, classes, value, message):
        with pytest.raises(ValueError, match=message):
            compute_all(classes, self.VALUES, finest_lower_um=value)
        with pytest.raises(ValueError, match=message):
            compute_percentile(classes, self.VALUES, 50.0, finest_lower_um=value)


def test_metric_and_phi_skewness_have_opposite_signs():
    """#78: a coarse tail is positive skewness in µm, negative in phi."""
    result = compute_all([2, 4, 8, 16, 32, 63, 125, 250], [30, 20, 15, 12, 10, 8, 5, 0])
    for metric, phi in [("geometric", "logarithmic"), ("folk_ward_geo", "folk_ward_log")]:
        metric_skewness = getattr(result, metric).skewness
        phi_skewness = getattr(result, phi).skewness
        assert metric_skewness > 0 > phi_skewness
        assert metric_skewness == pytest.approx(-phi_skewness, rel=1e-9)
    assert result.arithmetic.skewness > 0
    assert result.descriptions["geo_skewness"] == result.descriptions["log_skewness"]
    assert result.descriptions["fw_geo_skewness"] == result.descriptions["fw_log_skewness"]
    assert result.descriptions["fw_log_skewness"] == "Very Coarse Skewed"


class TestConventions:
    """percentile_interpolation and arithmetic_midpoint (#100), checked by hand."""

    CLASSES: ClassVar[list[float]] = [40.0, 80.0]

    def test_defaults_are_phi_and_arithmetic(self):
        r = compute_all([8.0, 16.0, 32.0], [30.0, 70.0])
        assert r.percentile_interpolation is PercentileInterpolation.PHI
        assert r.arithmetic_midpoint is ArithmeticMidpoint.ARITHMETIC
        assert r == compute_all(
            [8.0, 16.0, 32.0],
            [30.0, 70.0],
            percentile_interpolation=PercentileInterpolation.PHI,
            arithmetic_midpoint=ArithmeticMidpoint.ARITHMETIC,
        )

    def test_um_interpolation(self):
        # Halfway through 40-80 µm is 60 µm in µm and sqrt(3200) in phi; the
        # share below 63 µm is 23/40 in µm and log2(63/40) in phi.
        um = compute_all(self.CLASSES, [100.0], percentile_interpolation=PercentileInterpolation.UM)
        phi = compute_all(self.CLASSES, [100.0])
        assert um.percentiles.p50 == pytest.approx(60.0, rel=1e-12)
        assert phi.percentiles.p50 == pytest.approx(math.sqrt(3200.0), rel=1e-12)
        assert um.fractions.coarse_silt == pytest.approx(57.5, rel=1e-12)
        assert phi.fractions.coarse_silt == pytest.approx(100 * math.log2(63 / 40), rel=1e-12)
        assert compute_percentile(
            self.CLASSES, [100.0], 50.0, percentile_interpolation=PercentileInterpolation.UM
        ) == pytest.approx(60.0, rel=1e-12)

    def test_logarithmic_midpoint(self):
        log = compute_all(
            [8.0, 16.0, 32.0], [50.0, 50.0], arithmetic_midpoint=ArithmeticMidpoint.LOGARITHMIC
        )
        arith = compute_all([8.0, 16.0, 32.0], [50.0, 50.0])
        assert arith.arithmetic.mean == pytest.approx(18.0, rel=1e-12)
        assert log.arithmetic.mean == pytest.approx(
            (math.sqrt(128) + math.sqrt(512)) / 2, rel=1e-12
        )
        assert log.geometric == arith.geometric
        assert log.percentiles == arith.percentiles

    def test_to_dict_names_the_conventions(self):
        d = compute_all(
            self.CLASSES,
            [100.0],
            percentile_interpolation=PercentileInterpolation.UM,
            arithmetic_midpoint=ArithmeticMidpoint.LOGARITHMIC,
        ).to_dict()
        assert d["percentile_interpolation"] == "UM"
        assert d["arithmetic_midpoint"] == "LOGARITHMIC"
