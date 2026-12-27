"""Tests for sedstat.core.fractions."""

import math

import pytest

from sedstat.core.classification import ClassificationScheme
from sedstat.core.fractions import compute_fractions


class TestFractionBoundaries:
    """Fractions are read off the cumulative curve, interpolated linearly in phi."""

    def test_all_clay(self):
        f = compute_fractions([0.5, 1.0, 1.9], [30.0, 40.0, 30.0])
        assert abs(f.clay - 100.0) < 0.01

    def test_class_ending_at_2_um_is_clay(self):
        """Regression for #61: the class up to 2 µm was counted as fine silt."""
        f = compute_fractions([2.0, 6.3], [40.0, 60.0])
        assert f.clay == pytest.approx(40.0)
        assert f.fine_silt == pytest.approx(60.0)

    def test_class_ending_at_63_um_is_coarse_silt(self):
        """Regression for #61: the class from 20 to 63 µm was counted as fine sand."""
        f = compute_fractions([20.0, 63.0, 200.0], [0.0, 100.0, 0.0])
        assert f.coarse_silt == pytest.approx(100.0)
        assert f.fine_sand == pytest.approx(0.0)

    def test_straddling_class_is_split_in_phi(self):
        """2 to 20 µm with 6.3 µm inside: the share below 6.3 µm is log2(3.15)/log2(10)."""
        f = compute_fractions([2.0, 20.0], [0.0, 100.0])
        assert f.fine_silt == pytest.approx(100.0 * math.log2(3.15) / math.log2(10), rel=1e-12)
        assert f.fine_silt + f.medium_silt == pytest.approx(100.0)

    def test_sieve_pan_without_lower_boundary_gives_nan(self):
        """The pan below 63 µm cannot be split into clay and silt grades."""
        f = compute_fractions([63.0, 125.0], [10.0, 90.0])
        assert math.isnan(f.clay)
        assert math.isnan(f.coarse_silt)
        assert f.fine_sand == pytest.approx(90.0)

    def test_all_gravel(self):
        f = compute_fractions([2000.0, 2500.0, 5000.0], [0.0, 60.0, 40.0])
        assert abs(f.gravel - 100.0) < 0.01

    def test_mixed_fractions_sum_to_100(self):
        classes = [1.0, 4.0, 10.0, 40.0, 100.0, 300.0, 1000.0]
        values = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
        f = compute_fractions(classes, values)
        total = (
            f.clay
            + f.fine_silt
            + f.medium_silt
            + f.coarse_silt
            + f.fine_sand
            + f.medium_sand
            + f.coarse_sand
            + f.gravel
        )
        assert abs(total - 100.0) < 0.01

    def test_zero_total_raises(self):
        with pytest.raises(ValueError, match="zero"):
            compute_fractions([1.0, 4.0], [0.0, 0.0])

    @pytest.mark.parametrize("bounds", [[2.0, 1.0], [-5.0, 2.0], [2.0, math.inf]])
    def test_bounds_not_increasing_raise(self, bounds):
        with pytest.raises(ValueError, match="strictly increasing"):
            compute_fractions(bounds, [50.0, 50.0])


class TestISO14688FractionBoundaries:
    """ISO 14688-1:2017 shares Wentworth's clay/silt/sand boundaries exactly."""

    def test_matches_gradistat(self):
        classes = [1.0, 4.0, 10.0, 40.0, 100.0, 300.0, 1000.0]
        values = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
        gradistat = compute_fractions(classes, values, ClassificationScheme.GRADISTAT)
        iso = compute_fractions(classes, values, ClassificationScheme.ISO14688)
        assert iso == gradistat

    def test_class_above_63_um_is_fine_sand(self):
        f = compute_fractions([63.0, 125.0], [0.0, 100.0], ClassificationScheme.ISO14688)
        assert abs(f.fine_sand - 100.0) < 0.01


class TestFractionHelpers:
    """Fractions' total_silt/total_sand convenience properties."""

    def test_total_silt(self):
        f = compute_fractions([2.0, 6.3, 20.0, 63.0], [0.0, 34.0, 33.0, 33.0])
        assert abs(f.total_silt - 100.0) < 0.01

    def test_total_sand(self):
        f = compute_fractions([63.0, 200.0, 630.0, 2000.0], [0.0, 34.0, 33.0, 33.0])
        assert abs(f.total_sand - 100.0) < 0.01
