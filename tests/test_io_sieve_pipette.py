"""Tests for sedstat.io.sieve_pipette."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np
import pytest

from sedstat.core.statistics import compute_all
from sedstat.core.stokes import stokes_settling_diameter_um
from sedstat.io.sieve_pipette import (
    PipetteRow,
    SievePipetteRecord,
    SieveRow,
    combine_sieve_pipette,
    pipette_to_distribution,
    read_sieve_pipette_csv,
    resolve_sieve_pipette_distribution,
    sieve_to_distribution,
    write_sieve_pipette_csv,
    write_sieve_pipette_template,
)

_HEADER = "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3"


def _write_temp_csv(content: str) -> Path:
    with tempfile.NamedTemporaryFile(
        suffix=".csv", delete=False, mode="w", encoding="utf-8"
    ) as tmp:
        tmp.write(content)
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# sieve_to_distribution
# ---------------------------------------------------------------------------


class TestSieveToDistribution:
    """sieve_to_distribution() converts sieve rows into a normalized class distribution."""

    def test_worked_example(self):
        rows = [
            SieveRow(mesh_um=0, weight_g=5.0),
            SieveRow(mesh_um=250, weight_g=60.0),
            SieveRow(mesh_um=500, weight_g=25.0),
            SieveRow(mesh_um=1000, weight_g=8.0),
            SieveRow(mesh_um=2000, weight_g=2.0),  # oversize, excluded from fit
        ]
        classes_um, values = sieve_to_distribution(rows)
        assert classes_um == [250.0, 500.0, 1000.0, 2000.0]
        # Weights are shifted (pan -> 250, 250's own weight -> 500, ...) and
        # normalized to sum 100 over the fitted (oversize-excluded) total.
        assert sum(values) == pytest.approx(100.0)
        expected_ratios = [5.0, 60.0, 25.0, 8.0]
        total = sum(expected_ratios)
        assert values == [pytest.approx(v / total * 100.0) for v in expected_ratios]

    def test_unsorted_input_is_sorted_internally(self):
        rows = [
            SieveRow(mesh_um=500, weight_g=25.0),
            SieveRow(mesh_um=0, weight_g=5.0),
            SieveRow(mesh_um=250, weight_g=60.0),
        ]
        classes_um, values = sieve_to_distribution(rows)
        assert classes_um == [250.0, 500.0]
        assert sum(values) == pytest.approx(100.0)
        assert values[0] / values[1] == pytest.approx(5.0 / 60.0)

    def test_integrates_with_compute_all(self):
        rows = [
            SieveRow(mesh_um=0, weight_g=5.0),
            SieveRow(mesh_um=63, weight_g=10.0),
            SieveRow(mesh_um=250, weight_g=60.0),
            SieveRow(mesh_um=1000, weight_g=25.0),
        ]
        classes_um, values = sieve_to_distribution(rows)
        result = compute_all(classes_um, values)
        assert np.isfinite(result.folk_ward_log.mean)


class TestSieveToDistributionValidation:
    """sieve_to_distribution() validates pan presence, mesh uniqueness, and weight sums."""

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            sieve_to_distribution([])

    def test_missing_pan_raises(self):
        rows = [
            SieveRow(mesh_um=250, weight_g=60.0),
            SieveRow(mesh_um=500, weight_g=25.0),
        ]
        with pytest.raises(ValueError, match="pan"):
            sieve_to_distribution(rows)

    def test_duplicate_mesh_raises(self):
        rows = [
            SieveRow(mesh_um=0, weight_g=5.0),
            SieveRow(mesh_um=250, weight_g=60.0),
            SieveRow(mesh_um=250, weight_g=10.0),
        ]
        with pytest.raises(ValueError, match="duplicate"):
            sieve_to_distribution(rows)

    def test_single_sieve_plus_pan_is_valid_degenerate_case(self):
        rows = [SieveRow(mesh_um=0, weight_g=5.0), SieveRow(mesh_um=250, weight_g=60.0)]
        classes_um, values = sieve_to_distribution(rows)
        assert classes_um == [250.0]
        assert values == [pytest.approx(100.0)]

    def test_pan_only_raises(self):
        rows = [SieveRow(mesh_um=0, weight_g=5.0)]
        with pytest.raises(ValueError, match="at least one real sieve mesh"):
            sieve_to_distribution(rows)

    def test_all_zero_weights_raises(self):
        rows = [SieveRow(mesh_um=0, weight_g=0.0), SieveRow(mesh_um=250, weight_g=0.0)]
        with pytest.raises(ValueError, match="sum to zero"):
            sieve_to_distribution(rows)

    def test_explicit_is_pan_flag_is_honored(self):
        """is_pan=True is authoritative, independent of mesh_um == 0.

        is_pan=True is the authoritative signal — works even without
        relying on mesh_um == 0 (though mesh_um must still be 0 to sort
        first; see the mismatch test below for what happens otherwise).
        """
        rows = [
            SieveRow(mesh_um=0, weight_g=5.0, is_pan=True),
            SieveRow(mesh_um=250, weight_g=60.0),
        ]
        classes_um, _values = sieve_to_distribution(rows)
        assert classes_um == [250.0]

    def test_multiple_is_pan_flags_raises(self):
        rows = [
            SieveRow(mesh_um=0, weight_g=5.0, is_pan=True),
            SieveRow(mesh_um=10, weight_g=1.0, is_pan=True),
            SieveRow(mesh_um=250, weight_g=60.0),
        ]
        with pytest.raises(ValueError, match="more than one"):
            sieve_to_distribution(rows)

    def test_is_pan_flag_on_non_smallest_mesh_raises(self):
        """A pan-flagged row whose mesh_um doesn't sort first is a genuine inconsistency.

        A row flagged is_pan=True but with a nonzero mesh_um that doesn't
        sort first is a genuine inconsistency — must raise, not silently
        treat whichever row happens to sort first as the pan.
        """
        rows = [
            SieveRow(mesh_um=0, weight_g=5.0),  # unflagged, but sorts first
            SieveRow(mesh_um=500, weight_g=1.0, is_pan=True),  # flagged, wrong mesh
            SieveRow(mesh_um=250, weight_g=60.0),
        ]
        with pytest.raises(ValueError, match="must have the smallest mesh_um"):
            sieve_to_distribution(rows)


# ---------------------------------------------------------------------------
# pipette_to_distribution
# ---------------------------------------------------------------------------


class TestPipetteToDistribution:
    """pipette_to_distribution() turns cumulative draws into class percentages."""

    def test_cumulative_draws_become_class_differences(self):
        """Regression for #57: draws are cumulative, not class weights.

        30 % finer than 20 µm, 20 % finer than 6.3 µm and 10 % finer than
        2 µm put 10 % into each class. Reading the values as class weights
        gave 17, 33 and 50 %.
        """
        rows = [
            PipetteRow(finer_pct=30.0, size_um=20),
            PipetteRow(finer_pct=20.0, size_um=6.3),
            PipetteRow(finer_pct=10.0, size_um=2),
        ]
        classes_um, values = pipette_to_distribution(rows)
        assert classes_um == [2.0, 6.3, 20.0]
        assert values == pytest.approx([100 / 3, 100 / 3, 100 / 3], rel=1e-12)

    def test_remainder_above_coarsest_draw_is_left_out(self):
        rows = [PipetteRow(finer_pct=40.0, size_um=31), PipetteRow(finer_pct=10.0, size_um=16)]
        classes_um, values = pipette_to_distribution(rows)
        assert classes_um == [16.0, 31.0]
        assert values == pytest.approx([25.0, 75.0], rel=1e-12)

    def test_raw_mode_matches_direct_stokes_call(self):
        rows = [PipetteRow(finer_pct=10.0, time_s=3600, depth_cm=10, temp_c=20)]
        classes_um, _ = pipette_to_distribution(rows)
        expected = stokes_settling_diameter_um(3600, 10, 20)
        assert classes_um[0] == pytest.approx(expected)

    def test_raw_mode_uses_custom_density(self):
        rows = [PipetteRow(finer_pct=10.0, time_s=3600, depth_cm=10, temp_c=20, density_g_cm3=2.2)]
        classes_um, _ = pipette_to_distribution(rows)
        expected = stokes_settling_diameter_um(3600, 10, 20, particle_density_g_cm3=2.2)
        assert classes_um[0] == pytest.approx(expected)

    def test_mixed_direct_and_raw_rows(self):
        rows = [
            PipetteRow(finer_pct=20.0, size_um=8.0),
            PipetteRow(finer_pct=10.0, time_s=3600, depth_cm=10, temp_c=20),
        ]
        classes_um, _values = pipette_to_distribution(rows)
        assert len(classes_um) == 2
        assert classes_um == sorted(classes_um)

    def test_integrates_with_compute_all(self):
        rows = [
            PipetteRow(finer_pct=40.0, size_um=31),
            PipetteRow(finer_pct=30.0, size_um=16),
            PipetteRow(finer_pct=15.0, size_um=8),
            PipetteRow(finer_pct=5.0, size_um=2),
        ]
        classes_um, values = pipette_to_distribution(rows)
        result = compute_all(classes_um, values)
        assert np.isfinite(result.folk_ward_log.mean)


class TestPipetteRowValidation:
    """pipette_to_distribution() validates diameters and cumulative values."""

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            pipette_to_distribution([])

    def test_neither_diameter_nor_raw_inputs_raises(self):
        rows = [PipetteRow(finer_pct=10.0)]
        with pytest.raises(ValueError, match="size_um, or time_s"):
            pipette_to_distribution(rows)

    def test_both_diameter_and_raw_inputs_raises(self):
        rows = [PipetteRow(finer_pct=10.0, size_um=16, time_s=3600, depth_cm=10, temp_c=20)]
        with pytest.raises(ValueError, match="ambiguous"):
            pipette_to_distribution(rows)

    def test_partial_raw_inputs_raises(self):
        rows = [PipetteRow(finer_pct=10.0, time_s=3600, depth_cm=10)]  # temp_c missing
        with pytest.raises(ValueError, match="size_um, or time_s"):
            pipette_to_distribution(rows)

    def test_duplicate_resolved_diameter_raises(self):
        rows = [
            PipetteRow(finer_pct=10.0, size_um=16),
            PipetteRow(finer_pct=10.0, size_um=16),
        ]
        with pytest.raises(ValueError, match="duplicate"):
            pipette_to_distribution(rows)

    @pytest.mark.parametrize("finer_pct", [-0.1, 100.1])
    def test_finer_pct_outside_0_to_100_raises(self, finer_pct):
        with pytest.raises(ValueError, match="finer_pct must be 0-100"):
            pipette_to_distribution([PipetteRow(finer_pct=finer_pct, size_um=16)])

    def test_finer_pct_rising_towards_finer_diameters_raises(self):
        rows = [PipetteRow(finer_pct=10.0, size_um=20), PipetteRow(finer_pct=15.0, size_um=2)]
        with pytest.raises(ValueError, match=r"got 10.0 at 20.0 µm but 15.0 at 2.0 µm"):
            pipette_to_distribution(rows)

    def test_all_zero_raises(self):
        rows = [PipetteRow(finer_pct=0.0, size_um=20), PipetteRow(finer_pct=0.0, size_um=2)]
        with pytest.raises(ValueError, match="all zero"):
            pipette_to_distribution(rows)


# ---------------------------------------------------------------------------
# combine_sieve_pipette
# ---------------------------------------------------------------------------

# Whole sample 100 g: 12 g in the pan, 30 g on 63 µm, 58 g on 250 µm (the
# open-ended residue on the coarsest sieve).
_SIEVES = [
    SieveRow(mesh_um=0, weight_g=12.0),
    SieveRow(mesh_um=63, weight_g=30.0),
    SieveRow(mesh_um=250, weight_g=58.0),
]


class TestCombineSievePipette:
    """combine_sieve_pipette() splits the pan fraction into the pipette classes."""

    def test_sample_basis_worked_example(self):
        """Regression for #57: the class between the coarsest draw and the finest mesh.

        Of the sample, 12 % is in the pan, 8 % finer than 20 µm and 3 %
        finer than 2 µm: 3 % up to 2 µm, 5 % from 2 to 20 µm and 4 % from
        20 to 63 µm, next to 30 % on the 63 µm sieve. The 58 % residue on
        the coarsest sieve is left out, so the rest is scaled by 100 / 42.
        """
        pipette = [PipetteRow(finer_pct=8.0, size_um=20), PipetteRow(finer_pct=3.0, size_um=2)]
        classes_um, values = combine_sieve_pipette(_SIEVES, pipette)
        assert classes_um == [2.0, 20.0, 63.0, 250.0]
        expected = [v / 42 * 100 for v in (3.0, 5.0, 4.0, 30.0)]
        assert values == pytest.approx(expected, rel=1e-12)

    def test_fines_basis_scales_by_pan_share(self):
        """With "fines", 25 % and 60 % of the 12 % pan are 3 % and 7.2 % of the sample."""
        pipette = [PipetteRow(finer_pct=60.0, size_um=20), PipetteRow(finer_pct=25.0, size_um=2)]
        classes_um, values = combine_sieve_pipette(_SIEVES, pipette, pipette_basis="fines")
        assert classes_um == [2.0, 20.0, 63.0, 250.0]
        expected = [v / 42 * 100 for v in (3.0, 4.2, 4.8, 30.0)]
        assert values == pytest.approx(expected, rel=1e-12)

    def test_fines_basis_at_100_pct_leaves_rest_of_pan_empty(self):
        pipette = [PipetteRow(finer_pct=100.0, size_um=20)]
        _classes_um, values = combine_sieve_pipette(_SIEVES, pipette, pipette_basis="fines")
        assert values[1] == 0.0

    def test_sample_basis_rejects_finer_pct_above_pan_share(self):
        pipette = [PipetteRow(finer_pct=12.5, size_um=20)]
        with pytest.raises(
            ValueError, match=r"\(12.5\) exceeds the pan's share of the sample \(12.0\)"
        ):
            combine_sieve_pipette(_SIEVES, pipette)

    def test_integrates_with_compute_all(self):
        pipette = [PipetteRow(finer_pct=8.0, size_um=20), PipetteRow(finer_pct=3.0, size_um=2)]
        classes_um, values = combine_sieve_pipette(_SIEVES, pipette)
        result = compute_all(classes_um, values)
        assert np.isfinite(result.folk_ward_log.mean)

    def test_overlap_defaults_to_reject(self):
        """overlap_strategy is a methodological choice and defaults to "reject"."""
        pipette = [PipetteRow(finer_pct=11.0, size_um=100), PipetteRow(finer_pct=3.0, size_um=2)]
        with pytest.raises(ValueError, match="overlaps"):
            combine_sieve_pipette(_SIEVES, pipette)

    def test_reject_strategy_error_mentions_truncate_alternative(self):
        pipette = [PipetteRow(finer_pct=11.0, size_um=100)]
        with pytest.raises(ValueError, match="truncate"):
            combine_sieve_pipette(_SIEVES, pipette, overlap_strategy="reject")

    def test_draw_at_finest_mesh_counts_as_overlap(self):
        """A draw at exactly the finest mesh would give that class bound twice."""
        pipette = [PipetteRow(finer_pct=12.0, size_um=63), PipetteRow(finer_pct=3.0, size_um=2)]
        with pytest.raises(ValueError, match="overlaps"):
            combine_sieve_pipette(_SIEVES, pipette)

    def test_truncate_drops_overlapping_draws_without_moving_material(self):
        """The dropped draw's material is already in the next finer draw's finer_pct."""
        kept = [PipetteRow(finer_pct=8.0, size_um=20), PipetteRow(finer_pct=3.0, size_um=2)]
        overlapping = [*kept, PipetteRow(finer_pct=11.0, size_um=100)]
        expected = combine_sieve_pipette(_SIEVES, kept)
        result = combine_sieve_pipette(_SIEVES, overlapping, overlap_strategy="truncate")
        assert result == expected

    def test_total_overlap_with_truncate_still_raises(self):
        pipette = [PipetteRow(finer_pct=11.0, size_um=100), PipetteRow(finer_pct=12.0, size_um=200)]
        with pytest.raises(ValueError, match="nothing left to combine"):
            combine_sieve_pipette(_SIEVES, pipette, overlap_strategy="truncate")

    def test_empty_sieve_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            combine_sieve_pipette([], [PipetteRow(finer_pct=1.0, size_um=16)])

    def test_empty_pipette_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            combine_sieve_pipette(_SIEVES, [])

    def test_zero_combined_total_raises(self):
        """An empty pan and empty sieve classes leave nothing once the oversize is dropped."""
        sieves = [
            SieveRow(mesh_um=0, weight_g=0.0),
            SieveRow(mesh_um=63, weight_g=0.0),
            SieveRow(mesh_um=250, weight_g=5.0),
        ]
        with pytest.raises(ValueError, match="sum to zero"):
            combine_sieve_pipette(sieves, [PipetteRow(finer_pct=0.0, size_um=20)])


# ---------------------------------------------------------------------------
# read_sieve_pipette_csv / write_sieve_pipette_csv
# ---------------------------------------------------------------------------


class TestReadSievePipetteCsv:
    """read_sieve_pipette_csv() parses sieve/pipette/combined samples grouped by group_id."""

    def test_crlf_file_reads_like_lf(self, tmp_path):
        """Files written before #65 have CRLF line endings."""
        lines = [
            _HEADER,
            "S1,sieve,0,5.0,,,,,,",
            "S1,sieve,250,60.0,,,,,,",
            "S1,pipette,,,3.0,16,,,,",
        ]
        lf, crlf = tmp_path / "lf.csv", tmp_path / "crlf.csv"
        lf.write_bytes("\n".join(lines).encode() + b"\n")
        crlf.write_bytes("\r\n".join(lines).encode() + b"\r\n")
        assert read_sieve_pipette_csv(crlf)[0].values == read_sieve_pipette_csv(lf)[0].values

    def test_short_rows_read_like_rows_with_all_commas(self, tmp_path):
        """Regression for #108: rows shorter than the header raised AttributeError."""
        full, short = tmp_path / "full.csv", tmp_path / "short.csv"
        full.write_text(
            f"{_HEADER}\nS1,sieve,63,30.0,,,,,,\nS1,sieve,0,12.0,,,,,,\nS1,pipette,,,8.0,20,,,,\n",
            encoding="utf-8",
        )
        short.write_text(
            f"{_HEADER}\nS1,sieve,63,30.0\nS1,sieve,0,12.0\nS1,pipette,,,8.0,20\n",
            encoding="utf-8",
        )
        expected = read_sieve_pipette_csv(full)[0]
        record = read_sieve_pipette_csv(short)[0]
        assert record.method == "combined"
        assert record.classes_um == expected.classes_um
        assert record.values == expected.values

    def test_sieve_only_sample(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,5.0,,,,,,\n"
            "S1,sieve,250,60.0,,,,,,\n"
            "S1,sieve,500,25.0,,,,,,\n"
        )
        path = _write_temp_csv(content)
        records = read_sieve_pipette_csv(path)
        assert len(records) == 1
        rec = records[0]
        assert isinstance(rec, SievePipetteRecord)
        assert rec.method == "sieve"
        assert rec.group_id == "S1"
        assert rec.classes_um == [250.0, 500.0]
        assert sum(rec.values) == pytest.approx(100.0)
        assert rec.values[0] / rec.values[1] == pytest.approx(5.0 / 60.0)

    def test_pipette_only_sample(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,pipette,,,10.0,16,,,,\n"
            "S1,pipette,,,40.0,31,,,,\n"
        )
        path = _write_temp_csv(content)
        records = read_sieve_pipette_csv(path)
        assert records[0].method == "pipette"
        assert records[0].classes_um == [16.0, 31.0]

    def test_combined_sample(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,5.0,,,,,,\n"
            "S1,sieve,250,60.0,,,,,,\n"
            "S1,pipette,,,2.0,16,,,,\n"
            "S1,pipette,,,5.0,31,,,,\n"
        )
        path = _write_temp_csv(content)
        records = read_sieve_pipette_csv(path)
        assert records[0].method == "combined"
        assert records[0].classes_um == [16.0, 31.0, 250.0]

    def test_pipette_basis_is_passed_on(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,12.0,,,,,,\n"
            "S1,sieve,63,30.0,,,,,,\n"
            "S1,sieve,250,58.0,,,,,,\n"
            "S1,pipette,,,60.0,20,,,,\n"
            "S1,pipette,,,25.0,2,,,,\n"
        )
        path = _write_temp_csv(content)
        (record,) = read_sieve_pipette_csv(path, pipette_basis="fines")
        expected = [v / 42 * 100 for v in (3.0, 4.2, 4.8, 30.0)]
        assert record.values == pytest.approx(expected, rel=1e-12)

    def test_raw_stokes_pipette_row(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,pipette,,,10.0,,28800,10,20,2.65\n"
        )
        path = _write_temp_csv(content)
        records = read_sieve_pipette_csv(path)
        assert records[0].classes_um[0] == pytest.approx(
            stokes_settling_diameter_um(28800, 10, 20, 2.65)
        )

    def test_multiple_samples_grouped_by_group_id(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,5.0,,,,,,\n"
            "S1,sieve,250,60.0,,,,,,\n"
            "S2,sieve,0,3.0,,,,,,\n"
            "S2,sieve,500,40.0,,,,,,\n"
        )
        path = _write_temp_csv(content)
        records = read_sieve_pipette_csv(path)
        assert {r.group_id for r in records} == {"S1", "S2"}

    def test_oversize_weight_recorded_in_extra_meta(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,5.0,,,,,,\n"
            "S1,sieve,250,60.0,,,,,,\n"
            "S1,sieve,2000,3.0,,,,,,\n"
        )
        path = _write_temp_csv(content)
        records = read_sieve_pipette_csv(path)
        assert records[0].extra_meta["oversize_excluded_weight_g"] == "3.0"

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            read_sieve_pipette_csv("does_not_exist.csv")

    def test_header_only_file_raises(self):
        header = f"{_HEADER}\n"
        path = _write_temp_csv(header)
        with pytest.raises(ValueError, match="No data rows"):
            read_sieve_pipette_csv(path)

    def test_completely_empty_file_raises(self):
        path = _write_temp_csv("")
        with pytest.raises(ValueError, match="No header row"):
            read_sieve_pipette_csv(path)

    def test_zero_weight_oversize_is_not_recorded_in_extra_meta(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,5.0,,,,,,\n"
            "S1,sieve,250,60.0,,,,,,\n"
            "S1,sieve,1000,0.0,,,,,,\n"
        )
        path = _write_temp_csv(content)
        records = read_sieve_pipette_csv(path)
        assert "oversize_excluded_weight_g" not in records[0].extra_meta


class TestBuildRecordDefensive:
    """Missing rows and malformed CSV input raise ValueError."""

    def test_no_sieve_or_pipette_rows_raises(self):
        with pytest.raises(ValueError, match="no sieve or pipette rows"):
            resolve_sieve_pipette_distribution(
                [], [], no_data_message="group 'S1' has no sieve or pipette rows."
            )

    def test_missing_required_column_raises(self):
        path = _write_temp_csv("type,mesh_um,weight_g\nsieve,0,5.0\n")
        with pytest.raises(ValueError, match="missing required column"):
            read_sieve_pipette_csv(path)

    def test_unknown_type_raises(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,laser,0,5.0,,,,,\n"
        )
        path = _write_temp_csv(content)
        with pytest.raises(ValueError, match="unknown type"):
            read_sieve_pipette_csv(path)

    def test_missing_weight_raises(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,,,,,,,\n"
        )
        path = _write_temp_csv(content)
        with pytest.raises(ValueError, match="weight_g"):
            read_sieve_pipette_csv(path)

    def test_decimal_comma_in_mesh_raises(self):
        """A comma-decimal cell names its column and row instead of failing raw in float()."""
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,5.0,,,,,,\n"
            'S1,sieve,"63,5",8.5,,,,,,\n'
        )
        path = _write_temp_csv(content)
        with pytest.raises(ValueError, match=r"row 3: mesh_um must be a number; got '63,5'"):
            read_sieve_pipette_csv(path)

    def test_non_numeric_size_um_raises(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,pipette,,,10.0,abc,,,,\n"
        )
        path = _write_temp_csv(content)
        with pytest.raises(ValueError, match=r"row 2: size_um must be a number; got 'abc'"):
            read_sieve_pipette_csv(path)

    def test_header_without_finer_pct_raises(self):
        """A file in the old format, with pipette weights, fails at the header check."""
        content = (
            "group_id,type,mesh_um,weight_g,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,pipette,,1.8,16,,,,\n"
        )
        path = _write_temp_csv(content)
        with pytest.raises(ValueError, match=r"missing required column.*finer_pct"):
            read_sieve_pipette_csv(path)

    def test_pipette_row_with_weight_raises(self):
        content = f"{_HEADER}\nS1,pipette,,1.8,,16,,,,\n"
        with pytest.raises(ValueError, match="row 2: pipette rows take finer_pct, not weight_g"):
            read_sieve_pipette_csv(_write_temp_csv(content))

    def test_sieve_row_with_finer_pct_raises(self):
        content = f"{_HEADER}\nS1,sieve,0,5.0,3.0,,,,,\n"
        with pytest.raises(ValueError, match="row 2: sieve rows take weight_g, not finer_pct"):
            read_sieve_pipette_csv(_write_temp_csv(content))

    def test_missing_finer_pct_raises(self):
        content = f"{_HEADER}\nS1,pipette,,,,16,,,,\n"
        with pytest.raises(ValueError, match="row 2: finer_pct is required"):
            read_sieve_pipette_csv(_write_temp_csv(content))

    def test_finer_pct_out_of_range_names_row(self):
        content = f"{_HEADER}\nS1,pipette,,,120,16,,,,\n"
        with pytest.raises(ValueError, match=r"row 2: finer_pct must be 0-100; got 120\.0"):
            read_sieve_pipette_csv(_write_temp_csv(content))

    def test_negative_weight_raises(self):
        content = (
            "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n"
            "S1,sieve,0,-5.0,,,,,,\n"
        )
        path = _write_temp_csv(content)
        with pytest.raises(ValueError, match="weight_g must not be negative"):
            read_sieve_pipette_csv(path)


class TestWriteSievePipetteCsvRoundTrip:
    """write_sieve_pipette_csv()/read_sieve_pipette_csv() round-trip sieve+pipette rows."""

    def test_round_trip_sieve_and_pipette(self):
        sieve_rows = [
            SieveRow(mesh_um=0, weight_g=5.0),
            SieveRow(mesh_um=250, weight_g=60.0),
        ]
        pipette_rows = [PipetteRow(finer_pct=3.0, size_um=16.0)]

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            out_path = Path(tmp.name)
        write_sieve_pipette_csv(out_path, sieve_rows, pipette_rows, group_id="S1")

        records = read_sieve_pipette_csv(out_path)
        assert len(records) == 1
        assert records[0].method == "combined"
        assert records[0].group_id == "S1"
        assert records[0].sieve_rows[0].weight_g == 5.0
        assert records[0].pipette_rows[0].finer_pct == 3.0

    def test_writes_lf_line_endings(self, tmp_path):
        """Regression for #65: csv.DictWriter defaulted to CRLF."""
        path = tmp_path / "out.csv"
        write_sieve_pipette_csv(path, [SieveRow(mesh_um=0, weight_g=5.0)], [], group_id="S1")
        assert b"\r" not in path.read_bytes()


class TestSievePipetteRecordDuckTyping:
    """SievePipetteRecord exposes the same path/group_id/concentration attributes as LSRecord."""

    def test_has_path_group_id_concentration(self):
        rec = SievePipetteRecord(
            path=Path("sample::S1"), classes_um=[250.0], values=[100.0], group_id="S1"
        )
        assert rec.path == Path("sample::S1")
        assert rec.group_id == "S1"
        assert rec.concentration is None


class TestWriteSievePipetteTemplate:
    """write_sieve_pipette_template() writes an empty sheet the reader accepts once filled in."""

    @staticmethod
    def _fill(path: Path, weights: dict[float, float], finer: list[float]) -> None:
        """Fill in a written template as a lab would: sieve weights and pipette values."""
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames
            rows = list(reader)
        draws = iter(finer)
        for row in rows:
            if row["type"] == "sieve":
                row["weight_g"] = str(weights[float(row["mesh_um"])])
            else:
                row["finer_pct"] = str(next(draws))
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def test_layout_of_one_block(self, tmp_path):
        path = tmp_path / "template.csv"
        write_sieve_pipette_template(path, ["S1"], [63, 250, 125], [2, 20])
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert [(r["type"], r["mesh_um"], r["size_um"]) for r in rows] == [
            ("sieve", "250", ""),
            ("sieve", "125", ""),
            ("sieve", "63", ""),
            ("sieve", "0", ""),
            ("pipette", "", "20"),
            ("pipette", "", "2"),
        ]
        assert all(r["weight_g"] == "" and r["finer_pct"] == "" for r in rows)

    def test_writes_lf_line_endings(self, tmp_path):
        """Regression for #65: csv.DictWriter defaulted to CRLF."""
        path = tmp_path / "template.csv"
        write_sieve_pipette_template(path, ["S1"], [63], [2])
        assert b"\r" not in path.read_bytes()

    def test_filled_template_reads_back(self, tmp_path):
        path = tmp_path / "template.csv"
        write_sieve_pipette_template(path, ["S1", "S2"], [250, 63], [20, 2])
        self._fill(path, {250.0: 58.0, 63.0: 30.0, 0.0: 12.0}, [8.0, 3.0, 8.0, 3.0])
        records = read_sieve_pipette_csv(path)
        assert [r.group_id for r in records] == ["S1", "S2"]
        assert records[0].method == "combined"
        assert records[0].classes_um == [2.0, 20.0, 63.0, 250.0]
        expected = [v / 42 * 100 for v in (3.0, 5.0, 4.0, 30.0)]
        assert records[0].values == pytest.approx(expected, rel=1e-12)

    def test_settling_times_round_trip_to_the_diameters(self, tmp_path):
        path = tmp_path / "template.csv"
        write_sieve_pipette_template(path, ["S1"], [63], [20, 2], depth_cm=10, temp_c=20)
        with path.open(newline="", encoding="utf-8") as fh:
            pipette = [r for r in csv.DictReader(fh) if r["type"] == "pipette"]
        assert all(r["size_um"] == "" and r["density_g_cm3"] == "2.65" for r in pipette)
        self._fill(path, {63.0: 50.0, 0.0: 50.0}, [30.0, 10.0])
        (record,) = read_sieve_pipette_csv(path)
        assert record.classes_um == pytest.approx([2.0, 20.0, 63.0], rel=1e-9)

    def test_existing_file_is_not_overwritten(self, tmp_path):
        path = tmp_path / "template.csv"
        path.write_text("filled in\n", encoding="utf-8")
        with pytest.raises(FileExistsError):
            write_sieve_pipette_template(path, ["S1"], [63], [2])
        assert path.read_text(encoding="utf-8") == "filled in\n"

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"group_ids": []}, "group_ids must not be empty"),
            ({"group_ids": ["S1", "S1"]}, "group_ids holds duplicates"),
            ({"meshes_um": []}, "meshes_um must not be empty"),
            ({"meshes_um": [63, 63]}, "meshes_um holds duplicate"),
            ({"meshes_um": [63, 0]}, "meshes_um must be positive"),
            ({"pipette_diameters_um": [-2]}, "pipette_diameters_um must be positive"),
            ({"depth_cm": 10}, "depth_cm and temp_c must be given together"),
            ({"temp_c": 20}, "depth_cm and temp_c must be given together"),
            ({"density_g_cm3": 2.6}, "density_g_cm3 needs depth_cm and temp_c"),
        ],
    )
    def test_invalid_arguments_raise(self, tmp_path, kwargs, match):
        args = {"group_ids": ["S1"], "meshes_um": [63], "pipette_diameters_um": [2], **kwargs}
        with pytest.raises(ValueError, match=match):
            write_sieve_pipette_template(tmp_path / "template.csv", **args)
        assert not (tmp_path / "template.csv").exists()

    def test_single_string_as_group_ids_raises(self, tmp_path):
        with pytest.raises(TypeError, match="not one string"):
            write_sieve_pipette_template(tmp_path / "t.csv", "S1", [63], [2])
