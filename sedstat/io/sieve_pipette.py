"""Reader/writer for sieve and pipette grain-size lab data.

This module defines a SedStat CSV template for it and converts sieve
weights / pipette draws into the ``(classes_um, values)`` shape
``sedstat.core.statistics.compute_all`` expects — the same shape
``LSRecord`` already provides for laser-diffraction data.

Sieve analysis
---------------
A stack of sieves (coarsest on top, pan at the bottom) is shaken; material
retained on a given mesh passed the next-coarser mesh above it but not
that mesh itself, so its true size range is ``(mesh, next-coarser-mesh]``.
Converting a sieve stack to the upper-bounds-only form ``compute_all`` accepts
therefore requires shifting each weight by one position relative to its
mesh size; see :func:`sieve_to_distribution`.

Pipette analysis
-----------------
A settling column is sampled at known times/depths. By Stokes' law, a draw
holds only particles finer than an equivalent diameter, so each draw gives a
cumulative value: the percentage of material finer than that diameter
(``finer_pct``). Class percentages are the differences between consecutive
draws; see :func:`pipette_to_distribution`.

Two ways to supply the equivalent diameter are supported per row: directly
(a lab that already worked it out from a published settling-time table), or
as raw time/depth/temperature/particle-density, from which
:func:`sedstat.core.stokes.stokes_settling_diameter_um` computes it.

What ``finer_pct`` refers to is set by ``pipette_basis``: ``"sample"`` when
each draw was converted to percent of the whole sample, ``"fines"`` when it
was converted to percent of the material that passed the finest sieve. See
:func:`combine_sieve_pipette`.

CSV template
------------
One file may hold multiple samples, grouped by ``group_id``::

    group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3
    S1,sieve,0,12.0,,,,,,      <- pan (mesh_um=0 or blank)
    S1,sieve,63,30.0,,,,,,
    S1,sieve,250,58.0,,,,,,
    S1,pipette,,,8.0,20,,,,
    S1,pipette,,,3.0,,28800,10,20,2.65

``type`` is ``sieve`` or ``pipette`` (case-insensitive). Sieve rows use
``mesh_um``/``weight_g`` only. Pipette rows use ``finer_pct`` plus *either*
``size_um`` (direct-diameter mode) *or* ``time_s``+``depth_cm``+``temp_c``
(raw-Stokes mode, ``density_g_cm3`` optional, defaults to 2.65). A row
with the other type's value column filled is rejected.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Literal

from sedstat.core.stokes import stokes_settling_diameter_um, stokes_settling_time_s

_DEFAULT_PARTICLE_DENSITY_G_CM3 = 2.65

_CSV_FIELDNAMES = [
    "group_id",
    "type",
    "mesh_um",
    "weight_g",
    "finer_pct",
    "size_um",
    "time_s",
    "depth_cm",
    "temp_c",
    "density_g_cm3",
]


@dataclass
class SieveRow:
    """One weighed sieve fraction.

    ``is_pan`` is the authoritative pan marker — set it explicitly rather
    than relying on ``mesh_um == 0``. The pan's ``mesh_um`` is 0 by
    convention, needed so it sorts first, but callers that *compute*
    ``mesh_um`` should not rely on hitting exactly 0.0.
    ``sieve_to_distribution`` accepts either signal.
    """

    mesh_um: float
    weight_g: float
    group_id: str | None = None
    is_pan: bool = False


@dataclass
class PipetteRow:
    """One pipette draw.

    ``finer_pct`` is the percentage of material finer than the draw's
    equivalent diameter. Exactly one of (``size_um``) or (``time_s``,
    ``depth_cm``, ``temp_c``) must be provided — see
    :func:`pipette_to_distribution`.
    """

    finer_pct: float
    group_id: str | None = None
    size_um: float | None = None
    time_s: float | None = None
    depth_cm: float | None = None
    temp_c: float | None = None
    density_g_cm3: float | None = None


@dataclass
class SievePipetteRecord:
    """Converted sieve/pipette sample, ready for ``compute_all()``.

    ``path``, ``group_id``, and ``concentration`` exist so this record can
    be used anywhere an ``LSRecord`` is used without subclassing it.
    """

    path: Path
    classes_um: list[float]
    values: list[float]
    concentration: float | None = None
    group_id: str | None = None
    method: Literal["sieve", "pipette", "combined"] = "sieve"
    density_g_cm3: float | None = None
    sieve_rows: list[SieveRow] = field(default_factory=list[SieveRow])
    pipette_rows: list[PipetteRow] = field(default_factory=list[PipetteRow])
    extra_meta: dict[str, str] = field(default_factory=dict[str, str])


def _normalize_to_100(values: list[float], context: str) -> list[float]:
    total = sum(values)
    if total == 0:
        raise ValueError(f"{context} weights sum to zero.")
    return [v / total * 100.0 for v in values]


def _validate_sieve_pan(rows: list[SieveRow], sorted_rows: list[SieveRow]) -> None:
    """Raise if the pan-row invariants aren't satisfied.

    The pan row must sort first (mesh_um=0) because sieve_to_distribution's
    shift is purely positional, so a row flagged as the pan that does not
    sort first is an input inconsistency, not something to work around.
    """
    flagged_pan_rows = [r for r in rows if r.is_pan]
    if len(flagged_pan_rows) > 1:
        raise ValueError("more than one sieve row is marked is_pan=True.")

    first = sorted_rows[0]
    if flagged_pan_rows and flagged_pan_rows[0] is not first:
        raise ValueError(
            "the row marked is_pan=True must have the smallest mesh_um "
            "(mesh_um=0 by convention) so it sorts first; got "
            f"mesh_um={flagged_pan_rows[0].mesh_um}, but "
            f"mesh_um={first.mesh_um} sorts first."
        )
    if not (first.is_pan or first.mesh_um == 0):
        raise ValueError(
            "sieve rows must include a pan fraction (mesh_um=0) to close "
            "the distribution at the fine end."
        )


def sieve_to_distribution(rows: list[SieveRow]) -> tuple[list[float], list[float]]:
    """Convert weighed sieve fractions to ``(classes_um, values)``.

    Requires exactly one pan row (``is_pan=True``, or ``mesh_um == 0``). The
    coarsest sieve's own retained weight represents an open-ended ``>mesh``
    oversize tail with no home in a closed distribution and is excluded —
    call sites can recover it from the input rows if needed.

    Returns:
        ``(classes_um, values)`` — ``values`` are normalized to sum to 100
        (percent of the fitted, oversize-excluded distribution), matching
        the convention every other reader in this package already uses.

    Raises:
        ValueError: If *rows* is empty, holds duplicate mesh sizes, has no
            pan row or more than one, carries only the pan, or weighs zero.
    """
    if not rows:
        raise ValueError("sieve rows must not be empty.")

    sorted_rows = sorted(rows, key=lambda r: r.mesh_um)

    mesh_values = [r.mesh_um for r in sorted_rows]
    if len(set(mesh_values)) != len(mesh_values):
        raise ValueError("duplicate mesh_um values in sieve rows.")

    _validate_sieve_pan(rows, sorted_rows)

    if len(sorted_rows) < 2:
        raise ValueError(
            "sieve rows must include at least one real sieve mesh in addition to the pan."
        )

    classes_um = [r.mesh_um for r in sorted_rows[1:]]
    values = _normalize_to_100([r.weight_g for r in sorted_rows[:-1]], "sieve")
    return classes_um, values


def _resolve_pipette_diameter(row: PipetteRow) -> float:
    """Resolve one pipette row's equivalent diameter (µm), direct or Stokes."""
    has_raw = row.time_s is not None and row.depth_cm is not None and row.temp_c is not None

    if row.size_um is not None:
        if has_raw:
            raise ValueError(
                "pipette row has both size_um and raw Stokes inputs "
                "(time_s/depth_cm/temp_c) — ambiguous, provide only one."
            )
        return row.size_um

    if row.time_s is None or row.depth_cm is None or row.temp_c is None:
        raise ValueError("pipette row needs either size_um, or time_s+depth_cm+temp_c.")

    return stokes_settling_diameter_um(
        row.time_s,
        row.depth_cm,
        row.temp_c,
        row.density_g_cm3 or _DEFAULT_PARTICLE_DENSITY_G_CM3,
    )


def _cumulative_draws(rows: list[PipetteRow]) -> list[tuple[float, float]]:
    """Resolve each draw to ``(diameter_um, finer_pct)``, sorted by diameter."""
    if not rows:
        raise ValueError("pipette rows must not be empty.")

    draws = sorted(
        ((_resolve_pipette_diameter(row), row.finer_pct) for row in rows),
        key=lambda draw: draw[0],
    )
    diameters = [d for d, _ in draws]
    if len(set(diameters)) != len(diameters):
        raise ValueError("duplicate resolved diameters in pipette rows.")
    for d, finer in draws:
        if not 0.0 <= finer <= 100.0:
            raise ValueError(f"pipette draw at {d} µm: finer_pct must be 0-100; got {finer}.")
    for (d_fine, finer_fine), (d_coarse, finer_coarse) in pairwise(draws):
        if finer_fine > finer_coarse:
            raise ValueError(
                f"pipette finer_pct must not rise towards finer diameters; got "
                f"{finer_coarse} at {d_coarse} µm but {finer_fine} at {d_fine} µm."
            )
    return draws


def _class_percentages(draws: list[tuple[float, float]]) -> list[float]:
    """Differences between consecutive cumulative draws, finest class first."""
    finer = [f for _, f in draws]
    return [finer[0], *(coarse - fine for fine, coarse in pairwise(finer))]


def pipette_to_distribution(rows: list[PipetteRow]) -> tuple[list[float], list[float]]:
    """Convert pipette draws to ``(classes_um, values)``.

    Each row's equivalent diameter is resolved directly (``size_um``) or
    computed via Stokes' law from ``time_s``/``depth_cm``/``temp_c``
    (``density_g_cm3`` defaults to 2.65 if not given in raw mode). Each
    class holds the difference between its draw and the next finer one; the
    finest class holds everything finer than the finest diameter. The
    remainder above the coarsest diameter (100 minus its ``finer_pct``) has
    no upper bound and is left out, like the residue on the coarsest sieve
    in :func:`sieve_to_distribution`.

    Returns:
        ``(classes_um, values)`` sorted ascending by resolved diameter;
        ``values`` are normalized to sum to 100 (percent), matching the
        convention every other reader in this package uses.

    Raises:
        ValueError: If *rows* is empty, a row's diameter inputs are missing
            or ambiguous, two rows resolve to the same diameter, a
            ``finer_pct`` lies outside 0-100 or rises towards finer
            diameters, or every ``finer_pct`` is zero.
    """
    draws = _cumulative_draws(rows)
    values = _class_percentages(draws)
    total = sum(values)
    if total == 0:
        raise ValueError("pipette finer_pct values are all zero.")
    return [d for d, _ in draws], [v / total * 100.0 for v in values]


def _drop_overlap(
    draws: list[tuple[float, float]],
    finest_mesh_um: float,
    overlap_strategy: Literal["truncate", "reject"],
) -> list[tuple[float, float]]:
    """Apply *overlap_strategy* to draws at or above the finest mesh."""
    if draws[-1][0] < finest_mesh_um:
        return draws
    if overlap_strategy == "reject":
        raise ValueError(
            f"pipette diameter range (up to {draws[-1][0]} µm) overlaps the "
            f"sieve range (finest mesh {finest_mesh_um} µm) — cannot combine "
            'without double-counting. Pass overlap_strategy="truncate" to '
            "drop the overlapping draws instead of rejecting."
        )
    kept = [draw for draw in draws if draw[0] < finest_mesh_um]
    if not kept:
        raise ValueError(
            f"every pipette diameter reaches the sieve stack's finest mesh "
            f"({finest_mesh_um} µm) — nothing left to combine."
        )
    return kept


def _split_pan(
    draws: list[tuple[float, float]],
    pan_pct: float,
    pipette_basis: Literal["sample", "fines"],
) -> list[float]:
    """Percent of the sample in each pipette class and in the rest of the pan."""
    coarsest_finer = draws[-1][1]
    if pipette_basis == "fines":
        scale = pan_pct / 100.0
        return [v * scale for v in [*_class_percentages(draws), 100.0 - coarsest_finer]]
    if coarsest_finer > pan_pct:
        raise ValueError(
            f"pipette finer_pct at {draws[-1][0]} µm ({coarsest_finer}) exceeds "
            f"the pan's share of the sample ({pan_pct})."
        )
    return [*_class_percentages(draws), pan_pct - coarsest_finer]


def combine_sieve_pipette(
    sieve_rows: list[SieveRow],
    pipette_rows: list[PipetteRow],
    *,
    pipette_basis: Literal["sample", "fines"] = "sample",
    overlap_strategy: Literal["truncate", "reject"] = "reject",
) -> tuple[list[float], list[float]]:
    """Split a sieve stack's pan fraction into the classes of its pipette draws.

    The pan holds everything finer than the finest mesh. The pipette draws
    divide it into classes up to each draw's diameter, and the class between
    the coarsest draw and the finest mesh holds the rest of the pan.

    ``pipette_basis`` says what ``finer_pct`` refers to, a methodological
    choice that depends on how the lab converted its draws:

    - ``"sample"`` (default): percent of the whole sample, that is the
      total weight of all sieve rows including the residue on the coarsest
      sieve. ``finer_pct`` at the coarsest draw must not exceed the pan's
      share of that total.
    - ``"fines"``: percent of the material that passed the finest sieve.
      The draws are scaled by the pan's share of the sample.

    A draw at or above the finest mesh would count material the sieves
    already measured. ``overlap_strategy`` decides what happens then:

    - ``"reject"`` (default): raise, so the caller cleans up the raw data.
    - ``"truncate"``: drop those draws. Their material is already part of
      the next finer draw's ``finer_pct``, so nothing is moved.

    As in :func:`sieve_to_distribution`, the residue on the coarsest sieve
    has no upper bound and is left out of the distribution.

    Returns:
        ``(classes_um, values)``, ``values`` renormalized to sum to 100.

    Raises:
        ValueError: If either row list is empty or fails the checks of
            :func:`sieve_to_distribution` or :func:`pipette_to_distribution`,
            a draw overlaps the sieves under ``overlap_strategy="reject"``,
            truncation leaves no draw, ``finer_pct`` exceeds the pan share
            under ``pipette_basis="sample"``, or the combined distribution
            sums to zero.
    """
    if not sieve_rows or not pipette_rows:
        raise ValueError("both sieve and pipette rows must be non-empty.")

    sieve_classes_um, _ = sieve_to_distribution(sieve_rows)
    sorted_sieve = sorted(sieve_rows, key=lambda r: r.mesh_um)
    sample_weight = sum(r.weight_g for r in sorted_sieve)
    pan_pct = sorted_sieve[0].weight_g / sample_weight * 100.0
    finest_mesh_um = sieve_classes_um[0]

    draws = _drop_overlap(_cumulative_draws(pipette_rows), finest_mesh_um, overlap_strategy)
    pan_values = _split_pan(draws, pan_pct, pipette_basis)
    sieve_values = [r.weight_g / sample_weight * 100.0 for r in sorted_sieve[1:-1]]
    classes_um = [*(d for d, _ in draws), *sieve_classes_um]
    values = [*pan_values, *sieve_values]

    total = sum(values)
    if total == 0:
        raise ValueError("combined values sum to zero.")
    return classes_um, [v / total * 100.0 for v in values]


def _parse_float(text: str, column: str, line_no: int) -> float | None:
    """Parse one optional numeric CSV cell; a blank cell means "not given"."""
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"row {line_no}: {column} must be a number; got {text!r}.") from None


def _parse_weight(text: str, line_no: int) -> float:
    weight_g = _parse_float(text, "weight_g", line_no)
    if weight_g is None:
        raise ValueError(f"row {line_no}: weight_g is required.")
    if weight_g < 0:
        raise ValueError(f"row {line_no}: weight_g must not be negative; got {weight_g}.")
    return weight_g


def _parse_finer_pct(text: str, line_no: int) -> float:
    finer_pct = _parse_float(text, "finer_pct", line_no)
    if finer_pct is None:
        raise ValueError(f"row {line_no}: finer_pct is required.")
    if not 0.0 <= finer_pct <= 100.0:
        raise ValueError(f"row {line_no}: finer_pct must be 0-100; got {finer_pct}.")
    return finer_pct


def _reject_cell(d: dict[str, str], column: str, row_type: str, line_no: int) -> None:
    if d.get(column, "").strip():
        expected = "weight_g" if row_type == "sieve" else "finer_pct"
        raise ValueError(f"row {line_no}: {row_type} rows take {expected}, not {column}.")


def _row_from_csv_dict(d: dict[str, str], line_no: int) -> SieveRow | PipetteRow:
    row_type = d.get("type", "").strip().lower()
    group_id = d.get("group_id", "").strip() or None

    if row_type == "sieve":
        _reject_cell(d, "finer_pct", row_type, line_no)
        mesh_um = _parse_float(d.get("mesh_um", ""), "mesh_um", line_no) or 0.0
        return SieveRow(
            mesh_um=mesh_um,
            weight_g=_parse_weight(d.get("weight_g", ""), line_no),
            group_id=group_id,
            is_pan=(mesh_um == 0.0),
        )
    if row_type == "pipette":
        _reject_cell(d, "weight_g", row_type, line_no)
        return PipetteRow(
            finer_pct=_parse_finer_pct(d.get("finer_pct", ""), line_no),
            group_id=group_id,
            size_um=_parse_float(d.get("size_um", ""), "size_um", line_no),
            time_s=_parse_float(d.get("time_s", ""), "time_s", line_no),
            depth_cm=_parse_float(d.get("depth_cm", ""), "depth_cm", line_no),
            temp_c=_parse_float(d.get("temp_c", ""), "temp_c", line_no),
            density_g_cm3=_parse_float(d.get("density_g_cm3", ""), "density_g_cm3", line_no),
        )
    raise ValueError(
        f"row {line_no}: unknown type {d.get('type')!r}; expected 'sieve' or 'pipette'."
    )


def _validate_csv_header(fieldnames: Sequence[str] | None, path: Path) -> None:
    if fieldnames is None:
        raise ValueError(f"No header row found in {path.name}.")
    missing = [c for c in ("group_id", "type", "weight_g", "finer_pct") if c not in fieldnames]
    if missing:
        raise ValueError(f"{path.name} is missing required column(s): {', '.join(missing)}.")


def _read_rows_by_group(
    reader: csv.DictReader,
) -> dict[str, list[SieveRow | PipetteRow]]:
    rows_by_group: dict[str, list[SieveRow | PipetteRow]] = defaultdict(list)
    for line_no, raw_row in enumerate(reader, start=2):
        row = _row_from_csv_dict(raw_row, line_no)
        rows_by_group[row.group_id or f"sample_{line_no}"].append(row)
    return rows_by_group


def read_sieve_pipette_csv(
    path: str | Path,
    *,
    pipette_basis: Literal["sample", "fines"] = "sample",
    overlap_strategy: Literal["truncate", "reject"] = "reject",
) -> list[SievePipetteRecord]:
    """Read a SedStat sieve/pipette CSV template into one record per sample.

    Rows are grouped by ``group_id`` (first-seen order). A group with only
    sieve rows becomes ``method="sieve"``; only pipette rows becomes
    ``method="pipette"``; both present are combined via
    :func:`combine_sieve_pipette` into ``method="combined"``, using
    *pipette_basis* and *overlap_strategy* for every group in this file (a
    single choice per import call, not per group).

    Raises:
        FileNotFoundError: If the path is not an existing file.
        ValueError: If the file is empty, missing required columns, or a row
            fails validation (see the module docstring for the schema).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        _validate_csv_header(reader.fieldnames, path)
        rows_by_group = _read_rows_by_group(reader)

    if not rows_by_group:
        raise ValueError(f"No data rows found in {path.name}.")

    records: list[SievePipetteRecord] = []
    for group_id, rows in rows_by_group.items():
        sieve_rows = [r for r in rows if isinstance(r, SieveRow)]
        pipette_rows = [r for r in rows if isinstance(r, PipetteRow)]
        records.append(
            _build_record(path, group_id, sieve_rows, pipette_rows, pipette_basis, overlap_strategy)
        )
    return records


def resolve_sieve_pipette_distribution(
    sieve_rows: list[SieveRow],
    pipette_rows: list[PipetteRow],
    *,
    no_data_message: str,
    pipette_basis: Literal["sample", "fines"] = "sample",
    overlap_strategy: Literal["truncate", "reject"] = "reject",
) -> tuple[list[float], list[float], Literal["sieve", "pipette", "combined"]]:
    """Pick sieve/pipette/combined and build the ``(classes_um, values)`` pair.

    Used by the CSV import (``_build_record``) and open to callers that
    collect rows another way; *no_data_message* lets each word the error
    for a sample without rows. *pipette_basis* and *overlap_strategy* are
    passed to :func:`combine_sieve_pipette`.

    Raises:
        ValueError: With *no_data_message* if neither row list holds data,
            or whatever the underlying conversion raises.
    """
    if sieve_rows and pipette_rows:
        classes_um, values = combine_sieve_pipette(
            sieve_rows,
            pipette_rows,
            pipette_basis=pipette_basis,
            overlap_strategy=overlap_strategy,
        )
        return classes_um, values, "combined"
    if sieve_rows:
        classes_um, values = sieve_to_distribution(sieve_rows)
        return classes_um, values, "sieve"
    if pipette_rows:
        classes_um, values = pipette_to_distribution(pipette_rows)
        return classes_um, values, "pipette"
    raise ValueError(no_data_message)


def _build_record(
    path: Path,
    group_id: str,
    sieve_rows: list[SieveRow],
    pipette_rows: list[PipetteRow],
    pipette_basis: Literal["sample", "fines"] = "sample",
    overlap_strategy: Literal["truncate", "reject"] = "reject",
) -> SievePipetteRecord:
    extra_meta: dict[str, str] = {}
    if sieve_rows:
        oversize = max(sieve_rows, key=lambda r: r.mesh_um)
        if oversize.mesh_um > 0 and oversize.weight_g > 0:
            extra_meta["oversize_excluded_weight_g"] = str(oversize.weight_g)

    classes_um, values, method = resolve_sieve_pipette_distribution(
        sieve_rows,
        pipette_rows,
        no_data_message=f"group {group_id!r} has no sieve or pipette rows.",
        pipette_basis=pipette_basis,
        overlap_strategy=overlap_strategy,
    )

    return SievePipetteRecord(
        path=Path(f"{path}::{group_id}"),
        classes_um=classes_um,
        values=values,
        group_id=group_id,
        method=method,
        sieve_rows=sieve_rows,
        pipette_rows=pipette_rows,
        extra_meta=extra_meta,
    )


def _csv_cell(value: float | None) -> float | str:
    return value if value is not None else ""


def write_sieve_pipette_csv(
    path: str | Path,
    sieve_rows: list[SieveRow],
    pipette_rows: list[PipetteRow],
    group_id: str,
) -> None:
    """Write sieve/pipette rows to the same CSV template :func:`read_sieve_pipette_csv` reads."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        for row in sieve_rows:
            writer.writerow(
                {
                    "group_id": group_id,
                    "type": "sieve",
                    "mesh_um": row.mesh_um,
                    "weight_g": row.weight_g,
                    "finer_pct": "",
                    "size_um": "",
                    "time_s": "",
                    "depth_cm": "",
                    "temp_c": "",
                    "density_g_cm3": "",
                }
            )
        for prow in pipette_rows:
            writer.writerow(
                {
                    "group_id": group_id,
                    "type": "pipette",
                    "mesh_um": "",
                    "weight_g": "",
                    "finer_pct": prow.finer_pct,
                    "size_um": _csv_cell(prow.size_um),
                    "time_s": _csv_cell(prow.time_s),
                    "depth_cm": _csv_cell(prow.depth_cm),
                    "temp_c": _csv_cell(prow.temp_c),
                    "density_g_cm3": _csv_cell(prow.density_g_cm3),
                }
            )


def _check_group_ids(group_ids: Sequence[str]) -> None:
    if isinstance(group_ids, str):
        raise TypeError("group_ids must be a sequence of sample IDs, not one string.")
    if not group_ids:
        raise ValueError("group_ids must not be empty.")
    if len(set(group_ids)) != len(group_ids):
        raise ValueError("group_ids holds duplicates.")


def _check_sizes(sizes_um: Sequence[float], name: str) -> None:
    if not sizes_um:
        raise ValueError(f"{name} must not be empty.")
    if len(set(sizes_um)) != len(sizes_um):
        raise ValueError(f"{name} holds duplicate sizes.")
    bad = [d for d in sizes_um if not d > 0.0]
    if bad:
        raise ValueError(f"{name} must be positive; got {bad[0]}.")


def _template_pipette_cells(
    diameter_um: float,
    depth_cm: float | None,
    temp_c: float | None,
    density_g_cm3: float | None,
) -> dict[str, float | str]:
    if depth_cm is None or temp_c is None:
        return {
            "size_um": diameter_um,
            "time_s": "",
            "depth_cm": "",
            "temp_c": "",
            "density_g_cm3": "",
        }
    density = density_g_cm3 if density_g_cm3 is not None else _DEFAULT_PARTICLE_DENSITY_G_CM3
    return {
        "size_um": "",
        "time_s": stokes_settling_time_s(diameter_um, depth_cm, temp_c, density),
        "depth_cm": depth_cm,
        "temp_c": temp_c,
        "density_g_cm3": density,
    }


def write_sieve_pipette_template(
    path: str | Path,
    group_ids: Sequence[str],
    meshes_um: Sequence[float],
    pipette_diameters_um: Sequence[float],
    *,
    depth_cm: float | None = None,
    temp_c: float | None = None,
    density_g_cm3: float | None = None,
) -> None:
    """Write an empty CSV template for :func:`read_sieve_pipette_csv` to fill in.

    Each sample in *group_ids* gets one block: a row per sieve in
    *meshes_um* from coarsest to finest, the pan (``mesh_um=0``), and a row
    per diameter in *pipette_diameters_um* from coarsest to finest. The
    ``weight_g`` and ``finer_pct`` cells stay empty. Sieve series differ
    between labs, so there are no default sizes; whole-phi sieves from
    2000 to 63 µm would be ``[2000, 1000, 500, 250, 125, 63]``.

    Without *depth_cm* and *temp_c*, pipette rows get the diameter in
    ``size_um``. With both, they get the settling time from
    :func:`sedstat.core.stokes.stokes_settling_time_s` together with
    ``depth_cm``, ``temp_c`` and ``density_g_cm3`` (default 2.65), so the
    sheet shows when to draw each sample. The reader then computes the
    diameter back with Stokes' law, which can differ from the requested one
    in the last digits.

    Raises:
        FileExistsError: If *path* exists, so a filled-in sheet is not
            overwritten.
        TypeError: If *group_ids* is a single string.
        ValueError: If *group_ids*, *meshes_um* or *pipette_diameters_um*
            is empty or holds duplicates, a size is not positive, only one of
            *depth_cm* and *temp_c* is given, *density_g_cm3* is given
            without them, or the settling time cannot be computed.
    """
    _check_group_ids(group_ids)
    _check_sizes(meshes_um, "meshes_um")
    _check_sizes(pipette_diameters_um, "pipette_diameters_um")
    if (depth_cm is None) != (temp_c is None):
        raise ValueError("depth_cm and temp_c must be given together.")
    if density_g_cm3 is not None and depth_cm is None:
        raise ValueError("density_g_cm3 needs depth_cm and temp_c.")

    pipette_cells = [
        _template_pipette_cells(d, depth_cm, temp_c, density_g_cm3)
        for d in sorted(pipette_diameters_um, reverse=True)
    ]
    meshes = [*sorted(meshes_um, reverse=True), 0]
    empty = {name: "" for name in _CSV_FIELDNAMES}
    with Path(path).open("x", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        for group_id in group_ids:
            for mesh_um in meshes:
                writer.writerow(
                    {**empty, "group_id": group_id, "type": "sieve", "mesh_um": mesh_um}
                )
            for cells in pipette_cells:
                writer.writerow({**empty, "group_id": group_id, "type": "pipette", **cells})
