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

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from sedstat import _core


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


def _sieve_tuples(rows: list[SieveRow]) -> list[tuple[float, float, bool]]:
    return [(r.mesh_um, r.weight_g, bool(r.is_pan)) for r in rows]


def _pipette_tuples(
    rows: list[PipetteRow],
) -> list[tuple[float, float | None, float | None, float | None, float | None, float | None]]:
    return [(r.finer_pct, r.size_um, r.time_s, r.depth_cm, r.temp_c, r.density_g_cm3) for r in rows]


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
    return _core.sieve_to_distribution(_sieve_tuples(rows))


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
    return _core.pipette_to_distribution(_pipette_tuples(rows))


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
            under ``pipette_basis="sample"``, the combined distribution
            sums to zero, or *pipette_basis* or *overlap_strategy* is not one
            of the values above.
    """
    return _core.combine_sieve_pipette(
        _sieve_tuples(sieve_rows), _pipette_tuples(pipette_rows), pipette_basis, overlap_strategy
    )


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

    samples = _core.read_sieve_pipette_csv(
        path.read_bytes(), path.name, pipette_basis, overlap_strategy
    )
    return [
        SievePipetteRecord(
            path=Path(f"{path}::{group_id}"),
            classes_um=classes_um,
            values=values,
            group_id=group_id,
            method=cast(Literal["sieve", "pipette", "combined"], method),
            sieve_rows=[
                SieveRow(mesh_um=mesh, weight_g=weight, group_id=row_group, is_pan=is_pan)
                for mesh, weight, row_group, is_pan in sieve_rows
            ],
            pipette_rows=[
                PipetteRow(
                    finer_pct=finer,
                    group_id=row_group,
                    size_um=size,
                    time_s=time,
                    depth_cm=depth,
                    temp_c=temp,
                    density_g_cm3=density,
                )
                for finer, row_group, size, time, depth, temp, density in pipette_rows
            ],
            extra_meta={} if oversize is None else {"oversize_excluded_weight_g": str(oversize)},
        )
        for group_id, method, classes_um, values, sieve_rows, pipette_rows, oversize in samples
    ]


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
    resolved = _core.resolve_sieve_pipette_distribution(
        _sieve_tuples(sieve_rows), _pipette_tuples(pipette_rows), pipette_basis, overlap_strategy
    )
    if resolved is None:
        raise ValueError(no_data_message)
    classes_um, values, method = resolved
    return classes_um, values, cast(Literal["sieve", "pipette", "combined"], method)


def write_sieve_pipette_csv(
    path: str | Path,
    sieve_rows: list[SieveRow],
    pipette_rows: list[PipetteRow],
    group_id: str,
) -> None:
    """Write sieve/pipette rows to the same CSV template :func:`read_sieve_pipette_csv` reads."""
    text = _core.write_sieve_pipette_csv(
        _sieve_tuples(sieve_rows), _pipette_tuples(pipette_rows), group_id
    )
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        fh.write(text)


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
    if isinstance(group_ids, str):
        raise TypeError("group_ids must be a sequence of sample IDs, not one string.")
    text = _core.write_sieve_pipette_template(
        list(group_ids),
        list(meshes_um),
        list(pipette_diameters_um),
        depth_cm,
        temp_c,
        density_g_cm3,
    )
    with Path(path).open("x", newline="", encoding="utf-8") as fh:
        fh.write(text)
