"""Reader for Beckman Coulter LS laser granulometer export files (.$av).

File format
-----------
Sections are delimited by square-bracket headers, e.g. [#Bindiam].
Relevant sections:

  [#Bindiam]     — channel edges in µm (one value per line)
  [#Binheight]   — volume % per channel (one value per line), averaged over runs
  [SizeStats]    — device-computed statistics as key=value pairs
                   (Mean, Mode, Median, SD, Skew, Kurtosis,
                    FWMean, FWMedian, FWSD, FWSkew, FWKurt)
  [SIsave0]      — sample metadata: GroupID, Density, Operator, etc.;
                   fields without an LSRecord attribute go to extra_meta
  [Size0] …      — per-run metadata; Obs field = obscuration / concentration %

The LS 13 320 writes as many [#Bindiam] as [#Binheight] values: the lower
edge of each channel, then the upper edge of the last channel, and a 0 as
the last [#Binheight] value. The reader drops that 0, so ``classes_um`` holds
one edge more than ``values``. Files with one [#Bindiam] value more than
[#Binheight] values are taken as they are.

The reader is meant for averaged .$av files. In single-run .$ls files the
[#Binheight] values do not sum to 100, so ``compute_all`` rejects them.

Files are read as latin-1 (common in Coulter LS exports). [#Bindiam] and
[#Binheight] are parsed strictly: a value that is not a finite float is an
error, since silently dropping it would shift every later bin by one class.
Unparseable metadata lines are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from sedstat import _core


@dataclass
class LSRecord:
    """Raw data read from one Beckman Coulter LS .$av file."""

    path: Path
    classes_um: list[float]  # channel edges in µm from [#Bindiam], one more than values
    values: list[float]  # volume % per channel (averaged over runs)
    concentration: float | None  # mean obscuration / concentration [%]

    group_id: str | None = None  # sample group identifier from [SIsave0]
    density: float | None = None  # particle density [g/cm³] from [SIsave0]
    operator: str | None = None  # operator name from [SIsave0]
    num_runs: int | None = None  # number of runs averaged

    # Statistics pre-computed by the device (optional)
    device_mean_um: float | None = None
    device_mode_um: float | None = None
    device_median_um: float | None = None
    device_std_um: float | None = None
    device_skew: float | None = None
    device_excess_kurtosis: float | None = None  # kurtosis − 3, as the device reports it
    device_fw_mean_phi: float | None = None
    device_fw_median_phi: float | None = None
    device_fw_std_phi: float | None = None
    device_fw_skew: float | None = None
    device_fw_kurt: float | None = None

    extra_meta: dict[str, str] = field(default_factory=dict[str, str])


def read_ls_file(path: str | Path) -> LSRecord:
    """Parse a Beckman Coulter LS .$av export file.

    Args:
        path: Path to the .$av file.

    Returns:
        Class boundaries, measured values, concentration, sample metadata
        (GroupID, Density, Operator), and device-provided statistics.

    Raises:
        FileNotFoundError: If the path is not an existing file.
        ValueError: If [#Bindiam] or [#Binheight] is missing or holds a value
            that is not a finite number, if the class boundaries are not
            strictly increasing, if the number of boundaries does not match
            the number of values (N or N+1 boundaries for N values), or if
            with N boundaries the last value is not 0 or is the only value.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    (
        classes_um,
        values,
        concentration,
        group_id,
        density,
        operator,
        num_runs,
        device,
        extra_meta,
    ) = _core.parse_av(path.read_bytes(), path.name)
    mean, mode, median, std, skew, excess_kurtosis, fw_mean, fw_median, fw_std, fw_skew, fw_kurt = (
        device
    )

    return LSRecord(
        path=path,
        classes_um=classes_um,
        values=values,
        concentration=concentration,
        group_id=group_id,
        density=density,
        operator=operator,
        num_runs=num_runs,
        device_mean_um=mean,
        device_mode_um=mode,
        device_median_um=median,
        device_std_um=std,
        device_skew=skew,
        device_excess_kurtosis=excess_kurtosis,
        device_fw_mean_phi=fw_mean,
        device_fw_median_phi=fw_median,
        device_fw_std_phi=fw_std,
        device_fw_skew=fw_skew,
        device_fw_kurt=fw_kurt,
        extra_meta=dict(extra_meta),
    )
