"""Write ``sieve_pipette.csv``, a synthetic sieve/pipette sample with a known answer.

Grain sizes follow a normal distribution in phi with a mean of 5.0 phi and a
standard deviation of 2.0 phi. The sample weighs 100 g, so each sieve weight in
grams equals the percentage retained. Weights and ``finer_pct`` are rounded to
two decimals, as a lab would record them.
"""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

from sedstat.io import PipetteRow, SieveRow, write_sieve_pipette_csv

MEAN_PHI = 5.0
SD_PHI = 2.0
MESHES_UM = [2000, 1000, 500, 250, 125, 63]
PIPETTE_DIAMETERS_UM = [20, 6.3, 2]


def _finer_pct(diameter_um: float) -> float:
    phi = -math.log2(diameter_um / 1000)
    return 50 * math.erfc((phi - MEAN_PHI) / (SD_PHI * math.sqrt(2)))


def write(path: Path) -> None:
    sieve_rows = [
        SieveRow(mesh_um=mesh, weight_g=round(_finer_pct(coarser) - _finer_pct(mesh), 2))
        for coarser, mesh in pairwise([math.inf, *MESHES_UM])
    ]
    pan_g = round(_finer_pct(MESHES_UM[-1]), 2)
    sieve_rows.append(SieveRow(mesh_um=0, weight_g=pan_g, is_pan=True))
    pipette_rows = [
        PipetteRow(finer_pct=round(_finer_pct(d), 2), size_um=d) for d in PIPETTE_DIAMETERS_UM
    ]
    write_sieve_pipette_csv(path, sieve_rows, pipette_rows, group_id="S1")


if __name__ == "__main__":
    write(Path(__file__).with_name("sieve_pipette.csv"))
