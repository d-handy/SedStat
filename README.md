<a id="top"></a>

# SedStat <img src="https://raw.githubusercontent.com/d-handy/SedStat/main/docs/logo/sedstat-logo.svg" align="right" height="139" alt="" />

<!-- ABOUT SedStat -->
## About SedStat

Grain size distribution analysis for laser granulometer data and classical sieve/pipette lab workflows. All five statistical methods from Blott & Pye (2001) are implemented: arithmetic, geometric, and logarithmic moments, plus graphical statistics in logarithmic and geometric form. These feed percentiles, Wentworth-scale grain-size fractions, and textual classifications for sorting, skewness, kurtosis, and grain-size class, forming the basis for texture analysis.

Plotting samples on a sand-silt-clay ternary diagram, as overlaid cumulative curves, or as a stratigraphic heatmap against depth is planned. A desktop application will be a separate project that uses SedStat as a library.

**Current state.** `sedstat.core` (statistics, classification, fractions, percentiles, Stokes' law, bimodality) and `sedstat.io` (Beckman Coulter LS `.$av` files, sieve/pipette CSV) are usable today from Python. `sedstat.plotting` is not written yet, so figures do not work in this version.

Documentation: <https://d-handy.github.io/SedStat/>

<p align="right">(<a href="#top">top</a>)</p>

## Installation

Requires Python ≥ 3.11. SedStat is not on PyPI yet. Pre-built wheels for
Linux, macOS and Windows are attached to the
[GitHub Releases](https://github.com/d-handy/SedStat/releases); download the
one for your platform and install it with `pip install <wheel file>`.

Installing from source also needs Rust ≥ 1.100 (<https://rustup.rs>),
because part of the core is compiled.

```bash
# Core library and file readers
pip install -e .

# Also pull in matplotlib for sedstat.plotting, which is still being written
pip install -e ".[plot]"
```

<p align="right">(<a href="#top">top</a>)</p>


### Development


```bash
uv sync --extra plot --dev
uv run pytest -q
```

`tests/test_plotting.py` is left out through `addopts` in `pyproject.toml`,
because `sedstat.plotting` does not exist yet. `uv run pytest -q -o addopts=""`
runs it as well.

<p align="right">(<a href="#top">top</a>)</p>

---

## Usage

### Python API

`compute_all` takes class boundaries in µm and the percentage in each class.
The distribution below is built in code: grain sizes are normally distributed
in phi with a mean of 2.5 phi and a standard deviation of 1.0 phi, binned into
quarter-phi classes from 1 to 2000 µm.

```python
import math
from itertools import pairwise

from sedstat.core import compute_all


def finer_pct(diameter_um):
    phi = -math.log2(diameter_um / 1000)
    return 50 * math.erfc((phi - 2.5) / (1.0 * math.sqrt(2)))


bounds_um = [1000 * 2 ** (-q / 4) for q in range(40, -5, -1)]
values = [finer_pct(upper) - finer_pct(lower) for lower, upper in pairwise(bounds_um)]
result = compute_all(bounds_um, values)

fw = result.folk_ward_log
print(f"mean      {fw.mean:.2f} phi")
print(f"sorting   {fw.std:.2f} phi, {result.descriptions['fw_log_sorting']}")
print(f"skewness  {fw.skewness:.2f}")
print(f"kurtosis  {fw.kurtosis:.2f}")
print(f"D50       {result.percentiles.p50:.1f} um")
```

```text
mean      2.50 phi
sorting   1.00 phi, Moderately Sorted
skewness  0.00
kurtosis  1.00
D50       176.7 um
```

For a normal distribution in phi, Folk and Ward give back the mean and the
standard deviation, a skewness of 0 and a kurtosis of 1.00. The exact D50 is
2^-2.5 mm = 176.8 µm; interpolating between class boundaries gives 176.7 µm.

`result` also carries the arithmetic, geometric, and logarithmic moment
statistics, both Folk and Ward variants, the full percentile set, and the
Wentworth fractions. `result.to_dict()` flattens all of it into one row.

### Sieve and pipette data

Sieve weights and pipette draws go in a CSV with one row each, grouped by
sample. The pan row carries `mesh_um=0`. A pipette row gives `finer_pct`, the
cumulative percentage of the sample finer than the draw's diameter, and either
the diameter in `size_um` or the raw settling conditions, from which Stokes'
law resolves one. [`examples/sieve_pipette.csv`](https://github.com/d-handy/SedStat/blob/main/examples/sieve_pipette.csv)
holds a synthetic 100 g sample, normally distributed in phi with a mean of
5.0 phi and a standard deviation of 2.0 phi, rounded to 0.01 g and 0.01 %.
[`examples/make_sieve_pipette.py`](https://github.com/d-handy/SedStat/blob/main/examples/make_sieve_pipette.py) writes it:

```csv
group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3
S1,sieve,2000,0.13,,,,,,
S1,sieve,1000,0.49,,,,,,
S1,sieve,500,1.65,,,,,,
S1,sieve,250,4.41,,,,,,
S1,sieve,125,9.18,,,,,,
S1,sieve,63,14.79,,,,,,
S1,sieve,0,69.35,,,,,,
S1,pipette,,,37.38,20,,,,
S1,pipette,,,12.4,6.3,,,,
S1,pipette,,,2.37,2,,,,
```

Reading it gives one record per sample, ready for `compute_all`:

```python
from sedstat.core import compute_all
from sedstat.io import read_sieve_pipette_csv

for record in read_sieve_pipette_csv("examples/sieve_pipette.csv"):
    result = compute_all(record.classes_um, record.values)
    fw = result.folk_ward_log
    fractions = result.fractions
    print(record.group_id, record.method)
    print(f"  mean      {fw.mean:.2f} phi")
    print(f"  sorting   {fw.std:.2f} phi, {result.descriptions['fw_log_sorting']}")
    print(f"  D50       {result.percentiles.p50:.1f} um")
    print(f"  sand      {fractions.total_sand:.1f} %")
    print(f"  silt      {fractions.total_silt:.1f} %")
    print(f"  clay      {fractions.clay:.1f} %")
```

```text
S1 combined
  mean      5.03 phi
  sorting   2.06 phi, Very Poorly Sorted
  D50       31.4 um
  sand      30.6 %
  silt      67.1 %
  clay      2.4 %
```

The exact D50 is 31.2 µm. Whole-phi sieves resolve the distribution more
coarsely than the quarter-phi classes above, so the sorting comes out slightly
above 2.0. The 0.13 g left on the 2000 µm sieve has no upper class boundary
and is left out; the percentages refer to the remaining 99.87 g.

`write_sieve_pipette_template` writes an empty sheet with the same layout, to
fill in by hand or from a lab system:

```python
from sedstat.io import write_sieve_pipette_template

write_sieve_pipette_template(
    "samples.csv",
    ["S1"],
    meshes_um=[2000, 1000, 500, 250, 125, 63],
    pipette_diameters_um=[20, 6.3, 2],
)
with open("samples.csv", encoding="utf-8") as fh:
    print(fh.read(), end="")
```

```text
group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3
S1,sieve,2000,,,,,,,
S1,sieve,1000,,,,,,,
S1,sieve,500,,,,,,,
S1,sieve,250,,,,,,,
S1,sieve,125,,,,,,,
S1,sieve,63,,,,,,,
S1,sieve,0,,,,,,,
S1,pipette,,,,20,,,,
S1,pipette,,,,6.3,,,,
S1,pipette,,,,2,,,,
```

With `depth_cm` and `temp_c`, the pipette rows get the settling time instead
of the diameter.

### Laser granulometer data

Beckman Coulter LS exports produce the same `(classes_um, values)` pair:

<!-- readme-test: skip -->
```python
from sedstat.core import compute_all
from sedstat.io import read_ls_file

record = read_ls_file("sample.$av")
result = compute_all(record.classes_um, record.values)
```

The instrument software interpolates percentiles in µm and takes the
logarithmic channel centre for the arithmetic moments. To compare with the
`device_*` statistics in `record`, pass
`percentile_interpolation=PercentileInterpolation.UM` and
`arithmetic_midpoint=ArithmeticMidpoint.LOGARITHMIC` (both from
`sedstat.core`); the [documentation](https://d-handy.github.io/SedStat/gradistat.html)
lists the differences.

The classification scheme is selectable: `compute_all(..., scheme=ClassificationScheme.USDA)`
moves the silt/sand boundary to 50 µm, and `ISO14688` adds that standard's
subdivisions of the coarse end.

<p align="right">(<a href="#top">top</a>)</p>


---

## Reference

Blott, S.J. & Pye, K. (2001). GRADISTAT: a grain size distribution and statistics
package for the analysis of unconsolidated sediments.
*Earth Surface Processes and Landforms*, 26, 1237–1248.
<https://doi.org/10.1002/esp.261>

Dietze, M., Schulte, P. and Dietze, E. (2022), Application of end-member modelling to grain-size data: Constraints and limitations. Sedimentology, 69: 845-863. https://doi.org/10.1111/sed.12929

Further sources for the individual methods are listed in [REFERENCES.md](REFERENCES.md).
