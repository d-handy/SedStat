# Differences from GRADISTAT and the LS 13 320 software

SedStat follows the methods of Blott and Pye (2001), which GRADISTAT
implements. Where SedStat differs from GRADISTAT v9.1 or from the software of
the Beckman Coulter LS 13 320, this page says how and why.

## GRADISTAT v9.1

The GRADISTAT behaviour below is read from the v9.1 workbook: the VBA module
`Module1` and the formulas of its hidden sheet "Calculations". The lower
boundaries of the pan were checked against published GRADISTAT v9.1 output
for 53 sieve samples (Kappelmann et al. 2024,
[doi:10.1594/PANGAEA.965835](https://doi.org/10.1594/PANGAEA.965835)).
GRADISTAT itself has not yet been run for a comparison.

### Lower boundary of the finest class

GRADISTAT takes sieve sizes as lower class boundaries, so every class has a
real lower boundary except the pan. SedStat takes upper boundaries, so its
finest class has no lower boundary unless the caller passes `len(values) + 1`
boundaries or sets `finest_lower_um`.

GRADISTAT gives the pan a different lower boundary depending on the
statistic:

| Statistic | Lower boundary of the pan | Where |
|---|---|---|
| Percentiles phi16 to phi95, and D10, D50, D90 | 8 phi (3.9 µm) | `Module1`, for example `GreaterPhi = 8` when the percentile falls into the pan |
| The phi column of the cumulative curve, used by phi5 and the geometric and logarithmic moments | 10 phi (0.98 µm) | "Calculations", column C: `IF(A31=0, IF(C30<10, 10, …))` |
| Arithmetic midpoint, used by the arithmetic moments | 10 phi (0.98 µm), so the midpoint is (0.98 µm + finest sieve) / 2 | "Calculations", column B: `(A30+A31)/2`; the boundary is taken from the published output, not from the formula |

The 8 phi boundary is fixed. When the finest sieve is finer than 3.9 µm, as
with a pipette draw at 2 µm, it lies above that sieve, and the percentiles in
the pan are interpolated between the finest sieve and a coarser size.

When more than 5 % of the sample is in the pan, GRADISTAT warns that it has
interpolated the size of this fraction.

SedStat uses one boundary for all statistics. By default it lies one class
width below the finest upper boundary, in phi: `upper[0]**2 / upper[1]`, or
half the upper boundary for a single class. This is a SedStat convention, not
taken from the literature. `GrainSizeResult.finest_lower_assumed` is true when
the statistics depend on it. Fractions with a limit inside such a class are
NaN.

With `finest_lower_um=3.90625` (8 phi), SedStat's percentiles and Folk and
Ward statistics use the same pan boundary as GRADISTAT, as long as the finest
sieve is coarser than that. With `finest_lower_um=0.9765625` (10 phi), its
arithmetic, geometric and logarithmic moments do. No single value reproduces
both. The rounded values 3.9 and 0.98 shift the results in the last digits
GRADISTAT shows.

For sieve data with 63, 125 and 250 µm and 10, 45 and 45 % (the 10 % is the
pan), P5 depends on the boundary:

| `finest_lower_um` | P5 |
|---|---|
| not set (31.75 µm assumed) | 44.7 µm |
| 3.9 | 15.7 µm |
| 2.0 | 11.2 µm |

## LS 13 320 software

The LS 13 320 writes its own statistics into the `[SizeStats]` section of a
`.$av` file; `read_ls_file` returns them as the `device_*` fields of
`LSRecord`. Computed from the same channels, SedStat's defaults differ from
them in three conventions:

| Statistic | LS 13 320 software | SedStat default |
|---|---|---|
| Percentiles, and the Folk and Ward statistics built from them | linear in µm within a channel | linear in phi, as GRADISTAT |
| Arithmetic mean and standard deviation | logarithmic channel centre, `sqrt(lower * upper)` | arithmetic midpoint, `(lower + upper) / 2`, as Blott and Pye (2001) |
| Kurtosis | excess kurtosis, kurtosis − 3 | kurtosis |

The software's manual (PN B05577AA, appendix C) says that its statistics use
the logarithmic centre of each channel. It does not describe the
interpolation; that was found by comparing the two.

The first two are parameters of `compute_all`. With

```python
from sedstat.core import ArithmeticMidpoint, PercentileInterpolation, compute_all

result = compute_all(
    record.classes_um,
    record.values,
    percentile_interpolation=PercentileInterpolation.UM,
    arithmetic_midpoint=ArithmeticMidpoint.LOGARITHMIC,
)
```

SedStat reproduces the percentiles, the arithmetic mean and standard
deviation and the Folk and Ward statistics of an LS 13 320 `.$av` file to the
six significant digits the file holds. The percentile interpolation also
applies to the fractions, where a fraction limit falls inside a channel.

Kurtosis is not a parameter: the `Classifier` thresholds refer to kurtosis
without the − 3, so the device value is stored as
`LSRecord.device_excess_kurtosis` and compares with
`result.arithmetic.kurtosis - 3`.

With the defaults, D50 of that file is 0.03 % finer and the arithmetic mean
0.11 % coarser than the device's values.
