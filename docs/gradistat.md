# Differences from GRADISTAT v9.1

SedStat follows the methods of Blott and Pye (2001), which GRADISTAT
implements. Where the two differ, this page says how and why. The GRADISTAT
behaviour below is read from the v9.1 workbook: the VBA module `Module1` and
the formulas of its hidden sheet "Calculations". It has not yet been compared
with GRADISTAT output.

## Lower boundary of the finest class

GRADISTAT takes sieve sizes as lower class boundaries, so every class has a
real lower boundary except the pan. SedStat takes upper boundaries, so its
finest class has no lower boundary unless the caller passes `len(values) + 1`
boundaries or sets `finest_lower_um`.

GRADISTAT gives the pan a different lower boundary depending on the
statistic:

| Statistic | Lower boundary of the pan | Where |
|---|---|---|
| Percentiles phi16 to phi95, and D10, D50, D90 | 8 phi (3.9 µm) | `Module1`, for example `GreaterPhi = 8` when the percentile falls into the pan |
| The phi column of the cumulative curve, used by phi5 and the logarithmic moments | 10 phi (0.98 µm) | "Calculations", column C: `IF(A31=0, IF(C30<10, 10, …))` |
| Arithmetic midpoint, used by the arithmetic moments | 0 µm, so the midpoint is half the finest sieve size | "Calculations", column B: `(A30+A31)/2` |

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

With `finest_lower_um=3.9`, SedStat's percentiles use the same pan boundary as
GRADISTAT's phi16 to phi95, as long as the finest sieve is coarser than
3.9 µm. The moments still differ, because GRADISTAT uses other boundaries for
them.

For sieve data with 63, 125 and 250 µm and 10, 45 and 45 % (the 10 % is the
pan), P5 depends on the boundary:

| `finest_lower_um` | P5 |
|---|---|
| not set (31.75 µm assumed) | 44.7 µm |
| 3.9 | 15.7 µm |
| 2.0 | 11.2 µm |
