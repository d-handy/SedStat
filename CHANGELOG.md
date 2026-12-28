# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `percentile_interpolation` and `arithmetic_midpoint` in `compute_all`, and
  `percentile_interpolation` in `compute_percentile`. `PercentileInterpolation.UM`
  interpolates the cumulative curve in µm instead of phi, for the
  percentiles, the Folk & Ward statistics and the fractions;
  `ArithmeticMidpoint.LOGARITHMIC` takes the geometric mean of the class
  boundaries as midpoint of the arithmetic moments. Together they reproduce
  the statistics of the Beckman Coulter LS 13 320 software. The defaults
  keep the GRADISTAT results. `GrainSizeResult` and `to_dict()` record both
  settings, and the docs page on GRADISTAT now also covers the LS 13 320
  software (#100)

### Changed

- `sedstat.io` reads and writes its files in the Rust extension, as ADR 0003
  decides, so that bindings for other languages share the same readers (#97)
- `LSRecord` names the device statistics by the unit the instrument writes:
  `device_fw_mean_um`, `device_fw_median_um` and `device_fw_std` become
  `device_fw_mean_phi`, `device_fw_median_phi` and `device_fw_std_phi`, and
  `device_kurtosis` becomes `device_excess_kurtosis`, since the instrument
  reports kurtosis − 3. The old names are gone (#95)

### Fixed

- The docs page on GRADISTAT gave 0 µm as the lower boundary of the pan for
  the arithmetic moments. Published GRADISTAT v9.1 output shows 10 phi
  (0.98 µm), as for the geometric and logarithmic moments (#106)
- `read_sieve_pipette_csv` raised `AttributeError` on a row with fewer
  fields than the header. Missing cells at the end of a row now count as
  empty (#108)
- `read_ls_file` put every Beckman Coulter LS channel one channel too fine.
  The LS 13 320 lists the lower edge of each channel in `[#Bindiam]`, then
  the upper edge of the last one, and ends `[#Binheight]` with a 0. The
  reader now drops that 0, so `values` has one entry fewer than
  `classes_um`, and raises `ValueError` if it is not 0 (#94)

## [0.1.0a1] - 2026-12-28

### Added

- `plot` extra with matplotlib for `sedstat.plotting` (#25)
- Documentation site on GitHub Pages with an API reference built from the
  docstrings (#32)
- Project URLs, classifiers and keywords for the PyPI page (#46)
- `write_sieve_pipette_template` writes an empty sieve/pipette CSV for a
  given sieve stack and set of pipette diameters, optionally with the
  settling time of each draw (#58)
- `finest_lower_um` in `compute_all` and `compute_percentile` sets the
  lower boundary of the finest class when only upper boundaries are given.
  `GrainSizeResult.finest_lower_um` and `finest_lower_assumed`, also in
  `to_dict()`, show the boundary used and whether it was assumed. A docs
  page lists the differences from GRADISTAT v9.1, starting with how it
  handles the pan (#63)

### Changed

- maturin replaces hatchling as the build backend, and installing from
  source needs Rust 1.100 or later. A Rust extension `sedstat._core` will
  take over the core computations module by module (#26)
- `Classifier` and the `classify_*` functions return `None` for a NaN
  statistic instead of the last class, so `GrainSizeResult.descriptions`
  and the `desc_*` entries of `to_dict()` can be `None` (#38)
- Pipette rows in the sieve/pipette CSV hold `finer_pct`, the cumulative
  percentage finer than the draw's diameter, instead of `weight_g`;
  `PipetteRow.weight_g` becomes `PipetteRow.finer_pct`. Files in the old
  format fail at the header check. `combine_sieve_pipette` takes the sieve
  and pipette rows, and it, `read_sieve_pipette_csv` and
  `resolve_sieve_pipette_distribution` take a `pipette_basis` of
  `"sample"` (default) or `"fines"`. A pipette diameter equal to the
  finest mesh now counts as overlap (#57)
- `compute_fractions` and the fractions of `compute_all` are read off the
  cumulative curve, interpolated linearly in phi, as in GRADISTAT v9.1. A
  class that straddles a fraction limit is split. Where a limit lies inside
  the finest class and that class has no known lower boundary, the
  fractions it bounds are NaN. `compute_fractions` rejects upper boundaries
  that are not finite, positive and strictly increasing (#61)
- `write_sieve_pipette_csv` and `write_sieve_pipette_template` write LF line
  endings instead of CRLF. `read_sieve_pipette_csv` reads both (#65)

### Removed

- `moments_arithmetic`, `moments_geometric`, `moments_logarithmic`,
  `folk_ward_logarithmic` and `folk_ward_geometric` in
  `sedstat.core.statistics`, and the module `sedstat.core.percentiles` with
  `compute_percentile(cumul, boundaries_um, pct)` and `compute_percentiles`.
  Nothing called them; `compute_all` and `compute_percentile` give the same
  statistics (#70)
- The standalone `classify_*` functions; use the `Classifier` method of the
  same name without the prefix, e.g. `Classifier(scheme).sorting_fw_log(std)`.
  `Percentiles.d10`, `d50` and `d90` and the `d10_um`, `d50_um` and `d90_um`
  entries of `to_dict()`; use `p10`, `p50` and `p90` (#69)
- scipy as a dependency. `detect_modes` finds the peaks in the Rust
  extension (#26)
- The planned desktop application: the `gui` extra, the `sedstat` command,
  and the Qt tests. The application becomes a separate project that depends
  on SedStat (#25)

### Fixed

- Pipette draws were read as class weights. They are now cumulative, and
  the material between the coarsest draw and the finest mesh gets its own
  class instead of being added to the coarsest pipette class (#57)
- A class whose upper boundary lies on a fraction limit counted towards the
  coarser fraction, so a class from 20 to 63 µm was fine sand and a class up
  to 2 µm fine silt (#61)
- `compute_all` and `compute_percentile` reject NaN and inf in `values` and
  `classes_um` with a message naming the argument and index; NaN in
  `classes_um` used to pass and give NaN results (#38)
- With a single occupied class, the moment methods return zero spread and
  NaN skewness and kurtosis; rounding noise used to give finite values such
  as skewness -1 and kurtosis 1 (#38)
- `compute_percentile(..., 100)` returns the upper bound of the coarsest
  occupied class; with empty coarse classes it depended on rounding of the
  total (#38)

[Unreleased]: https://github.com/d-handy/SedStat/compare/v0.1.0a1...HEAD
[0.1.0a1]: https://github.com/d-handy/SedStat/releases/tag/v0.1.0a1
