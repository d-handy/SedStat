# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `plot` extra with matplotlib for `sedstat.plotting` (#25)
- Documentation site on GitHub Pages with an API reference built from the
  docstrings (#32)

### Changed

- maturin replaces hatchling as the build backend, and installing from
  source needs Rust 1.100 or later. A Rust extension `sedstat._core` will
  take over the core computations module by module (#26)
- `sedstat.core.stokes` computes in Rust; results are unchanged. Error
  messages show the rejected value as a float (`got 41.0` for an input of
  `41`) and NaN as `NaN` (#26)

### Removed

- The planned desktop application: the `gui` extra, the `sedstat` command,
  and the Qt tests. The application becomes a separate project that depends
  on SedStat (#25)
