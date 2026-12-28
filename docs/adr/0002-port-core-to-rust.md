# 0002. Port the core to Rust

- Status: accepted
- Date: 2026-12-19
- Partly superseded by [0003](0003-io-and-plot-data-to-rust.md)

## Context

`sedstat.core` is about 1,600 lines of Python. It uses numpy and one scipy
function, `scipy.signal.find_peaks` in `bimodality`. Speed is not the
reason for a port: a sample has about 100 size classes. The reasons are
that the maintainer is learning Rust and that a Rust core can later be
bound to other languages, R in particular (extendr).

Alternatives considered: staying with Python, or porting in a separate
crate and deciding later whether SedStat switches to it.

## Decision

- A Cargo workspace in the repository root with two crates:
  - `crates/sedstat-core` holds the computations and does not depend on
    PyO3.
  - `crates/sedstat-py` holds the PyO3 bindings. maturin builds it as the
    extension module `sedstat._core`.
- The Python API stays as it is. The modules in `sedstat/core/` become thin
  wrappers, and the result dataclasses stay in `results.py`.
- The bindings take and return plain values (`Vec<f64>`, `f64`), so
  `rust-numpy` is not needed.
- maturin replaces hatchling as the build backend. Wheels are built for
  `abi3-py311`, one per platform.
- Edition 2024, `rust-version = "1.100"`. Raising it is a deliberate change.
- CI runs `rustfmt`, `clippy -D warnings` and `cargo test`. The test matrix
  adds `macos-latest`. Wheels are built with `PyO3/maturin-action`.
- One module per pull request. After each step the Python tests pass
  unchanged, with their current tolerances. Each Rust module has its own
  `cargo test` tests with reference values.
- `detect_modes` has to match `scipy.signal.find_peaks` for the parameters
  it uses (`prominence`, `distance`), including plateaus. Reference values
  from the scipy version go into the tests before scipy is removed.
- `sedstat.io` and `sedstat.plotting` stay in Python. Superseded by
  [0003](0003-io-and-plot-data-to-rust.md).

## Consequences

- Developing SedStat needs Rust 1.100 or later. Installing a wheel does
  not.
- Contributors to the core need to know Rust.
- CI takes longer: Rust checks, an extension build in every job, and macOS.
- scipy leaves the runtime dependencies with the bimodality step.
- Python and Rust versions of the core exist side by side until the port
  is finished.
- R bindings and a release workflow that publishes wheels are left open.
