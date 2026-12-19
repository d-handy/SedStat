# 0001. Move the GUI out of SedStat

- Status: accepted
- Date: 2026-12-19

## Context

SedStat was planned as one package with four parts: `sedstat.core`,
`sedstat.io`, `sedstat.plotting` and a PySide6 desktop application in
`sedstat.gui`. Only `core` and `io` exist. The GUI was already present in
the project setup: a `gui` extra with PySide6, a `sedstat` command pointing
at `sedstat.gui.app:main`, nine `pytest-qt` test files, and Qt system
libraries installed in every CI run.

The core will be ported to Rust with Python bindings (#26). That port
should not have to carry PySide6 and Qt along.

## Decision

- SedStat is a library: `sedstat.core`, `sedstat.io` and `sedstat.plotting`.
- The desktop application is a separate project that depends on `sedstat`.
- No module in SedStat imports Qt. `sedstat.plotting` returns matplotlib
  figures; embedding them in a window is the application's job.
- matplotlib comes with the `plot` extra.

## Consequences

- Installing and testing SedStat no longer needs PySide6 or Qt system
  libraries.
- The removed GUI tests stay in the git history and can be reused in the
  application project.
- Changes the application needs from SedStat go through SedStat's public
  API and its release cycle.
- Whether `sedstat.plotting` needs seaborn or pandas is decided when it is
  written.
