# 0003. Readers, writers and plot data move to the Rust core

- Status: accepted
- Date: 2026-12-28

## Context

[ADR 0002](0002-port-core-to-rust.md) keeps `sedstat.io` and
`sedstat.plotting` in Python. One reason it gives for the Rust core is a
later binding to R. With the readers in Python, the R package would need its
own parser for the Beckman Coulter `.$av` file and the sieve/pipette CSV,
and its own conversion of sieve and pipette data into a distribution.
Results could then differ between the two languages, and a bug such as #94,
where the reader shifted the LS data by one channel, would have to be found
and fixed twice. The same holds for the numbers behind a figure (#84).

Alternatives considered:

- Keep `sedstat.io` in Python and write separate readers for R.
- Put the readers and writers in a separate crate, `sedstat-io`, so that
  `sedstat-core` stays without dependencies. The R bindings would then
  have to bind two crates, and the only dependency needed, `csv`, is small.
- Keep the plot data in Python and port only the readers.

## Decision

- `sedstat-core` parses the `.$av` file and the sieve/pipette CSV, converts
  sieve and pipette data into a distribution, and writes the CSV and the
  template.
- It takes file contents as bytes and returns text. Decoding happens in
  Rust, so every language reads a file with the same encoding. Opening and
  writing files stays in each language.
- `sedstat-core` computes the data that figures show. Drawing stays in each
  language. Which figures exist is decided in #84.
- The Python API does not change. The record types stay Python dataclasses,
  filled from the Rust results.
- `sedstat-core` gets its first dependency, the `csv` crate, so that quoted
  fields are read as Python's `csv` module reads them today.

This replaces the last rule of ADR 0002. ADR 0001 still holds:
`sedstat.plotting` returns matplotlib figures.

## Consequences

- R bindings get the readers, writers and plot data without new parsing
  code.
- `sedstat-core` is no longer free of dependencies.
- The Python tests of `sedstat.io` stay the oracle for the port (#97).
- Contributors to the readers need to know Rust.
