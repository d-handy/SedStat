//! Readers and writers for grain-size lab files, see ADR 0003.
//!
//! They take file contents as bytes and return text; opening and writing
//! files is left to each language binding.

pub mod beckman_coulter;
mod python_text;
pub mod sieve_pipette;
