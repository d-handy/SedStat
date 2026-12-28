//! Sieve weights and pipette draws: the SedStat CSV template and the
//! conversion into a grain-size distribution.
//!
//! The methods and the CSV template are described in
//! `sedstat.io.sieve_pipette`.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use super::python_text::{py_float, py_float_repr, py_repr, py_strip};
use crate::stokes::{self, StokesError};

const DEFAULT_PARTICLE_DENSITY_G_CM3: f64 = 2.65;

/// One weighed sieve fraction; `is_pan` marks the pan, as does `mesh_um == 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SieveRow {
    pub mesh_um: f64,
    pub weight_g: f64,
    pub is_pan: bool,
}

/// One pipette draw: `finer_pct` with either `size_um` or `time_s`,
/// `depth_cm` and `temp_c`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PipetteRow {
    pub finer_pct: f64,
    pub size_um: Option<f64>,
    pub time_s: Option<f64>,
    pub depth_cm: Option<f64>,
    pub temp_c: Option<f64>,
    pub density_g_cm3: Option<f64>,
}

/// What a pipette draw's `finer_pct` is a percentage of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipetteBasis {
    /// The whole sample, all sieve rows included.
    Sample,
    /// The material that passed the finest sieve.
    Fines,
}

/// What to do with pipette draws at or above the finest mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapStrategy {
    /// Drop them; their material is already in the next finer draw.
    Truncate,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Sieve,
    Pipette,
    Combined,
}

impl Method {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sieve => "sieve",
            Self::Pipette => "pipette",
            Self::Combined => "combined",
        }
    }
}

/// Class upper bounds in µm and the percentage in each class, summing to 100.
#[derive(Debug, Clone, PartialEq)]
pub struct Distribution {
    pub classes_um: Vec<f64>,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SievePipetteError {
    UnknownPipetteBasis(String),
    UnknownOverlapStrategy(String),
    NoSieveRows,
    DuplicateMesh,
    SeveralPans,
    PanNotFinest {
        pan_mesh_um: f64,
        first_mesh_um: f64,
    },
    NoPan,
    OnlyPan,
    ZeroWeights,
    NoPipetteRows,
    AmbiguousDiameter,
    MissingDiameter,
    Stokes(StokesError),
    DuplicateDiameter,
    FinerPctOutOfRange {
        diameter_um: f64,
        finer_pct: f64,
    },
    FinerPctRises {
        coarse: (f64, f64),
        fine: (f64, f64),
    },
    FinerPctAllZero,
    EmptyRows,
    Overlap {
        coarsest_um: f64,
        finest_mesh_um: f64,
    },
    AllOverlap {
        finest_mesh_um: f64,
    },
    ExceedsPan {
        diameter_um: f64,
        finer_pct: f64,
        pan_pct: f64,
    },
    CombinedZero,
    InvalidUtf8 {
        name: String,
        position: usize,
    },
    NoHeader {
        name: String,
    },
    MissingColumns {
        name: String,
        missing: Vec<&'static str>,
    },
    NotANumber {
        line: usize,
        column: &'static str,
        text: String,
    },
    WeightRequired {
        line: usize,
    },
    NegativeWeight {
        line: usize,
        weight_g: f64,
    },
    FinerPctRequired {
        line: usize,
    },
    FinerPctCellOutOfRange {
        line: usize,
        finer_pct: f64,
    },
    WrongValueColumn {
        line: usize,
        row_type: &'static str,
        column: &'static str,
    },
    UnknownType {
        line: usize,
        value: String,
    },
    NoDataRows {
        name: String,
    },
    GroupIdsEmpty,
    GroupIdsDuplicate,
    SizesEmpty {
        name: &'static str,
    },
    SizesDuplicate {
        name: &'static str,
    },
    SizeNotPositive {
        name: &'static str,
        size: f64,
    },
    DepthWithoutTemp,
    DensityWithoutSettling,
}

impl fmt::Display for SievePipetteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = |x: &f64| py_float_repr(*x);
        match self {
            Self::UnknownPipetteBasis(name) => write!(
                f,
                "Unknown pipette_basis {name:?}; expected \"sample\" or \"fines\"."
            ),
            Self::UnknownOverlapStrategy(name) => write!(
                f,
                "Unknown overlap_strategy {name:?}; expected \"truncate\" or \"reject\"."
            ),
            Self::NoSieveRows => write!(f, "sieve rows must not be empty."),
            Self::DuplicateMesh => write!(f, "duplicate mesh_um values in sieve rows."),
            Self::SeveralPans => write!(f, "more than one sieve row is marked is_pan=True."),
            Self::PanNotFinest {
                pan_mesh_um,
                first_mesh_um,
            } => write!(
                f,
                "the row marked is_pan=True must have the smallest mesh_um (mesh_um=0 by \
                 convention) so it sorts first; got mesh_um={}, but mesh_um={} sorts first.",
                r(pan_mesh_um),
                r(first_mesh_um)
            ),
            Self::NoPan => write!(
                f,
                "sieve rows must include a pan fraction (mesh_um=0) to close the distribution \
                 at the fine end."
            ),
            Self::OnlyPan => write!(
                f,
                "sieve rows must include at least one real sieve mesh in addition to the pan."
            ),
            Self::ZeroWeights => write!(f, "sieve weights sum to zero."),
            Self::NoPipetteRows => write!(f, "pipette rows must not be empty."),
            Self::AmbiguousDiameter => write!(
                f,
                "pipette row has both size_um and raw Stokes inputs (time_s/depth_cm/temp_c) — \
                 ambiguous, provide only one."
            ),
            Self::MissingDiameter => write!(
                f,
                "pipette row needs either size_um, or time_s+depth_cm+temp_c."
            ),
            Self::Stokes(e) => e.fmt(f),
            Self::DuplicateDiameter => write!(f, "duplicate resolved diameters in pipette rows."),
            Self::FinerPctOutOfRange {
                diameter_um,
                finer_pct,
            } => write!(
                f,
                "pipette draw at {} µm: finer_pct must be 0-100; got {}.",
                r(diameter_um),
                r(finer_pct)
            ),
            Self::FinerPctRises { coarse, fine } => write!(
                f,
                "pipette finer_pct must not rise towards finer diameters; got {} at {} µm but \
                 {} at {} µm.",
                r(&coarse.1),
                r(&coarse.0),
                r(&fine.1),
                r(&fine.0)
            ),
            Self::FinerPctAllZero => write!(f, "pipette finer_pct values are all zero."),
            Self::EmptyRows => write!(f, "both sieve and pipette rows must be non-empty."),
            Self::Overlap {
                coarsest_um,
                finest_mesh_um,
            } => write!(
                f,
                "pipette diameter range (up to {} µm) overlaps the sieve range (finest mesh {} \
                 µm) — cannot combine without double-counting. Pass \
                 overlap_strategy=\"truncate\" to drop the overlapping draws instead of \
                 rejecting.",
                r(coarsest_um),
                r(finest_mesh_um)
            ),
            Self::AllOverlap { finest_mesh_um } => write!(
                f,
                "every pipette diameter reaches the sieve stack's finest mesh ({} µm) — nothing \
                 left to combine.",
                r(finest_mesh_um)
            ),
            Self::ExceedsPan {
                diameter_um,
                finer_pct,
                pan_pct,
            } => write!(
                f,
                "pipette finer_pct at {} µm ({}) exceeds the pan's share of the sample ({}).",
                r(diameter_um),
                r(finer_pct),
                r(pan_pct)
            ),
            Self::CombinedZero => write!(f, "combined values sum to zero."),
            Self::InvalidUtf8 { name, position } => {
                write!(f, "{name} is not valid UTF-8 (byte {position}).")
            }
            Self::NoHeader { name } => write!(f, "No header row found in {name}."),
            Self::MissingColumns { name, missing } => write!(
                f,
                "{name} is missing required column(s): {}.",
                missing.join(", ")
            ),
            Self::NotANumber { line, column, text } => write!(
                f,
                "row {line}: {column} must be a number; got {}.",
                py_repr(text)
            ),
            Self::WeightRequired { line } => write!(f, "row {line}: weight_g is required."),
            Self::NegativeWeight { line, weight_g } => write!(
                f,
                "row {line}: weight_g must not be negative; got {}.",
                r(weight_g)
            ),
            Self::FinerPctRequired { line } => write!(f, "row {line}: finer_pct is required."),
            Self::FinerPctCellOutOfRange { line, finer_pct } => write!(
                f,
                "row {line}: finer_pct must be 0-100; got {}.",
                r(finer_pct)
            ),
            Self::WrongValueColumn {
                line,
                row_type,
                column,
            } => {
                let expected = if *row_type == "sieve" {
                    "weight_g"
                } else {
                    "finer_pct"
                };
                write!(
                    f,
                    "row {line}: {row_type} rows take {expected}, not {column}."
                )
            }
            Self::UnknownType { line, value } => write!(
                f,
                "row {line}: unknown type {}; expected 'sieve' or 'pipette'.",
                py_repr(value)
            ),
            Self::NoDataRows { name } => write!(f, "No data rows found in {name}."),
            Self::GroupIdsEmpty => write!(f, "group_ids must not be empty."),
            Self::GroupIdsDuplicate => write!(f, "group_ids holds duplicates."),
            Self::SizesEmpty { name } => write!(f, "{name} must not be empty."),
            Self::SizesDuplicate { name } => write!(f, "{name} holds duplicate sizes."),
            Self::SizeNotPositive { name, size } => {
                write!(f, "{name} must be positive; got {}.", r(size))
            }
            Self::DepthWithoutTemp => write!(f, "depth_cm and temp_c must be given together."),
            Self::DensityWithoutSettling => {
                write!(f, "density_g_cm3 needs depth_cm and temp_c.")
            }
        }
    }
}

impl std::error::Error for SievePipetteError {}

impl From<StokesError> for SievePipetteError {
    fn from(e: StokesError) -> Self {
        Self::Stokes(e)
    }
}

impl FromStr for PipetteBasis {
    type Err = SievePipetteError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "sample" => Ok(Self::Sample),
            "fines" => Ok(Self::Fines),
            _ => Err(SievePipetteError::UnknownPipetteBasis(s.to_owned())),
        }
    }
}

impl FromStr for OverlapStrategy {
    type Err = SievePipetteError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "truncate" => Ok(Self::Truncate),
            "reject" => Ok(Self::Reject),
            _ => Err(SievePipetteError::UnknownOverlapStrategy(s.to_owned())),
        }
    }
}

/// `(diameter_um, finer_pct)` of one draw.
type Draw = (f64, f64);

/// Indices of `rows` sorted by mesh, keeping the input order of equal meshes.
fn sorted_by_mesh(rows: &[SieveRow]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| rows[a].mesh_um.total_cmp(&rows[b].mesh_um));
    order
}

fn normalized(values: &[f64], total: f64) -> Vec<f64> {
    values.iter().map(|v| v / total * 100.0).collect()
}

fn validate_sieve_pan(rows: &[SieveRow], first: usize) -> Result<(), SievePipetteError> {
    let mut flagged = rows.iter().enumerate().filter(|(_, r)| r.is_pan);
    let pan = flagged.next();
    if flagged.next().is_some() {
        return Err(SievePipetteError::SeveralPans);
    }
    if let Some((index, pan_row)) = pan
        && index != first
    {
        return Err(SievePipetteError::PanNotFinest {
            pan_mesh_um: pan_row.mesh_um,
            first_mesh_um: rows[first].mesh_um,
        });
    }
    if !(rows[first].is_pan || rows[first].mesh_um == 0.0) {
        return Err(SievePipetteError::NoPan);
    }
    Ok(())
}

/// Convert weighed sieve fractions into a distribution.
///
/// Each weight moves up to the class bounded by the next coarser mesh; the
/// residue on the coarsest sieve has no upper bound and is left out.
///
/// # Errors
///
/// If `rows` is empty, holds duplicate meshes, has no pan or more than one,
/// a pan that is not the finest row, only the pan, or weighs zero.
pub fn sieve_to_distribution(rows: &[SieveRow]) -> Result<Distribution, SievePipetteError> {
    if rows.is_empty() {
        return Err(SievePipetteError::NoSieveRows);
    }
    let order = sorted_by_mesh(rows);
    if order
        .windows(2)
        .any(|w| rows[w[0]].mesh_um == rows[w[1]].mesh_um)
    {
        return Err(SievePipetteError::DuplicateMesh);
    }
    validate_sieve_pan(rows, order[0])?;
    if order.len() < 2 {
        return Err(SievePipetteError::OnlyPan);
    }

    let classes_um = order[1..].iter().map(|&i| rows[i].mesh_um).collect();
    let weights: Vec<f64> = order[..order.len() - 1]
        .iter()
        .map(|&i| rows[i].weight_g)
        .collect();
    let total: f64 = weights.iter().sum();
    if total == 0.0 {
        return Err(SievePipetteError::ZeroWeights);
    }
    Ok(Distribution {
        classes_um,
        values: normalized(&weights, total),
    })
}

fn resolve_pipette_diameter(row: &PipetteRow) -> Result<f64, SievePipetteError> {
    let raw = (row.time_s, row.depth_cm, row.temp_c);
    if let Some(size_um) = row.size_um {
        if let (Some(_), Some(_), Some(_)) = raw {
            return Err(SievePipetteError::AmbiguousDiameter);
        }
        return Ok(size_um);
    }
    let (Some(time_s), Some(depth_cm), Some(temp_c)) = raw else {
        return Err(SievePipetteError::MissingDiameter);
    };
    // Python's `density_g_cm3 or 2.65` also replaces 0.
    let density = row
        .density_g_cm3
        .filter(|&d| d != 0.0)
        .unwrap_or(DEFAULT_PARTICLE_DENSITY_G_CM3);
    Ok(stokes::stokes_settling_diameter_um(
        time_s, depth_cm, temp_c, density,
    )?)
}

/// Each draw as `(diameter_um, finer_pct)`, sorted by diameter.
fn cumulative_draws(rows: &[PipetteRow]) -> Result<Vec<Draw>, SievePipetteError> {
    if rows.is_empty() {
        return Err(SievePipetteError::NoPipetteRows);
    }
    let mut draws = rows
        .iter()
        .map(|row| Ok((resolve_pipette_diameter(row)?, row.finer_pct)))
        .collect::<Result<Vec<Draw>, SievePipetteError>>()?;
    draws.sort_by(|a, b| a.0.total_cmp(&b.0));

    if draws.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(SievePipetteError::DuplicateDiameter);
    }
    if let Some(&(diameter_um, finer_pct)) = draws
        .iter()
        .find(|(_, finer)| !(0.0..=100.0).contains(finer))
    {
        return Err(SievePipetteError::FinerPctOutOfRange {
            diameter_um,
            finer_pct,
        });
    }
    if let Some(w) = draws.windows(2).find(|w| w[0].1 > w[1].1) {
        return Err(SievePipetteError::FinerPctRises {
            coarse: w[1],
            fine: w[0],
        });
    }
    Ok(draws)
}

/// Differences between consecutive cumulative draws, finest class first.
fn class_percentages(draws: &[Draw]) -> Vec<f64> {
    std::iter::once(draws[0].1)
        .chain(draws.windows(2).map(|w| w[1].1 - w[0].1))
        .collect()
}

/// Convert cumulative pipette draws into a distribution.
///
/// The finest class holds everything finer than the finest diameter; the
/// remainder above the coarsest diameter has no upper bound and is left out.
///
/// # Errors
///
/// If `rows` is empty, a row's diameter inputs are missing or ambiguous or
/// fail Stokes' law, two rows resolve to the same diameter, a `finer_pct`
/// lies outside 0-100 or rises towards finer diameters, or every
/// `finer_pct` is zero.
pub fn pipette_to_distribution(rows: &[PipetteRow]) -> Result<Distribution, SievePipetteError> {
    let draws = cumulative_draws(rows)?;
    let values = class_percentages(&draws);
    let total: f64 = values.iter().sum();
    if total == 0.0 {
        return Err(SievePipetteError::FinerPctAllZero);
    }
    Ok(Distribution {
        classes_um: draws.iter().map(|d| d.0).collect(),
        values: normalized(&values, total),
    })
}

fn drop_overlap(
    draws: Vec<Draw>,
    finest_mesh_um: f64,
    overlap: OverlapStrategy,
) -> Result<Vec<Draw>, SievePipetteError> {
    let coarsest_um = draws[draws.len() - 1].0;
    if coarsest_um < finest_mesh_um {
        return Ok(draws);
    }
    if overlap == OverlapStrategy::Reject {
        return Err(SievePipetteError::Overlap {
            coarsest_um,
            finest_mesh_um,
        });
    }
    let kept: Vec<Draw> = draws.into_iter().filter(|d| d.0 < finest_mesh_um).collect();
    if kept.is_empty() {
        return Err(SievePipetteError::AllOverlap { finest_mesh_um });
    }
    Ok(kept)
}

/// Percent of the sample in each pipette class and in the rest of the pan.
fn split_pan(
    draws: &[Draw],
    pan_pct: f64,
    basis: PipetteBasis,
) -> Result<Vec<f64>, SievePipetteError> {
    let (coarsest_um, coarsest_finer) = draws[draws.len() - 1];
    let mut values = class_percentages(draws);
    match basis {
        PipetteBasis::Fines => {
            let scale = pan_pct / 100.0;
            values.push(100.0 - coarsest_finer);
            Ok(values.into_iter().map(|v| v * scale).collect())
        }
        PipetteBasis::Sample => {
            if coarsest_finer > pan_pct {
                return Err(SievePipetteError::ExceedsPan {
                    diameter_um: coarsest_um,
                    finer_pct: coarsest_finer,
                    pan_pct,
                });
            }
            values.push(pan_pct - coarsest_finer);
            Ok(values)
        }
    }
}

/// Split a sieve stack's pan into the classes of its pipette draws.
///
/// The class between the coarsest draw and the finest mesh holds the rest
/// of the pan; the residue on the coarsest sieve is left out.
///
/// # Errors
///
/// If either row list is empty or fails the checks of
/// [`sieve_to_distribution`] or [`pipette_to_distribution`], a draw
/// overlaps the sieves under [`OverlapStrategy::Reject`], truncation leaves
/// no draw, `finer_pct` exceeds the pan share under
/// [`PipetteBasis::Sample`], or the combined distribution sums to zero.
pub fn combine_sieve_pipette(
    sieve_rows: &[SieveRow],
    pipette_rows: &[PipetteRow],
    basis: PipetteBasis,
    overlap: OverlapStrategy,
) -> Result<Distribution, SievePipetteError> {
    if sieve_rows.is_empty() || pipette_rows.is_empty() {
        return Err(SievePipetteError::EmptyRows);
    }
    let sieve = sieve_to_distribution(sieve_rows)?;
    let order = sorted_by_mesh(sieve_rows);
    let sample_weight: f64 = order.iter().map(|&i| sieve_rows[i].weight_g).sum();
    let pan_pct = sieve_rows[order[0]].weight_g / sample_weight * 100.0;
    let finest_mesh_um = sieve.classes_um[0];

    let draws = drop_overlap(cumulative_draws(pipette_rows)?, finest_mesh_um, overlap)?;
    let mut values = split_pan(&draws, pan_pct, basis)?;
    values.extend(
        order[1..order.len() - 1]
            .iter()
            .map(|&i| sieve_rows[i].weight_g / sample_weight * 100.0),
    );
    let mut classes_um: Vec<f64> = draws.iter().map(|d| d.0).collect();
    classes_um.extend(sieve.classes_um);

    let total: f64 = values.iter().sum();
    if total == 0.0 {
        return Err(SievePipetteError::CombinedZero);
    }
    Ok(Distribution {
        classes_um,
        values: normalized(&values, total),
    })
}

/// Combine both row lists, or convert the one that is not empty.
///
/// Returns `None` if both are empty.
///
/// # Errors
///
/// Whatever the conversion raises.
pub fn resolve_distribution(
    sieve_rows: &[SieveRow],
    pipette_rows: &[PipetteRow],
    basis: PipetteBasis,
    overlap: OverlapStrategy,
) -> Result<Option<(Distribution, Method)>, SievePipetteError> {
    Ok(Some(
        match (sieve_rows.is_empty(), pipette_rows.is_empty()) {
            (false, false) => (
                combine_sieve_pipette(sieve_rows, pipette_rows, basis, overlap)?,
                Method::Combined,
            ),
            (false, true) => (sieve_to_distribution(sieve_rows)?, Method::Sieve),
            (true, false) => (pipette_to_distribution(pipette_rows)?, Method::Pipette),
            (true, true) => return Ok(None),
        },
    ))
}

const CSV_COLUMNS: [&str; 10] = [
    "group_id",
    "type",
    "mesh_um",
    "weight_g",
    "finer_pct",
    "size_um",
    "time_s",
    "depth_cm",
    "temp_c",
    "density_g_cm3",
];

const REQUIRED_COLUMNS: [&str; 4] = ["group_id", "type", "weight_g", "finer_pct"];

/// One sample of a sieve/pipette CSV file.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvSample {
    /// The `group_id` cell, or `sample_N` for a row without one, where N
    /// is the row number counting the header as row 1.
    pub group_id: String,
    pub method: Method,
    pub distribution: Distribution,
    /// Each row with the `group_id` written in it.
    pub sieve_rows: Vec<(Option<String>, SieveRow)>,
    pub pipette_rows: Vec<(Option<String>, PipetteRow)>,
    /// Weight on the coarsest sieve, which the distribution leaves out.
    pub oversize_excluded_weight_g: Option<f64>,
}

enum CsvRow {
    Sieve(SieveRow),
    Pipette(PipetteRow),
}

/// Cells of one data row, looked up by column name. A column that appears
/// twice in the header takes the later one; a cell missing at the end of a
/// short row is empty (#108).
struct Cells<'a> {
    index: &'a HashMap<&'a str, usize>,
    record: &'a csv::StringRecord,
    line: usize,
}

impl Cells<'_> {
    fn raw(&self, column: &str) -> &str {
        self.index
            .get(column)
            .and_then(|&i| self.record.get(i))
            .unwrap_or("")
    }

    fn number(&self, column: &'static str) -> Result<Option<f64>, SievePipetteError> {
        let text = py_strip(self.raw(column));
        if text.is_empty() {
            return Ok(None);
        }
        py_float(text)
            .map(Some)
            .ok_or_else(|| SievePipetteError::NotANumber {
                line: self.line,
                column,
                text: text.to_owned(),
            })
    }

    fn reject(
        &self,
        column: &'static str,
        row_type: &'static str,
    ) -> Result<(), SievePipetteError> {
        if py_strip(self.raw(column)).is_empty() {
            Ok(())
        } else {
            Err(SievePipetteError::WrongValueColumn {
                line: self.line,
                row_type,
                column,
            })
        }
    }

    fn row(&self) -> Result<CsvRow, SievePipetteError> {
        let line = self.line;
        match py_strip(self.raw("type")).to_lowercase().as_str() {
            "sieve" => {
                self.reject("finer_pct", "sieve")?;
                // Python's `or 0.0`: a blank cell and -0.0 become 0.0.
                let mesh_um = self.number("mesh_um")?.filter(|&m| m != 0.0).unwrap_or(0.0);
                let weight_g = self
                    .number("weight_g")?
                    .ok_or(SievePipetteError::WeightRequired { line })?;
                if weight_g < 0.0 {
                    return Err(SievePipetteError::NegativeWeight { line, weight_g });
                }
                Ok(CsvRow::Sieve(SieveRow {
                    mesh_um,
                    weight_g,
                    is_pan: mesh_um == 0.0,
                }))
            }
            "pipette" => {
                self.reject("weight_g", "pipette")?;
                let finer_pct = self
                    .number("finer_pct")?
                    .ok_or(SievePipetteError::FinerPctRequired { line })?;
                if !(0.0..=100.0).contains(&finer_pct) {
                    return Err(SievePipetteError::FinerPctCellOutOfRange { line, finer_pct });
                }
                Ok(CsvRow::Pipette(PipetteRow {
                    finer_pct,
                    size_um: self.number("size_um")?,
                    time_s: self.number("time_s")?,
                    depth_cm: self.number("depth_cm")?,
                    temp_c: self.number("temp_c")?,
                    density_g_cm3: self.number("density_g_cm3")?,
                }))
            }
            _ => Err(SievePipetteError::UnknownType {
                line,
                value: self.raw("type").to_owned(),
            }),
        }
    }
}

#[derive(Default)]
struct Group {
    sieve: Vec<(Option<String>, SieveRow)>,
    pipette: Vec<(Option<String>, PipetteRow)>,
}

/// Weight on the coarsest sieve, chosen as Python's `max` does: the first
/// row whose mesh is greater than all before it.
fn oversize_weight(rows: &[(Option<String>, SieveRow)]) -> Option<f64> {
    let (_, first) = rows.first()?;
    let coarsest =
        rows.iter().skip(1).fold(
            first,
            |max, (_, row)| if row.mesh_um > max.mesh_um { row } else { max },
        );
    (coarsest.mesh_um > 0.0 && coarsest.weight_g > 0.0).then_some(coarsest.weight_g)
}

/// Read a SedStat sieve/pipette CSV file into one sample per `group_id`, in
/// the order the groups first appear; `name` is the file name used in
/// error messages.
///
/// # Errors
///
/// If the file is not UTF-8, is empty, lacks a required column, holds a
/// row that fails validation or no data row, or a sample fails its
/// conversion.
pub fn read_sieve_pipette_csv(
    content: &[u8],
    name: &str,
    basis: PipetteBasis,
    overlap: OverlapStrategy,
) -> Result<Vec<CsvSample>, SievePipetteError> {
    let text = std::str::from_utf8(content).map_err(|e| SievePipetteError::InvalidUtf8 {
        name: name.to_owned(),
        position: e.valid_up_to(),
    })?;
    let mut records = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(text.as_bytes())
        .into_records()
        .map(|r| r.expect("a str in memory reads without I/O or UTF-8 errors"));

    if text.is_empty() {
        return Err(SievePipetteError::NoHeader {
            name: name.to_owned(),
        });
    }
    // Python's csv reader returns an empty header for a blank first line;
    // the csv crate skips blank lines.
    let header = if text.starts_with(['\n', '\r']) {
        csv::StringRecord::new()
    } else {
        records.next().unwrap_or_default()
    };
    let missing: Vec<&'static str> = REQUIRED_COLUMNS
        .into_iter()
        .filter(|c| !header.iter().any(|h| h == *c))
        .collect();
    if !missing.is_empty() {
        return Err(SievePipetteError::MissingColumns {
            name: name.to_owned(),
            missing,
        });
    }
    let index: HashMap<&str, usize> = header.iter().enumerate().map(|(i, h)| (h, i)).collect();

    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Group> = HashMap::new();
    for (i, record) in records.enumerate() {
        let line = i + 2;
        let cells = Cells {
            index: &index,
            record: &record,
            line,
        };
        let row = cells.row()?;
        let group_id = Some(py_strip(cells.raw("group_id")))
            .filter(|g| !g.is_empty())
            .map(str::to_owned);
        let key = group_id.clone().unwrap_or_else(|| format!("sample_{line}"));
        let group = groups.entry(key.clone()).or_insert_with(|| {
            order.push(key);
            Group::default()
        });
        match row {
            CsvRow::Sieve(r) => group.sieve.push((group_id, r)),
            CsvRow::Pipette(r) => group.pipette.push((group_id, r)),
        }
    }
    if order.is_empty() {
        return Err(SievePipetteError::NoDataRows {
            name: name.to_owned(),
        });
    }

    order
        .into_iter()
        .map(|group_id| {
            let group = groups
                .remove(&group_id)
                .expect("every key in order has a group");
            let sieve: Vec<SieveRow> = group.sieve.iter().map(|(_, r)| *r).collect();
            let pipette: Vec<PipetteRow> = group.pipette.iter().map(|(_, r)| *r).collect();
            let oversize_excluded_weight_g = oversize_weight(&group.sieve);
            let (distribution, method) = resolve_distribution(&sieve, &pipette, basis, overlap)?
                .expect("every group holds at least one row");
            Ok(CsvSample {
                group_id,
                method,
                distribution,
                sieve_rows: group.sieve,
                pipette_rows: group.pipette,
                oversize_excluded_weight_g,
            })
        })
        .collect()
}

/// A number as the writers put it into a cell: whole numbers below 1e16
/// without a decimal point, so that Python and R write the same text.
fn csv_number(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e16 {
        #[allow(clippy::cast_possible_truncation)] // whole and below 1e16
        let whole = x as i64;
        whole.to_string()
    } else {
        py_float_repr(x)
    }
}

fn optional_number(x: Option<f64>) -> String {
    x.map(csv_number).unwrap_or_default()
}

fn csv_text(rows: impl IntoIterator<Item = [String; 10]>) -> String {
    let mut writer = csv::WriterBuilder::new()
        .terminator(csv::Terminator::Any(b'\n'))
        .from_writer(Vec::new());
    let write = |w: &mut csv::Writer<Vec<u8>>, row: &[String]| {
        w.write_record(row)
            .expect("writing to memory does not fail");
    };
    write(&mut writer, &CSV_COLUMNS.map(str::to_owned));
    for row in rows {
        write(&mut writer, &row);
    }
    let bytes = writer
        .into_inner()
        .expect("writing to memory does not fail");
    String::from_utf8(bytes).expect("the writer gets only str input")
}

fn sieve_cells(group_id: &str, mesh_um: f64, weight_g: Option<f64>) -> [String; 10] {
    let mut cells: [String; 10] = Default::default();
    cells[0] = group_id.to_owned();
    cells[1] = "sieve".to_owned();
    cells[2] = csv_number(mesh_um);
    cells[3] = optional_number(weight_g);
    cells
}

fn pipette_cells(group_id: &str, finer_pct: Option<f64>, row: &PipetteRow) -> [String; 10] {
    let mut cells: [String; 10] = Default::default();
    cells[0] = group_id.to_owned();
    cells[1] = "pipette".to_owned();
    cells[4] = optional_number(finer_pct);
    cells[5] = optional_number(row.size_um);
    cells[6] = optional_number(row.time_s);
    cells[7] = optional_number(row.depth_cm);
    cells[8] = optional_number(row.temp_c);
    cells[9] = optional_number(row.density_g_cm3);
    cells
}

/// The CSV text of one sample, as [`read_sieve_pipette_csv`] reads it.
pub fn write_sieve_pipette_csv(
    sieve_rows: &[SieveRow],
    pipette_rows: &[PipetteRow],
    group_id: &str,
) -> String {
    csv_text(
        sieve_rows
            .iter()
            .map(|r| sieve_cells(group_id, r.mesh_um, Some(r.weight_g)))
            .chain(
                pipette_rows
                    .iter()
                    .map(|r| pipette_cells(group_id, Some(r.finer_pct), r)),
            ),
    )
}

fn check_sizes(sizes: &[f64], name: &'static str) -> Result<(), SievePipetteError> {
    if sizes.is_empty() {
        return Err(SievePipetteError::SizesEmpty { name });
    }
    if sizes
        .iter()
        .enumerate()
        .any(|(i, a)| sizes[..i].iter().any(|b| a == b))
    {
        return Err(SievePipetteError::SizesDuplicate { name });
    }
    if let Some(&size) = sizes.iter().find(|&&d| d <= 0.0 || d.is_nan()) {
        return Err(SievePipetteError::SizeNotPositive { name, size });
    }
    Ok(())
}

/// Depth, temperature and particle density of a settling column, for
/// templates that give each pipette draw's settling time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Settling {
    pub depth_cm: Option<f64>,
    pub temp_c: Option<f64>,
    pub density_g_cm3: Option<f64>,
}

/// An empty template for `group_ids`: per sample the sieves from coarsest
/// to finest, the pan, and the pipette diameters from coarsest to finest.
/// With depth and temperature, pipette rows give the settling time instead
/// of the diameter.
///
/// # Errors
///
/// If `group_ids`, `meshes_um` or `pipette_diameters_um` is empty or holds
/// duplicates, a size is not positive, only one of depth and temperature is
/// given, a density is given without them, or the settling time cannot be
/// computed.
pub fn write_sieve_pipette_template(
    group_ids: &[String],
    meshes_um: &[f64],
    pipette_diameters_um: &[f64],
    settling: Settling,
) -> Result<String, SievePipetteError> {
    if group_ids.is_empty() {
        return Err(SievePipetteError::GroupIdsEmpty);
    }
    if group_ids
        .iter()
        .enumerate()
        .any(|(i, a)| group_ids[..i].contains(a))
    {
        return Err(SievePipetteError::GroupIdsDuplicate);
    }
    check_sizes(meshes_um, "meshes_um")?;
    check_sizes(pipette_diameters_um, "pipette_diameters_um")?;
    let column = match (settling.depth_cm, settling.temp_c) {
        (Some(depth_cm), Some(temp_c)) => Some((depth_cm, temp_c)),
        (None, None) => None,
        _ => return Err(SievePipetteError::DepthWithoutTemp),
    };
    if settling.density_g_cm3.is_some() && column.is_none() {
        return Err(SievePipetteError::DensityWithoutSettling);
    }

    let descending = |sizes: &[f64]| {
        let mut sorted = sizes.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        sorted
    };
    let draws = descending(pipette_diameters_um)
        .into_iter()
        .map(|diameter_um| {
            Ok(match column {
                None => PipetteRow {
                    size_um: Some(diameter_um),
                    ..PipetteRow::default()
                },
                Some((depth_cm, temp_c)) => {
                    let density = settling
                        .density_g_cm3
                        .unwrap_or(DEFAULT_PARTICLE_DENSITY_G_CM3);
                    PipetteRow {
                        time_s: Some(stokes::stokes_settling_time_s(
                            diameter_um,
                            depth_cm,
                            temp_c,
                            density,
                        )?),
                        depth_cm: Some(depth_cm),
                        temp_c: Some(temp_c),
                        density_g_cm3: Some(density),
                        ..PipetteRow::default()
                    }
                }
            })
        })
        .collect::<Result<Vec<PipetteRow>, SievePipetteError>>()?;
    let mut meshes = descending(meshes_um);
    meshes.push(0.0);

    Ok(csv_text(group_ids.iter().flat_map(|group_id| {
        meshes
            .iter()
            .map(|&mesh_um| sieve_cells(group_id, mesh_um, None))
            .chain(draws.iter().map(|row| pipette_cells(group_id, None, row)))
            .collect::<Vec<_>>()
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sieve(rows: &[(f64, f64)]) -> Vec<SieveRow> {
        rows.iter()
            .map(|&(mesh_um, weight_g)| SieveRow {
                mesh_um,
                weight_g,
                is_pan: false,
            })
            .collect()
    }

    fn draws(rows: &[(f64, f64)]) -> Vec<PipetteRow> {
        rows.iter()
            .map(|&(size_um, finer_pct)| PipetteRow {
                finer_pct,
                size_um: Some(size_um),
                ..PipetteRow::default()
            })
            .collect()
    }

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= 1e-12 * e.abs().max(1.0),
                "{actual:?} vs {expected:?}"
            );
        }
    }

    const STACK: [(f64, f64); 3] = [(250.0, 3.0), (63.0, 30.0), (0.0, 12.0)];

    #[test]
    fn sieve_weights_move_up_one_class_and_drop_the_residue() {
        let d = sieve_to_distribution(&sieve(&STACK)).unwrap();
        assert_eq!(d.classes_um, [63.0, 250.0]);
        close(&d.values, &[12.0 / 42.0 * 100.0, 30.0 / 42.0 * 100.0]);
    }

    #[test]
    fn a_flagged_pan_need_not_have_mesh_zero() {
        let mut rows = sieve(&[(250.0, 3.0), (63.0, 30.0), (1.0, 12.0)]);
        rows[2].is_pan = true;
        assert_eq!(
            sieve_to_distribution(&rows).unwrap().classes_um,
            [63.0, 250.0]
        );
        rows[2].is_pan = false;
        rows[1].is_pan = true;
        assert_eq!(
            sieve_to_distribution(&rows).unwrap_err().to_string(),
            "the row marked is_pan=True must have the smallest mesh_um (mesh_um=0 by \
             convention) so it sorts first; got mesh_um=63.0, but mesh_um=1.0 sorts first."
        );
    }

    #[test]
    fn sieve_errors() {
        let err = |rows: &[SieveRow]| sieve_to_distribution(rows).unwrap_err();
        assert_eq!(err(&[]), SievePipetteError::NoSieveRows);
        assert_eq!(
            err(&sieve(&[(63.0, 1.0), (63.0, 2.0), (0.0, 1.0)])),
            SievePipetteError::DuplicateMesh
        );
        assert_eq!(
            err(&sieve(&[(63.0, 1.0), (20.0, 2.0)])),
            SievePipetteError::NoPan
        );
        assert_eq!(err(&sieve(&[(0.0, 1.0)])), SievePipetteError::OnlyPan);
        assert_eq!(
            err(&sieve(&[(250.0, 5.0), (63.0, 0.0), (0.0, 0.0)])),
            SievePipetteError::ZeroWeights
        );
        let mut two_pans = sieve(&[(63.0, 1.0), (0.0, 1.0)]);
        two_pans.iter_mut().for_each(|r| r.is_pan = true);
        assert_eq!(err(&two_pans), SievePipetteError::SeveralPans);
    }

    #[test]
    fn pipette_draws_are_cumulative() {
        let d = pipette_to_distribution(&draws(&[(20.0, 60.0), (2.0, 25.0), (6.3, 40.0)])).unwrap();
        assert_eq!(d.classes_um, [2.0, 6.3, 20.0]);
        close(&d.values, &[25.0 / 0.6, 15.0 / 0.6, 20.0 / 0.6]);
    }

    #[test]
    fn pipette_diameter_from_stokes_with_python_density_default() {
        let raw = PipetteRow {
            finer_pct: 10.0,
            time_s: Some(28_800.0),
            depth_cm: Some(10.0),
            temp_c: Some(20.0),
            density_g_cm3: Some(0.0),
            ..PipetteRow::default()
        };
        let expected = stokes::stokes_settling_diameter_um(28_800.0, 10.0, 20.0, 2.65).unwrap();
        assert_eq!(resolve_pipette_diameter(&raw).unwrap(), expected);
    }

    #[test]
    fn pipette_errors() {
        let err = |rows: &[PipetteRow]| pipette_to_distribution(rows).unwrap_err().to_string();
        assert_eq!(err(&[]), "pipette rows must not be empty.");
        let ambiguous = PipetteRow {
            size_um: Some(2.0),
            time_s: Some(1.0),
            depth_cm: Some(1.0),
            temp_c: Some(20.0),
            ..PipetteRow::default()
        };
        assert!(err(&[ambiguous]).contains("ambiguous"));
        assert_eq!(
            err(&[PipetteRow::default()]),
            "pipette row needs either size_um, or time_s+depth_cm+temp_c."
        );
        assert_eq!(
            err(&draws(&[(2.0, 1.0), (2.0, 3.0)])),
            "duplicate resolved diameters in pipette rows."
        );
        assert_eq!(
            err(&draws(&[(16.0, 120.0)])),
            "pipette draw at 16.0 µm: finer_pct must be 0-100; got 120.0."
        );
        assert_eq!(
            err(&draws(&[(20.0, 10.0), (2.0, 15.0)])),
            "pipette finer_pct must not rise towards finer diameters; got 10.0 at 20.0 µm but \
             15.0 at 2.0 µm."
        );
        assert_eq!(
            err(&draws(&[(2.0, 0.0)])),
            "pipette finer_pct values are all zero."
        );
    }

    #[test]
    fn combine_splits_the_pan_on_either_basis() {
        let pipette = draws(&[(2.0, 3.0), (20.0, 8.0)]);
        let sample = combine_sieve_pipette(
            &sieve(&STACK),
            &pipette,
            PipetteBasis::Sample,
            OverlapStrategy::Reject,
        )
        .unwrap();
        assert_eq!(sample.classes_um, [2.0, 20.0, 63.0, 250.0]);
        let pan_pct = 12.0 / 45.0 * 100.0;
        let parts = [3.0, 5.0, pan_pct - 8.0, 30.0 / 45.0 * 100.0];
        let total: f64 = parts.iter().sum();
        close(&sample.values, &parts.map(|p| p / total * 100.0));

        let fines = combine_sieve_pipette(
            &sieve(&STACK),
            &draws(&[(2.0, 25.0), (20.0, 60.0)]),
            PipetteBasis::Fines,
            OverlapStrategy::Reject,
        )
        .unwrap();
        let pan_pct = 12.0 / 45.0 * 100.0;
        let parts = [
            0.25 * pan_pct,
            0.35 * pan_pct,
            0.40 * pan_pct,
            30.0 / 45.0 * 100.0,
        ];
        let total: f64 = parts.iter().sum();
        close(&fines.values, &parts.map(|p| p / total * 100.0));
    }

    #[test]
    fn combine_errors() {
        let combine = |pipette: &[(f64, f64)], basis, overlap| {
            combine_sieve_pipette(&sieve(&STACK), &draws(pipette), basis, overlap)
        };
        assert_eq!(
            combine(
                &[(2.0, 30.0)],
                PipetteBasis::Sample,
                OverlapStrategy::Reject
            )
            .unwrap_err()
            .to_string(),
            "pipette finer_pct at 2.0 µm (30.0) exceeds the pan's share of the sample \
             (26.666666666666668)."
        );
        assert!(
            combine(
                &[(63.0, 5.0)],
                PipetteBasis::Sample,
                OverlapStrategy::Reject
            )
            .unwrap_err()
            .to_string()
            .starts_with("pipette diameter range (up to 63.0 µm) overlaps")
        );
        let truncated = combine(
            &[(2.0, 3.0), (63.0, 8.0)],
            PipetteBasis::Sample,
            OverlapStrategy::Truncate,
        )
        .unwrap();
        assert_eq!(truncated.classes_um, [2.0, 63.0, 250.0]);
        assert_eq!(
            combine(
                &[(63.0, 5.0)],
                PipetteBasis::Sample,
                OverlapStrategy::Truncate
            )
            .unwrap_err(),
            SievePipetteError::AllOverlap {
                finest_mesh_um: 63.0
            }
        );
        assert_eq!(
            combine_sieve_pipette(
                &[],
                &draws(&[(2.0, 1.0)]),
                PipetteBasis::Sample,
                OverlapStrategy::Reject
            )
            .unwrap_err(),
            SievePipetteError::EmptyRows
        );
    }

    #[test]
    fn resolve_picks_the_method() {
        let (s, p) = (sieve(&STACK), draws(&[(2.0, 3.0)]));
        let method = |s: &[SieveRow], p: &[PipetteRow]| {
            resolve_distribution(s, p, PipetteBasis::Sample, OverlapStrategy::Reject)
                .unwrap()
                .map(|(_, m)| m)
        };
        assert_eq!(method(&s, &p), Some(Method::Combined));
        assert_eq!(method(&s, &[]), Some(Method::Sieve));
        assert_eq!(method(&[], &p), Some(Method::Pipette));
        assert_eq!(method(&[], &[]), None);
    }

    #[test]
    fn parses_the_python_option_names() {
        assert_eq!("fines".parse(), Ok(PipetteBasis::Fines));
        assert_eq!("truncate".parse(), Ok(OverlapStrategy::Truncate));
        assert_eq!(
            "Fines".parse::<PipetteBasis>().unwrap_err().to_string(),
            "Unknown pipette_basis \"Fines\"; expected \"sample\" or \"fines\"."
        );
        assert!("foo".parse::<OverlapStrategy>().is_err());
    }

    const HEADER: &str =
        "group_id,type,mesh_um,weight_g,finer_pct,size_um,time_s,depth_cm,temp_c,density_g_cm3\n";

    fn read(body: &str) -> Result<Vec<CsvSample>, SievePipetteError> {
        read_sieve_pipette_csv(
            format!("{HEADER}{body}").as_bytes(),
            "test.csv",
            PipetteBasis::Sample,
            OverlapStrategy::Reject,
        )
    }

    fn read_message(content: &str) -> String {
        read_sieve_pipette_csv(
            content.as_bytes(),
            "test.csv",
            PipetteBasis::Sample,
            OverlapStrategy::Reject,
        )
        .unwrap_err()
        .to_string()
    }

    #[test]
    fn reads_samples_in_the_order_their_groups_appear() {
        let samples = read(
            "S2,sieve,250,3.0,,,,,,\nS1,pipette,,,8.0,20,,,,\nS2,sieve,63,30.0,,,,,,\n\
             S2,sieve,0,12.0,,,,,,\n,pipette,,,5.0,2,,,,\n",
        )
        .unwrap();
        let ids: Vec<&str> = samples.iter().map(|s| s.group_id.as_str()).collect();
        assert_eq!(ids, ["S2", "S1", "sample_6"]);
        assert_eq!(samples[0].method, Method::Sieve);
        assert_eq!(samples[0].distribution.classes_um, [63.0, 250.0]);
        assert_eq!(samples[0].oversize_excluded_weight_g, Some(3.0));
        assert_eq!(samples[0].sieve_rows[2].0.as_deref(), Some("S2"));
        assert!(samples[0].sieve_rows[2].1.is_pan);
        assert_eq!(samples[1].method, Method::Pipette);
        assert_eq!(samples[2].pipette_rows[0].0, None);
    }

    #[test]
    fn short_rows_read_as_if_the_trailing_cells_were_empty() {
        // Regression for #108: Python's DictReader filled them with None.
        let samples = read("S1,sieve,63,30.0\nS1,sieve,0,12.0\nS1,pipette,,,8.0,20\n").unwrap();
        assert_eq!(samples[0].method, Method::Combined);
        assert_eq!(samples[0].distribution.classes_um, [20.0, 63.0]);
    }

    #[test]
    fn reads_quoted_cells_crlf_and_the_later_of_two_equal_columns() {
        let content = "group_id,type,weight_g,finer_pct,mesh_um,mesh_um\r\n\
                       \"S,1\",Sieve , 30 ,,1,63\r\n\"S,1\",sieve,12,,,\r\n";
        let samples = read_sieve_pipette_csv(
            content.as_bytes(),
            "test.csv",
            PipetteBasis::Sample,
            OverlapStrategy::Reject,
        )
        .unwrap();
        assert_eq!(samples[0].group_id, "S,1");
        assert_eq!(samples[0].distribution.classes_um, [63.0]);
    }

    #[test]
    fn csv_errors_carry_the_python_messages() {
        assert_eq!(read_message(""), "No header row found in test.csv.");
        assert_eq!(
            read_message(&format!("\n{HEADER}")),
            "test.csv is missing required column(s): group_id, type, weight_g, finer_pct."
        );
        assert_eq!(
            read_message("group_id,type,weight_g\n"),
            "test.csv is missing required column(s): finer_pct."
        );
        assert_eq!(read_message(HEADER), "No data rows found in test.csv.");
        assert_eq!(
            read_sieve_pipette_csv(
                b"\xff",
                "test.csv",
                PipetteBasis::Sample,
                OverlapStrategy::Reject
            )
            .unwrap_err()
            .to_string(),
            "test.csv is not valid UTF-8 (byte 0)."
        );
        let row_error = |body: &str| read(body).unwrap_err().to_string();
        assert_eq!(
            row_error(
                "S1,sieve,63,30,,,,,,\nS1,sieve,63,5,,,,,,\nS1,sieve,0,1,,,,,,\nS1,x,,,,,,,,\n"
            ),
            "row 5: unknown type 'x'; expected 'sieve' or 'pipette'."
        );
        assert_eq!(
            row_error("S1,sieve,\"63,5\",30,,,,,,\n"),
            "row 2: mesh_um must be a number; got '63,5'."
        );
        assert_eq!(
            row_error("S1,sieve,63,,,,,,,\n"),
            "row 2: weight_g is required."
        );
        assert_eq!(
            row_error("S1,sieve,0,-5,,,,,,\n"),
            "row 2: weight_g must not be negative; got -5.0."
        );
        assert_eq!(
            row_error("S1,sieve,0,5,1,,,,,\n"),
            "row 2: sieve rows take weight_g, not finer_pct."
        );
        assert_eq!(
            row_error("S1,pipette,,5,1,2,,,,\n"),
            "row 2: pipette rows take finer_pct, not weight_g."
        );
        assert_eq!(
            row_error("S1,pipette,,,,2,,,,\n"),
            "row 2: finer_pct is required."
        );
        assert_eq!(
            row_error("S1,pipette,,,120,2,,,,\n"),
            "row 2: finer_pct must be 0-100; got 120.0."
        );
    }

    #[test]
    fn writes_whole_numbers_without_a_decimal_point() {
        assert_eq!(csv_number(2000.0), "2000");
        assert_eq!(csv_number(-0.0), "0");
        assert_eq!(csv_number(0.13), "0.13");
        assert_eq!(csv_number(1e16), "1e+16");
        assert_eq!(csv_number(f64::NAN), "nan");
        assert_eq!(csv_number(f64::NEG_INFINITY), "-inf");
        let text = write_sieve_pipette_csv(
            &[SieveRow {
                mesh_um: 63.0,
                weight_g: 30.5,
                is_pan: false,
            }],
            &draws(&[(20.0, 8.0)]),
            "S \"1\"",
        );
        assert_eq!(
            text,
            format!(
                "{HEADER}\"S \"\"1\"\"\",sieve,63,30.5,,,,,,\n\"S \"\"1\"\"\",pipette,,,8,20,,,,\n"
            )
        );
        let back = read_sieve_pipette_csv(
            text.as_bytes(),
            "x",
            PipetteBasis::Sample,
            OverlapStrategy::Reject,
        );
        assert_eq!(back.unwrap_err(), SievePipetteError::NoPan);
    }

    #[test]
    fn writes_templates_coarsest_first() {
        let ids = ["S1".to_owned(), "S2".to_owned()];
        let text = write_sieve_pipette_template(
            &ids[..1],
            &[63.0, 250.0],
            &[2.0, 20.0],
            Settling::default(),
        )
        .unwrap();
        assert_eq!(
            text,
            format!(
                "{HEADER}S1,sieve,250,,,,,,,\nS1,sieve,63,,,,,,,\nS1,sieve,0,,,,,,,\n\
                 S1,pipette,,,,20,,,,\nS1,pipette,,,,2,,,,\n"
            )
        );
        let settling = Settling {
            depth_cm: Some(10.0),
            temp_c: Some(20.0),
            density_g_cm3: None,
        };
        let timed = write_sieve_pipette_template(&ids, &[63.0], &[2.0], settling).unwrap();
        let time = stokes::stokes_settling_time_s(2.0, 10.0, 20.0, 2.65).unwrap();
        assert!(timed.contains(&format!(
            "S2,pipette,,,,,{},10,20,2.65\n",
            py_float_repr(time)
        )));
    }

    #[test]
    fn template_errors() {
        let ids = ["S1".to_owned()];
        let err = |ids: &[String], meshes: &[f64], diameters: &[f64], settling| {
            write_sieve_pipette_template(ids, meshes, diameters, settling)
                .unwrap_err()
                .to_string()
        };
        let none = Settling::default();
        assert_eq!(
            err(&[], &[63.0], &[2.0], none),
            "group_ids must not be empty."
        );
        assert_eq!(
            err(&["a".to_owned(), "a".to_owned()], &[63.0], &[2.0], none),
            "group_ids holds duplicates."
        );
        assert_eq!(err(&ids, &[], &[2.0], none), "meshes_um must not be empty.");
        assert_eq!(
            err(&ids, &[63.0, 63.0], &[2.0], none),
            "meshes_um holds duplicate sizes."
        );
        assert_eq!(
            err(&ids, &[63.0], &[-2.0], none),
            "pipette_diameters_um must be positive; got -2.0."
        );
        let depth_only = Settling {
            depth_cm: Some(10.0),
            ..none
        };
        assert_eq!(
            err(&ids, &[63.0], &[2.0], depth_only),
            "depth_cm and temp_c must be given together."
        );
        let density_only = Settling {
            density_g_cm3: Some(2.7),
            ..none
        };
        assert_eq!(
            err(&ids, &[63.0], &[2.0], density_only),
            "density_g_cm3 needs depth_cm and temp_c."
        );
    }
}
