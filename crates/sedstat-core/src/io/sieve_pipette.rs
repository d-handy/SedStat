//! Sieve weights and pipette draws converted into a grain-size distribution.
//!
//! The methods and the CSV template are described in
//! `sedstat.io.sieve_pipette`.

use std::fmt;
use std::str::FromStr;

use super::python_text::py_float_repr;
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
}
