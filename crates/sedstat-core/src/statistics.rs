//! Grain size statistics with the five methods of Blott & Pye (2001), Table II.
//!
//! [`compute_all`] and [`compute_percentile`] validate and normalise a
//! distribution; the method functions expect values already normalised to
//! sum to 100.

use std::fmt;
use std::str::FromStr;

use crate::classification::{Measure, Scheme, classify};
use crate::fractions::{self, Fractions};
use crate::percentiles::{
    self, PercentileError, PercentileInterpolation, Percentiles, interp, phi,
};

// Instrument exports rarely sum to exactly 100 % (vendor rounding, a partly
// obscured run). A total outside this band usually means a unit mismatch or
// a corrupt export, so it is rejected rather than rescaled.
const TOTAL_TOLERANCE_PCT: f64 = 10.0;

#[derive(Debug, Clone, PartialEq)]
pub enum StatisticsError {
    LengthMismatch {
        first: &'static str,
        second: &'static str,
    },
    CumulEmpty,
    EmptyValues,
    NonFinite {
        name: &'static str,
        index: usize,
        value: f64,
    },
    NegativeValues,
    ZeroSum,
    TotalOutOfRange {
        total: f64,
    },
    ClassesLength {
        classes: usize,
        values: usize,
    },
    NotIncreasing,
    NotPositive,
    FinestLowerInvalid {
        value: f64,
    },
    FinestLowerNotBelow {
        value: f64,
        upper: f64,
    },
    FinestLowerWithBoundaries,
    UnknownInterpolation(String),
    UnknownMidpoint(String),
}

impl fmt::Display for StatisticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { first, second } => {
                write!(f, "{first} and {second} must have the same length.")
            }
            Self::CumulEmpty => write!(f, "cumul is empty."),
            Self::EmptyValues => write!(f, "values must not be empty."),
            Self::NonFinite { name, index, value } => {
                write!(
                    f,
                    "{name} must be finite; found {value:?} at index {index}."
                )
            }
            Self::NegativeValues => write!(f, "values must not contain negative numbers."),
            Self::ZeroSum => write!(f, "values sum to zero."),
            Self::TotalOutOfRange { total } => {
                write!(
                    f,
                    "values sum to {total:.2}; expected 100 ± {TOTAL_TOLERANCE_PCT:.0}. \
                     Normalize your data before passing it to compute_all()."
                )
            }
            Self::ClassesLength { classes, values } => write!(
                f,
                "classes_um length ({classes}) must equal len(values) ({values}) \
                 or len(values)+1 ({}).",
                values + 1
            ),
            Self::NotIncreasing => write!(
                f,
                "classes_um must be strictly increasing (ascending class boundaries); \
                 found a non-increasing step."
            ),
            Self::NotPositive => write!(
                f,
                "classes_um must be strictly positive; grain size in µm cannot be \
                 zero or negative. Use a small positive lower bound (e.g. 0.01) \
                 instead of 0 for an open-ended finest class."
            ),
            Self::FinestLowerInvalid { value } => write!(
                f,
                "finest_lower_um must be finite and positive; found {value:?}."
            ),
            Self::FinestLowerNotBelow { value, upper } => write!(
                f,
                "finest_lower_um ({value}) must be below the upper bound of the \
                 finest class ({upper})."
            ),
            Self::FinestLowerWithBoundaries => write!(
                f,
                "finest_lower_um cannot be combined with len(values)+1 class \
                 boundaries; classes_um[0] already is the lower boundary of the \
                 finest class."
            ),
            Self::UnknownInterpolation(name) => {
                write!(f, "Unknown percentile interpolation {name:?}.")
            }
            Self::UnknownMidpoint(name) => write!(f, "Unknown arithmetic midpoint {name:?}."),
        }
    }
}

impl std::error::Error for StatisticsError {}

impl From<PercentileError> for StatisticsError {
    fn from(e: PercentileError) -> Self {
        match e {
            PercentileError::Empty => Self::CumulEmpty,
            PercentileError::LengthMismatch => Self::LengthMismatch {
                first: "cumul",
                second: "boundaries_um",
            },
            PercentileError::UnknownInterpolation(name) => Self::UnknownInterpolation(name),
        }
    }
}

/// Class midpoint used by the arithmetic method of moments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithmeticMidpoint {
    /// Mean of the two class boundaries, as in Blott & Pye (2001).
    Arithmetic,
    /// Geometric mean of the two class boundaries, the logarithmic centre
    /// the Beckman Coulter LS 13 320 software uses.
    Logarithmic,
}

impl FromStr for ArithmeticMidpoint {
    type Err = StatisticsError;

    /// Parses the member name of the Python `ArithmeticMidpoint`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ARITHMETIC" => Ok(Self::Arithmetic),
            "LOGARITHMIC" => Ok(Self::Logarithmic),
            _ => Err(StatisticsError::UnknownMidpoint(s.to_string())),
        }
    }
}

/// Result of one of the three moment methods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MomentStats {
    pub mean: f64,
    pub std: f64,
    pub skewness: f64,
    pub kurtosis: f64,
}

/// Result of one of the two Folk & Ward graphical methods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FolkWardStats {
    pub mean: f64,
    pub std: f64,
    pub skewness: f64,
    pub kurtosis: f64,
}

/// `numerator / denominator`, or NaN when the spread in the denominator is
/// zero (a single-class distribution) instead of a signed infinity.
fn safe_ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 {
        f64::NAN
    } else {
        numerator / denominator
    }
}

fn check_moment_input(midpoints: &[f64], values: &[f64]) -> Result<(), StatisticsError> {
    if midpoints.len() != values.len() {
        return Err(StatisticsError::LengthMismatch {
            first: "midpoints",
            second: "values",
        });
    }
    Ok(())
}

/// Sum of `f * (m - centre)^power` over all classes.
fn central_sum(midpoints: &[f64], values: &[f64], centre: f64, power: f64) -> f64 {
    midpoints
        .iter()
        .zip(values)
        .map(|(&m, &f)| f * (m - centre).powf(power))
        .sum()
}

/// Whether all weight sits on one midpoint. The spread is then exactly
/// zero, but computing it leaves rounding noise that turns skewness and
/// kurtosis into ±1 and 1 instead of NaN.
fn single_midpoint(midpoints: &[f64], values: &[f64]) -> bool {
    let mut occupied = midpoints
        .iter()
        .zip(values)
        .filter(|&(_, &f)| f != 0.0)
        .map(|(&m, _)| m);
    match occupied.next() {
        Some(first) => occupied.all(|m| m == first),
        None => false,
    }
}

/// Mean, standard deviation, skewness and kurtosis of `midpoints` weighted by `values`.
fn moments(midpoints: &[f64], values: &[f64]) -> (f64, f64, f64, f64) {
    let mean = midpoints
        .iter()
        .zip(values)
        .map(|(&m, &f)| f * m)
        .sum::<f64>()
        / 100.0;
    if mean.is_finite() && single_midpoint(midpoints, values) {
        return (mean, 0.0, f64::NAN, f64::NAN);
    }
    let std = (central_sum(midpoints, values, mean, 2.0) / 100.0).sqrt();
    let skewness = safe_ratio(
        central_sum(midpoints, values, mean, 3.0),
        100.0 * std.powf(3.0),
    );
    let kurtosis = safe_ratio(
        central_sum(midpoints, values, mean, 4.0),
        100.0 * std.powf(4.0),
    );
    (mean, std, skewness, kurtosis)
}

/// Arithmetic method of moments (Table IIa), on arithmetic class midpoints in µm.
pub fn moments_arithmetic(
    midpoints_um: &[f64],
    values: &[f64],
) -> Result<MomentStats, StatisticsError> {
    check_moment_input(midpoints_um, values)?;
    let (mean, std, skewness, kurtosis) = moments(midpoints_um, values);
    Ok(MomentStats {
        mean,
        std,
        skewness,
        kurtosis,
    })
}

/// Geometric method of moments (Table IIb), on geometric class midpoints in µm.
///
/// Mean and standard deviation are returned in µm (back-transformed from ln).
pub fn moments_geometric(
    midpoints_um: &[f64],
    values: &[f64],
) -> Result<MomentStats, StatisticsError> {
    check_moment_input(midpoints_um, values)?;
    let ln_m: Vec<f64> = midpoints_um.iter().map(|m| m.ln()).collect();
    let mean = (ln_m.iter().zip(values).map(|(&l, &f)| f * l).sum::<f64>() / 100.0).exp();
    if mean.is_finite() && single_midpoint(midpoints_um, values) {
        return Ok(MomentStats {
            mean,
            std: 1.0,
            skewness: f64::NAN,
            kurtosis: f64::NAN,
        });
    }
    let ln_mean = mean.ln();
    let ln_std = (central_sum(&ln_m, values, ln_mean, 2.0) / 100.0).sqrt();
    Ok(MomentStats {
        mean,
        std: ln_std.exp(),
        skewness: safe_ratio(
            central_sum(&ln_m, values, ln_mean, 3.0),
            100.0 * ln_std.powf(3.0),
        ),
        kurtosis: safe_ratio(
            central_sum(&ln_m, values, ln_mean, 4.0),
            100.0 * ln_std.powf(4.0),
        ),
    })
}

/// Logarithmic method of moments (Table IIc), on class midpoints in phi.
pub fn moments_logarithmic(
    midpoints_phi: &[f64],
    values: &[f64],
) -> Result<MomentStats, StatisticsError> {
    check_moment_input(midpoints_phi, values)?;
    let (mean, std, skewness, kurtosis) = moments(midpoints_phi, values);
    Ok(MomentStats {
        mean,
        std,
        skewness,
        kurtosis,
    })
}

/// The percentiles the Folk & Ward measures use.
const FOLK_WARD_PERCENTILES: [f64; 7] = [5.0, 16.0, 25.0, 50.0, 75.0, 84.0, 95.0];

/// Phi values at [`FOLK_WARD_PERCENTILES`], interpolated in phi.
fn folk_ward_phi(
    cumul: &[f64],
    phi: &[f64],
    second: &'static str,
) -> Result<[f64; 7], StatisticsError> {
    if cumul.is_empty() {
        return Err(StatisticsError::CumulEmpty);
    }
    if cumul.len() != phi.len() {
        return Err(StatisticsError::LengthMismatch {
            first: "cumul",
            second,
        });
    }
    Ok(FOLK_WARD_PERCENTILES.map(|pct| interp(pct, cumul, phi)))
}

/// Folk & Ward (1957) graphical measures in phi (Table IId).
///
/// `phi` holds the class boundaries in phi matching the cumulative
/// percentages in `cumul`, fine to coarse.
pub fn folk_ward_logarithmic(cumul: &[f64], phi: &[f64]) -> Result<FolkWardStats, StatisticsError> {
    Ok(folk_ward_log_from(folk_ward_phi(cumul, phi, "phi")?))
}

/// Folk & Ward phi measures from P5, P16, P25, P50, P75, P84 and P95 in phi.
fn folk_ward_log_from([p5, p16, p25, p50, p75, p84, p95]: [f64; 7]) -> FolkWardStats {
    FolkWardStats {
        mean: (p16 + p50 + p84) / 3.0,
        std: (p16 - p84) / 4.0 + (p5 - p95) / 6.6,
        skewness: safe_ratio(p16 + p84 - 2.0 * p50, 2.0 * (p16 - p84))
            + safe_ratio(p5 + p95 - 2.0 * p50, 2.0 * (p5 - p95)),
        kurtosis: safe_ratio(p5 - p95, 2.44 * (p25 - p75)),
    }
}

/// Folk & Ward graphical measures on natural logs of µm percentiles (Table IIe).
///
/// Percentiles are interpolated in phi, as in [`folk_ward_logarithmic`],
/// and converted to µm before taking logs. The skewness sign is reversed
/// relative to the phi method: positive means a coarse tail.
pub fn folk_ward_geometric(cumul: &[f64], um: &[f64]) -> Result<FolkWardStats, StatisticsError> {
    let phi_curve: Vec<f64> = um.iter().map(|&d| phi(d)).collect();
    Ok(folk_ward_geo_from(folk_ward_phi(cumul, &phi_curve, "um")?))
}

/// Folk & Ward geometric measures from the same percentiles as
/// [`folk_ward_log_from`], in phi.
fn folk_ward_geo_from(percentiles_phi: [f64; 7]) -> FolkWardStats {
    let [l5, l16, l25, l50, l75, l84, l95] = percentiles_phi.map(|p| (1000.0 * 2f64.powf(-p)).ln());
    FolkWardStats {
        mean: ((l16 + l50 + l84) / 3.0).exp(),
        std: ((l84 - l16) / 4.0 + (l95 - l5) / 6.6).exp(),
        skewness: safe_ratio(l16 + l84 - 2.0 * l50, 2.0 * (l84 - l16))
            + safe_ratio(l5 + l95 - 2.0 * l50, 2.0 * (l95 - l5)),
        kurtosis: safe_ratio(l95 - l5, 2.44 * (l75 - l25)),
    }
}

/// All five methods, the percentiles, the fractions and the class names of
/// one distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct Statistics {
    /// The input values normalised to sum to 100.
    pub values: Vec<f64>,
    pub arithmetic: MomentStats,
    pub geometric: MomentStats,
    pub logarithmic: MomentStats,
    pub folk_ward_log: FolkWardStats,
    pub folk_ward_geo: FolkWardStats,
    pub percentiles: Percentiles,
    pub fractions: Fractions,
    /// Lower boundary in µm of the finest class.
    pub finest_lower_um: f64,
    /// Whether `finest_lower_um` comes from the default rule of
    /// [`compute_all`] while the finest class holds material, so that the
    /// statistics depend on it.
    pub finest_lower_assumed: bool,
    /// Textural class names under the requested scheme, keyed as in
    /// `GrainSizeResult.descriptions`; `None` where the statistic is NaN.
    pub descriptions: Vec<(&'static str, Option<&'static str>)>,
}

fn validate(classes_um: &[f64], values: &[f64]) -> Result<(), StatisticsError> {
    if values.is_empty() {
        return Err(StatisticsError::EmptyValues);
    }
    for (name, xs) in [("values", values), ("classes_um", classes_um)] {
        if let Some((index, &value)) = xs.iter().enumerate().find(|(_, x)| !x.is_finite()) {
            return Err(StatisticsError::NonFinite { name, index, value });
        }
    }
    if values.iter().any(|&v| v < 0.0) {
        return Err(StatisticsError::NegativeValues);
    }
    let total: f64 = values.iter().sum();
    if total == 0.0 {
        return Err(StatisticsError::ZeroSum);
    }
    let band = (100.0 - TOTAL_TOLERANCE_PCT)..=(100.0 + TOTAL_TOLERANCE_PCT);
    if !band.contains(&total) {
        return Err(StatisticsError::TotalOutOfRange { total });
    }
    let n = values.len();
    if classes_um.len() != n && classes_um.len() != n + 1 {
        return Err(StatisticsError::ClassesLength {
            classes: classes_um.len(),
            values: n,
        });
    }
    if classes_um.windows(2).any(|w| w[1] <= w[0]) {
        return Err(StatisticsError::NotIncreasing);
    }
    // The geometric and logarithmic methods take logs of the boundaries; a
    // literal 0 for an open-ended finest class would give -inf or NaN.
    if classes_um.iter().any(|&c| c <= 0.0) {
        return Err(StatisticsError::NotPositive);
    }
    Ok(())
}

/// Validated `values` scaled to sum to exactly 100.
fn normalised(classes_um: &[f64], values: &[f64]) -> Result<Vec<f64>, StatisticsError> {
    validate(classes_um, values)?;
    let total: f64 = values.iter().sum();
    Ok(values.iter().map(|&v| v / total * 100.0).collect())
}

fn check_finest_lower(
    classes_um: &[f64],
    n: usize,
    finest_lower_um: Option<f64>,
) -> Result<(), StatisticsError> {
    let Some(value) = finest_lower_um else {
        return Ok(());
    };
    if classes_um.len() == n + 1 {
        return Err(StatisticsError::FinestLowerWithBoundaries);
    }
    if !value.is_finite() || value <= 0.0 {
        return Err(StatisticsError::FinestLowerInvalid { value });
    }
    if value >= classes_um[0] {
        return Err(StatisticsError::FinestLowerNotBelow {
            value,
            upper: classes_um[0],
        });
    }
    Ok(())
}

/// Lower and upper boundary in µm of each of the `n` classes.
///
/// `classes_um` holds either `n + 1` boundaries or `n` upper bounds. With
/// upper bounds only, the lower boundary of the first class is
/// `finest_lower_um` if given. Otherwise the first class is assumed to have
/// the width ratio of the second, and a single class is taken as one phi
/// unit wide (lower bound half the upper), as for one sieve plus the pan.
fn class_bounds_um(
    classes_um: &[f64],
    n: usize,
    finest_lower_um: Option<f64>,
) -> (Vec<f64>, Vec<f64>) {
    if classes_um.len() == n + 1 {
        return (classes_um[..n].to_vec(), classes_um[1..].to_vec());
    }
    let upper = classes_um.to_vec();
    let first_lower = match finest_lower_um {
        Some(value) => value,
        None if upper.len() < 2 => upper[0] / 2.0,
        None => upper[0] * upper[0] / upper[1],
    };
    let mut lower = Vec::with_capacity(n);
    lower.push(first_lower);
    lower.extend_from_slice(&upper[..n - 1]);
    (lower, upper)
}

/// Running sum of `values`.
fn cumulative(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .scan(0.0, |acc, &v| {
            *acc += v;
            Some(*acc)
        })
        .collect()
}

/// Cumulative curve and matching boundaries in µm over the occupied
/// classes, from 0 % on the lower bound of the first occupied class to
/// exactly 100 % on the upper bound of the last. `values` must be
/// normalised.
///
/// Without the 0 % point, interpolation clamps every percentile at or
/// below the first class's share to its upper bound instead of
/// interpolating inside the class. Empty classes at either end are left
/// out so that P0 and P100 are the finest and coarsest occupied bounds
/// whatever the rounding of the total.
fn anchored_curve(lower: &[f64], upper: &[f64], values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let first = values.iter().position(|&v| v > 0.0).unwrap_or(0);
    let last = values
        .iter()
        .rposition(|&v| v > 0.0)
        .unwrap_or(values.len() - 1);
    let mut cumul = vec![0.0];
    cumul.extend(cumulative(&values[first..=last]));
    if let Some(end) = cumul.last_mut() {
        *end = 100.0;
    }
    let mut um = vec![lower[first]];
    um.extend_from_slice(&upper[first..=last]);
    (cumul, um)
}

/// Grain diameter in µm at percentile `pct` (0–100) of a distribution.
///
/// Takes the same `classes_um`, `values` and `finest_lower_um` as
/// [`compute_all`], validates and normalises them, and is not limited to the
/// fixed P5–P95 set.
pub fn compute_percentile(
    classes_um: &[f64],
    values: &[f64],
    pct: f64,
    finest_lower_um: Option<f64>,
    interpolation: PercentileInterpolation,
) -> Result<f64, StatisticsError> {
    let values = normalised(classes_um, values)?;
    check_finest_lower(classes_um, values.len(), finest_lower_um)?;
    let (lower, upper) = class_bounds_um(classes_um, values.len(), finest_lower_um);
    let (cumul, um) = anchored_curve(&lower, &upper, &values);
    Ok(percentiles::compute_percentile(
        &cumul,
        &um,
        pct,
        interpolation,
    )?)
}

/// Class names of the Folk & Ward and moment statistics, in the key order of
/// `GrainSizeResult.descriptions`.
fn descriptions(
    fw_log: &FolkWardStats,
    fw_geo: &FolkWardStats,
    geo: &MomentStats,
    log: &MomentStats,
    scheme: Scheme,
) -> Vec<(&'static str, Option<&'static str>)> {
    use Measure::*;
    [
        ("mean_wentworth", MeanWentworthPhi, fw_log.mean),
        ("fw_log_sorting", SortingFwLog, fw_log.std),
        ("fw_log_skewness", SkewnessFwLog, fw_log.skewness),
        ("fw_log_kurtosis", KurtosisFwLog, fw_log.kurtosis),
        ("fw_geo_mean_wentworth", MeanWentworthUm, fw_geo.mean),
        ("fw_geo_sorting", SortingFwGeo, fw_geo.std),
        ("fw_geo_skewness", SkewnessFwGeo, fw_geo.skewness),
        ("fw_geo_kurtosis", KurtosisFwGeo, fw_geo.kurtosis),
        ("geo_sorting", SortingMomentsGeo, geo.std),
        ("geo_skewness", SkewnessMomentsGeo, geo.skewness),
        ("geo_kurtosis", KurtosisMomentsGeo, geo.kurtosis),
        ("log_sorting", SortingMomentsLog, log.std),
        ("log_skewness", SkewnessMomentsLog, log.skewness),
        ("log_kurtosis", KurtosisMomentsLog, log.kurtosis),
    ]
    .into_iter()
    .map(|(key, measure, value)| (key, classify(measure, value, scheme)))
    .collect()
}

/// All five methods, the percentiles, the fractions and the textural class
/// names of a distribution.
///
/// `classes_um` holds `n + 1` increasing class boundaries or `n` upper
/// bounds in µm; `values` holds `n` percentages summing to 100 ± 10.
/// `scheme` sets the silt/sand boundary of the fractions and the class names.
///
/// With upper bounds only, `finest_lower_um` sets the lower boundary of the
/// finest class. Without it, the boundary is assumed as in
/// `class_bounds_um`, and fractions with a limit inside that class are NaN.
///
/// `interpolation` sets the size axis within a class for the percentiles,
/// the Folk & Ward measures and the fractions; `midpoint` sets the class
/// midpoint of the arithmetic method of moments.
pub fn compute_all(
    classes_um: &[f64],
    values: &[f64],
    scheme: Scheme,
    finest_lower_um: Option<f64>,
    interpolation: PercentileInterpolation,
    midpoint: ArithmeticMidpoint,
) -> Result<Statistics, StatisticsError> {
    let values = normalised(classes_um, values)?;
    check_finest_lower(classes_um, values.len(), finest_lower_um)?;
    let (lower, upper) = class_bounds_um(classes_um, values.len(), finest_lower_um);
    let mid_um: Vec<f64> = lower
        .iter()
        .zip(&upper)
        .map(|(&l, &u)| (l * u).sqrt())
        .collect();
    // Blott & Pye's arithmetic method needs arithmetic midpoints; using the
    // geometric ones is a 1.5 % error against GRADISTAT v9.1.
    let mid_um_arith: Vec<f64> = match midpoint {
        ArithmeticMidpoint::Arithmetic => lower
            .iter()
            .zip(&upper)
            .map(|(&l, &u)| (l + u) / 2.0)
            .collect(),
        ArithmeticMidpoint::Logarithmic => mid_um.clone(),
    };
    let mid_phi: Vec<f64> = mid_um.iter().map(|&m| phi(m)).collect();
    let (cumul, um) = anchored_curve(&lower, &upper, &values);
    let phi_curve: Vec<f64> = um.iter().map(|&d| phi(d)).collect();
    let geometric = moments_geometric(&mid_um, &values)?;
    let logarithmic = moments_logarithmic(&mid_phi, &values)?;
    let folk_ward_percentiles =
        FOLK_WARD_PERCENTILES.map(|pct| interpolation.phi_at(pct, &cumul, &um, &phi_curve));
    let folk_ward_log = folk_ward_log_from(folk_ward_percentiles);
    let folk_ward_geo = folk_ward_geo_from(folk_ward_percentiles);
    // The lower boundary of the finest class is known if it was given, or
    // irrelevant if that class is empty; otherwise it is assumed.
    let start_known =
        classes_um.len() == values.len() + 1 || finest_lower_um.is_some() || values[0] <= 0.0;
    let fractions = fractions::fractions_from_curve(
        &cumul,
        &um,
        start_known,
        scheme.silt_sand_boundary(),
        interpolation,
    );
    Ok(Statistics {
        arithmetic: moments_arithmetic(&mid_um_arith, &values)?,
        descriptions: descriptions(
            &folk_ward_log,
            &folk_ward_geo,
            &geometric,
            &logarithmic,
            scheme,
        ),
        geometric,
        logarithmic,
        folk_ward_log,
        folk_ward_geo,
        percentiles: percentiles::compute_percentiles(&cumul, &um, interpolation)?,
        fractions,
        finest_lower_um: lower[0],
        finest_lower_assumed: !start_known,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERP_PHI: PercentileInterpolation = PercentileInterpolation::Phi;
    const ARITH: ArithmeticMidpoint = ArithmeticMidpoint::Arithmetic;

    const MID_UM: [f64; 4] = [93.75, 187.5, 375.0, 750.0];
    const VALUES: [f64; 4] = [10.0, 30.0, 40.0, 20.0];

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs()
    }

    #[test]
    fn arithmetic_moments_match_hand_calculation() {
        // mean = (937.5 + 5625 + 15000 + 15000) / 100
        let m = moments_arithmetic(&MID_UM, &VALUES).unwrap();
        assert!(close(m.mean, 365.625, 1e-15), "{m:?}");
        let var: f64 = MID_UM
            .iter()
            .zip(VALUES)
            .map(|(x, f)| f * (x - 365.625) * (x - 365.625))
            .sum::<f64>()
            / 100.0;
        assert!(close(m.std, var.sqrt(), 1e-14), "{m:?}");
    }

    #[test]
    fn geometric_moments_of_a_symmetric_log_distribution() {
        // Symmetric in ln about 250 µm: mean 250, zero skewness.
        let mid = [125.0, 250.0, 500.0];
        let m = moments_geometric(&mid, &[25.0, 50.0, 25.0]).unwrap();
        assert!(close(m.mean, 250.0, 1e-14), "{m:?}");
        assert!(m.skewness.abs() < 1e-12, "{m:?}");
        // ln std = ln 2 * sqrt(0.5)
        assert!(
            close(m.std, (2f64.ln() * 0.5f64.sqrt()).exp(), 1e-14),
            "{m:?}"
        );
    }

    #[test]
    fn logarithmic_moments_use_phi_values_directly() {
        let phi = [3.0, 2.0, 1.0];
        let m = moments_logarithmic(&phi, &[25.0, 50.0, 25.0]).unwrap();
        assert!(close(m.mean, 2.0, 1e-15), "{m:?}");
        assert!(close(m.std, 0.5f64.sqrt(), 1e-15), "{m:?}");
        // Kurtosis of this three-point distribution is 0.5 / 0.25 = 2.
        assert!(close(m.kurtosis, 2.0, 1e-14), "{m:?}");
    }

    #[test]
    fn single_class_has_zero_spread_and_nan_shape() {
        for m in [
            moments_arithmetic(&[100.0], &[100.0]).unwrap(),
            moments_logarithmic(&[3.0], &[100.0]).unwrap(),
        ] {
            assert_eq!(m.std, 0.0);
            assert!(m.skewness.is_nan() && m.kurtosis.is_nan(), "{m:?}");
        }
        let g = moments_geometric(&[100.0], &[100.0]).unwrap();
        assert!(close(g.mean, 100.0, 1e-14) && g.std == 1.0, "{g:?}");
    }

    #[test]
    fn empty_moment_input_is_accepted() {
        let a = moments_arithmetic(&[], &[]).unwrap();
        assert_eq!((a.mean, a.std), (0.0, 0.0));
        let g = moments_geometric(&[], &[]).unwrap();
        assert_eq!((g.mean, g.std), (1.0, 1.0));
        assert!(g.skewness.is_nan() && g.kurtosis.is_nan());
    }

    #[test]
    fn moments_reject_unequal_lengths() {
        let err = StatisticsError::LengthMismatch {
            first: "midpoints",
            second: "values",
        };
        assert_eq!(moments_arithmetic(&[100.0], &VALUES), Err(err.clone()));
        assert_eq!(moments_geometric(&MID_UM, &[100.0]), Err(err.clone()));
        assert_eq!(moments_logarithmic(&MID_UM[..3], &VALUES), Err(err));
    }

    // Cumulative curve linear in phi from 4 phi at 0 % to 0 phi at 100 %, so
    // phiX = 4 - X/25: a symmetric distribution with known Folk & Ward values.
    const CUMUL: [f64; 5] = [0.0, 25.0, 50.0, 75.0, 100.0];
    const PHI: [f64; 5] = [4.0, 3.0, 2.0, 1.0, 0.0];

    #[test]
    fn folk_ward_logarithmic_of_a_uniform_phi_curve() {
        let s = folk_ward_logarithmic(&CUMUL, &PHI).unwrap();
        assert!(close(s.mean, 2.0, 1e-15), "{s:?}");
        // (2.72 / 4) + (3.6 / 6.6)
        assert!(close(s.std, 0.68 + 3.6 / 6.6, 1e-14), "{s:?}");
        assert!(s.skewness.abs() < 1e-14, "{s:?}");
        // 3.6 / (2.44 * 2)
        assert!(close(s.kurtosis, 3.6 / 4.88, 1e-14), "{s:?}");
    }

    #[test]
    fn folk_ward_geometric_matches_the_phi_method() {
        let um: Vec<f64> = PHI.iter().map(|p| 1000.0 * 2f64.powf(-p)).collect();
        let g = folk_ward_geometric(&CUMUL, &um).unwrap();
        let l = folk_ward_logarithmic(&CUMUL, &PHI).unwrap();
        // ln d = ln 1000 - phi ln 2: same shape, mirrored and scaled by ln 2.
        assert!(close(g.mean, 1000.0 * 2f64.powf(-l.mean), 1e-14), "{g:?}");
        assert!(close(g.std, (l.std * 2f64.ln()).exp(), 1e-14), "{g:?}");
        assert!(close(g.kurtosis, l.kurtosis, 1e-14), "{g:?}");
    }

    #[test]
    fn folk_ward_zero_spread_gives_nan() {
        let s = folk_ward_logarithmic(&[100.0], &[2.0]).unwrap();
        assert_eq!((s.mean, s.std), (2.0, 0.0));
        assert!(s.skewness.is_nan() && s.kurtosis.is_nan(), "{s:?}");
    }

    #[test]
    fn folk_ward_rejects_empty_and_mismatched_input() {
        assert_eq!(
            folk_ward_logarithmic(&[], &[]),
            Err(StatisticsError::CumulEmpty)
        );
        assert_eq!(
            folk_ward_geometric(&CUMUL, &[1.0]),
            Err(StatisticsError::LengthMismatch {
                first: "cumul",
                second: "um",
            })
        );
    }

    fn midpoints_um(classes_um: &[f64], n: usize) -> Vec<f64> {
        let (lower, upper) = class_bounds_um(classes_um, n, None);
        lower
            .iter()
            .zip(&upper)
            .map(|(l, u)| (l * u).sqrt())
            .collect()
    }

    #[test]
    fn geometric_midpoint_of_two_boundaries() {
        assert!((midpoints_um(&[1.0, 4.0], 1)[0] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn upper_bounds_only_borrow_the_second_class_ratio() {
        // Upper bounds [2, 4]: first lower bound 2²/4 = 1.
        let mid = midpoints_um(&[2.0, 4.0], 2);
        assert!((mid[0] - 2f64.sqrt()).abs() < 1e-10, "{mid:?}");
        assert!((mid[1] - 8f64.sqrt()).abs() < 1e-10, "{mid:?}");
    }

    #[test]
    fn single_upper_bound_uses_half_as_lower() {
        let mid = midpoints_um(&[250.0], 1);
        assert!(
            (mid[0] - (125.0f64 * 250.0).sqrt()).abs() < 1e-10,
            "{mid:?}"
        );
        let s = compute_all(
            &[250.0],
            &[100.0],
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert!(s.folk_ward_geo.mean.is_finite(), "{s:?}");
    }

    #[test]
    fn phi_conversion() {
        for (um, expected) in [(1000.0, 0.0), (500.0, 1.0), (250.0, 2.0)] {
            assert!((phi(um) - expected).abs() < 1e-10, "{um}");
        }
    }

    #[test]
    fn cumulative_ends_at_100_and_never_falls() {
        assert!((cumulative(&[20.0, 30.0, 50.0])[2] - 100.0).abs() < 1e-10);
        let c = cumulative(&[10.0, 40.0, 30.0, 20.0]);
        assert!(c.windows(2).all(|w| w[1] >= w[0]), "{c:?}");
    }

    #[test]
    fn compute_percentile_uses_the_anchored_curve() {
        let classes = [63.0, 125.0, 250.0, 500.0, 1000.0];
        let values = [15.0, 25.0, 30.0, 20.0, 10.0];
        let (lower, upper) = class_bounds_um(&classes, values.len(), None);
        let (cumul, um) = anchored_curve(&lower, &upper, &values);
        assert_eq!(
            compute_percentile(&classes, &values, 42.0, None, INTERP_PHI).unwrap(),
            percentiles::compute_percentile(&cumul, &um, 42.0, INTERP_PHI).unwrap()
        );
    }

    #[test]
    fn compute_all_normalises_to_100() {
        let s = compute_all(
            &[0.5, 1.0, 2.0],
            &[39.0, 60.0],
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        let total: f64 = s.values.iter().sum();
        assert!((total - 100.0).abs() < 1e-12, "{:?}", s.values);
        assert_eq!(
            s.percentiles,
            compute_all(
                &[0.5, 1.0, 2.0],
                &s.values,
                Scheme::Gradistat,
                None,
                INTERP_PHI,
                ARITH
            )
            .unwrap()
            .percentiles
        );
    }

    #[test]
    fn validation_rejects_malformed_input() {
        use StatisticsError::*;
        let cases: [(&[f64], &[f64], StatisticsError); 8] = [
            (&[1.0, 2.0], &[], EmptyValues),
            (&[1.0, 2.0], &[0.0], ZeroSum),
            (&[1.0, 2.0, 3.0], &[50.0, -10.0, 60.0], NegativeValues),
            (&[1.0, 2.0], &[1.0], TotalOutOfRange { total: 1.0 }),
            (
                &[1.0, 2.0, 3.0, 4.0],
                &[50.0, 50.0],
                ClassesLength {
                    classes: 4,
                    values: 2,
                },
            ),
            (&[0.0, 2.0, 6.3], &[40.0, 60.0], NotPositive),
            (&[2.0, 1.0, 0.5], &[40.0, 60.0], NotIncreasing),
            (&[1.0, 1.0, 2.0], &[40.0, 60.0], NotIncreasing),
        ];
        for (classes, values, err) in cases {
            assert_eq!(
                compute_all(classes, values, Scheme::Gradistat, None, INTERP_PHI, ARITH),
                Err(err.clone()),
                "{classes:?}"
            );
            assert_eq!(
                compute_percentile(classes, values, 50.0, None, INTERP_PHI),
                Err(err)
            );
        }
        assert!(
            compute_all(
                &[1.0, 2.0],
                &[40.0, 60.0],
                Scheme::Gradistat,
                None,
                INTERP_PHI,
                ARITH
            )
            .is_ok()
        );
    }

    #[test]
    fn non_finite_input_is_rejected() {
        let classes = [63.0, 125.0, 250.0, 500.0, 1000.0];
        let values = [10.0, 25.0, 35.0, 20.0, 10.0];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut v = values;
            v[2] = bad;
            let err =
                compute_all(&classes, &v, Scheme::Gradistat, None, INTERP_PHI, ARITH).unwrap_err();
            assert!(
                matches!(
                    err,
                    StatisticsError::NonFinite {
                        name: "values",
                        index: 2,
                        ..
                    }
                ),
                "{err:?}"
            );
            let mut c = classes;
            c[4] = bad;
            let err = compute_percentile(&c, &values, 50.0, None, INTERP_PHI).unwrap_err();
            assert!(
                matches!(
                    err,
                    StatisticsError::NonFinite {
                        name: "classes_um",
                        index: 4,
                        ..
                    }
                ),
                "{err:?}"
            );
        }
    }

    #[test]
    fn single_occupied_class_has_nan_shape_despite_rounding() {
        // ln and exp do not round-trip exactly for these midpoints, which
        // used to leave a spread of about 1e-15 and skewness -1, kurtosis 1.
        for mid in [187.5, 500.0] {
            let g = moments_geometric(&[93.75, mid, 1000.0], &[0.0, 100.0, 0.0]).unwrap();
            assert_eq!(g.std, 1.0, "{g:?}");
            assert!(g.skewness.is_nan() && g.kurtosis.is_nan(), "{g:?}");
        }
        // Middle class 125–281.25 µm has its geometric midpoint at 187.5 µm.
        let s = compute_all(
            &[62.5, 125.0, 281.25, 562.5],
            &[0.0, 100.0, 0.0],
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert_eq!(s.geometric.std, 1.0, "{s:?}");
        assert!(
            s.geometric.skewness.is_nan() && s.geometric.kurtosis.is_nan(),
            "{s:?}"
        );
    }

    #[test]
    fn p100_is_the_upper_bound_of_the_last_occupied_class() {
        // The example from #38: two empty coarse classes above 8 µm.
        let classes = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        let values = [30.0, 40.0, 30.0, 0.0, 0.0];
        assert_eq!(
            compute_percentile(&classes, &values, 100.0, None, INTERP_PHI).unwrap(),
            8.0
        );
        // A total that rounds up to 100.00000000000001 gives the same bound.
        let rounded_up = [30.0, 40.0, 30.000000000000014, 0.0, 0.0];
        assert_eq!(
            compute_percentile(&classes, &rounded_up, 100.0, None, INTERP_PHI).unwrap(),
            8.0
        );
        // Empty fine classes: P0 is the lower bound of the first occupied class.
        let fine_empty = [0.0, 0.0, 30.0, 40.0, 30.0];
        assert_eq!(
            compute_percentile(&classes, &fine_empty, 0.0, None, INTERP_PHI).unwrap(),
            4.0
        );
    }

    #[test]
    fn um_interpolation_moves_percentiles_and_fractions() {
        // One class from 40 to 80 µm. Halfway in µm is 60 µm, halfway in phi
        // sqrt(40 * 80) = 56.57 µm. The share below 63 µm is 23/40 in µm and
        // log2(63/40) in phi.
        let all = |interpolation| {
            compute_all(
                &[40.0, 80.0],
                &[100.0],
                Scheme::Gradistat,
                None,
                interpolation,
                ARITH,
            )
            .unwrap()
        };
        let um = all(PercentileInterpolation::Um);
        let in_phi = all(INTERP_PHI);
        assert!(
            close(um.percentiles.p50, 60.0, 1e-12),
            "{}",
            um.percentiles.p50
        );
        assert!(close(in_phi.percentiles.p50, 3200f64.sqrt(), 1e-12));
        assert!(close(um.fractions.coarse_silt, 57.5, 1e-12));
        assert!(close(
            in_phi.fractions.coarse_silt,
            100.0 * (63.0f64 / 40.0).log2(),
            1e-12
        ));
        let fw_mean = (phi(46.4) + phi(60.0) + phi(73.6)) / 3.0;
        assert!(close(um.folk_ward_log.mean, fw_mean, 1e-12));
    }

    #[test]
    fn logarithmic_midpoint_changes_only_the_arithmetic_moments() {
        let all = |midpoint| {
            compute_all(
                &[8.0, 16.0, 32.0],
                &[50.0, 50.0],
                Scheme::Gradistat,
                None,
                INTERP_PHI,
                midpoint,
            )
            .unwrap()
        };
        let arith = all(ARITH);
        let log = all(ArithmeticMidpoint::Logarithmic);
        // Midpoints 12 and 24 µm against sqrt(128) and sqrt(512) µm.
        assert!(close(arith.arithmetic.mean, 18.0, 1e-12));
        assert!(close(
            log.arithmetic.mean,
            (128f64.sqrt() + 512f64.sqrt()) / 2.0,
            1e-12
        ));
        assert_eq!(arith.geometric, log.geometric);
        assert_eq!(arith.folk_ward_log, log.folk_ward_log);
        assert_eq!(arith.percentiles, log.percentiles);
    }

    #[test]
    fn parses_the_python_midpoint_names() {
        assert_eq!("ARITHMETIC".parse(), Ok(ArithmeticMidpoint::Arithmetic));
        assert_eq!("LOGARITHMIC".parse(), Ok(ArithmeticMidpoint::Logarithmic));
        assert_eq!(
            "log".parse::<ArithmeticMidpoint>(),
            Err(StatisticsError::UnknownMidpoint("log".to_string()))
        );
    }

    #[test]
    fn validation_messages() {
        let msg = |e: StatisticsError| e.to_string();
        assert_eq!(
            msg(StatisticsError::TotalOutOfRange { total: 1.0 }),
            "values sum to 1.00; expected 100 ± 10. Normalize your data before passing it to compute_all()."
        );
        assert_eq!(
            msg(StatisticsError::NonFinite {
                name: "values",
                index: 2,
                value: f64::NAN
            }),
            "values must be finite; found NaN at index 2."
        );
        assert_eq!(
            msg(StatisticsError::ClassesLength {
                classes: 4,
                values: 2
            }),
            "classes_um length (4) must equal len(values) (2) or len(values)+1 (3)."
        );
    }

    #[test]
    fn descriptions_follow_the_result_keys() {
        let s = compute_all(
            &[63.0, 125.0, 250.0, 500.0, 1000.0],
            &[10.0, 25.0, 35.0, 20.0, 10.0],
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        let keys: Vec<&str> = s.descriptions.iter().map(|&(k, _)| k).collect();
        assert_eq!(
            keys,
            [
                "mean_wentworth",
                "fw_log_sorting",
                "fw_log_skewness",
                "fw_log_kurtosis",
                "fw_geo_mean_wentworth",
                "fw_geo_sorting",
                "fw_geo_skewness",
                "fw_geo_kurtosis",
                "geo_sorting",
                "geo_skewness",
                "geo_kurtosis",
                "log_sorting",
                "log_skewness",
                "log_kurtosis",
            ]
        );
        assert_eq!(
            s.descriptions[0].1,
            classify(
                Measure::MeanWentworthPhi,
                s.folk_ward_log.mean,
                Scheme::Gradistat
            )
        );
    }

    #[test]
    fn scheme_sets_the_silt_sand_boundary_of_the_fractions() {
        // The class from 50 to 63 µm: coarse silt with a 63 µm boundary, fine
        // sand under USDA's 50 µm.
        let classes = [50.0, 63.0];
        let values = [100.0];
        let gradistat = compute_all(
            &classes,
            &values,
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        let usda = compute_all(&classes, &values, Scheme::Usda, None, INTERP_PHI, ARITH).unwrap();
        assert_eq!(gradistat.fractions.coarse_silt, 100.0);
        assert_eq!(usda.fractions.fine_sand, 100.0);
    }

    #[test]
    fn fractions_use_the_given_lower_boundary_only() {
        // With n + 1 boundaries the finest class has a real lower boundary
        // and is split at 2 µm; with upper bounds only it is not resolved.
        let given = compute_all(
            &[1.0, 4.0, 63.0],
            &[50.0, 50.0],
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert!((given.fractions.clay - 25.0).abs() < 1e-12);
        let upper_only = compute_all(
            &[4.0, 63.0],
            &[50.0, 50.0],
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert!(upper_only.fractions.clay.is_nan());
    }

    #[test]
    fn single_occupied_class_has_no_shape_description() {
        let s = compute_all(
            &[62.5, 125.0, 281.25, 562.5],
            &[0.0, 100.0, 0.0],
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        let geo_skewness = s.descriptions.iter().find(|&&(k, _)| k == "geo_skewness");
        assert_eq!(geo_skewness, Some(&("geo_skewness", None)));
    }

    // The sieve example from #63: the pan holds 10 % below 63 µm.
    const PAN_CLASSES: [f64; 3] = [63.0, 125.0, 250.0];
    const PAN_VALUES: [f64; 3] = [10.0, 45.0, 45.0];

    #[test]
    fn finest_lower_boundary_is_assumed_without_the_parameter() {
        let s = compute_all(
            &PAN_CLASSES,
            &PAN_VALUES,
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert!(s.finest_lower_assumed);
        assert!((s.finest_lower_um - 63.0 * 63.0 / 125.0).abs() < 1e-12);
        // P5 lies halfway through the pan in phi: sqrt(31.752 * 63).
        assert!((s.percentiles.p5 - (31.752_f64 * 63.0).sqrt()).abs() < 1e-9);
        assert!(s.fractions.clay.is_nan());
    }

    #[test]
    fn finest_lower_um_sets_the_lower_boundary_of_the_finest_class() {
        let assumed = compute_all(
            &PAN_CLASSES,
            &PAN_VALUES,
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        let s = compute_all(
            &PAN_CLASSES,
            &PAN_VALUES,
            Scheme::Gradistat,
            Some(2.0),
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert!(!s.finest_lower_assumed);
        assert_eq!(s.finest_lower_um, 2.0);
        assert!((s.percentiles.p5 - (2.0_f64 * 63.0).sqrt()).abs() < 1e-9);
        assert_eq!(
            compute_percentile(&PAN_CLASSES, &PAN_VALUES, 5.0, Some(2.0), INTERP_PHI).unwrap(),
            s.percentiles.p5
        );
        // P16 and above lie outside the pan and do not change.
        assert_eq!(s.percentiles.p16, assumed.percentiles.p16);
        // The moments use the boundary for the midpoint of the pan.
        assert!(s.logarithmic.mean > assumed.logarithmic.mean);
        // A given boundary counts as known for the fractions.
        assert_eq!(s.fractions.clay, 0.0);
        let silt = s.fractions.fine_silt + s.fractions.medium_silt + s.fractions.coarse_silt;
        assert!((silt - 10.0).abs() < 1e-9, "{:?}", s.fractions);
    }

    #[test]
    fn finest_lower_is_not_assumed_when_given_or_irrelevant() {
        let boundaries = [2.0, 63.0, 125.0, 250.0];
        let s = compute_all(
            &boundaries,
            &PAN_VALUES,
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert!(!s.finest_lower_assumed);
        assert_eq!(s.finest_lower_um, 2.0);
        let empty_pan = [0.0, 50.0, 50.0];
        let s = compute_all(
            &PAN_CLASSES,
            &empty_pan,
            Scheme::Gradistat,
            None,
            INTERP_PHI,
            ARITH,
        )
        .unwrap();
        assert!(!s.finest_lower_assumed);
    }

    #[test]
    fn invalid_finest_lower_um_is_rejected() {
        use StatisticsError::*;
        let cases: [(&[f64], f64, StatisticsError); 6] = [
            (
                &PAN_CLASSES,
                f64::NAN,
                FinestLowerInvalid { value: f64::NAN },
            ),
            (
                &PAN_CLASSES,
                f64::INFINITY,
                FinestLowerInvalid {
                    value: f64::INFINITY,
                },
            ),
            (&PAN_CLASSES, 0.0, FinestLowerInvalid { value: 0.0 }),
            (
                &PAN_CLASSES,
                63.0,
                FinestLowerNotBelow {
                    value: 63.0,
                    upper: 63.0,
                },
            ),
            (
                &PAN_CLASSES,
                100.0,
                FinestLowerNotBelow {
                    value: 100.0,
                    upper: 63.0,
                },
            ),
            (&[2.0, 63.0, 125.0, 250.0], 1.0, FinestLowerWithBoundaries),
        ];
        for (classes, value, expected) in cases {
            let err = compute_all(
                classes,
                &PAN_VALUES,
                Scheme::Gradistat,
                Some(value),
                INTERP_PHI,
                ARITH,
            )
            .unwrap_err();
            // NaN != NaN, so compare the messages.
            assert_eq!(err.to_string(), expected.to_string(), "{value}");
            let err = compute_percentile(classes, &PAN_VALUES, 50.0, Some(value), INTERP_PHI)
                .unwrap_err();
            assert_eq!(err.to_string(), expected.to_string(), "{value}");
        }
    }
}
