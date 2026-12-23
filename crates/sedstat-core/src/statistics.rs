//! The five grain size statistics methods of Blott & Pye (2001), Table II.
//!
//! Every function expects values already normalised to sum to 100.

use std::fmt;

use crate::percentiles::interp;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatisticsError {
    LengthMismatch {
        first: &'static str,
        second: &'static str,
    },
    CumulEmpty,
}

impl fmt::Display for StatisticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { first, second } => {
                write!(f, "{first} and {second} must have the same length.")
            }
            Self::CumulEmpty => write!(f, "cumul is empty."),
        }
    }
}

impl std::error::Error for StatisticsError {}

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

/// Mean, standard deviation, skewness and kurtosis of `midpoints` weighted by `values`.
fn moments(midpoints: &[f64], values: &[f64]) -> (f64, f64, f64, f64) {
    let mean = midpoints
        .iter()
        .zip(values)
        .map(|(&m, &f)| f * m)
        .sum::<f64>()
        / 100.0;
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

/// Phi values at the Folk & Ward percentiles 5, 16, 25, 50, 75, 84, 95.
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
    Ok([5.0, 16.0, 25.0, 50.0, 75.0, 84.0, 95.0].map(|pct| interp(pct, cumul, phi)))
}

/// Folk & Ward (1957) graphical measures in phi (Table IId).
///
/// `phi` holds the class boundaries in phi matching the cumulative
/// percentages in `cumul`, fine to coarse.
pub fn folk_ward_logarithmic(cumul: &[f64], phi: &[f64]) -> Result<FolkWardStats, StatisticsError> {
    let [p5, p16, p25, p50, p75, p84, p95] = folk_ward_phi(cumul, phi, "phi")?;
    Ok(FolkWardStats {
        mean: (p16 + p50 + p84) / 3.0,
        std: (p16 - p84) / 4.0 + (p5 - p95) / 6.6,
        skewness: safe_ratio(p16 + p84 - 2.0 * p50, 2.0 * (p16 - p84))
            + safe_ratio(p5 + p95 - 2.0 * p50, 2.0 * (p5 - p95)),
        kurtosis: safe_ratio(p5 - p95, 2.44 * (p25 - p75)),
    })
}

/// Folk & Ward graphical measures on natural logs of µm percentiles (Table IIe).
///
/// Percentiles are interpolated in phi, as in [`folk_ward_logarithmic`],
/// and converted to µm before taking logs. The skewness sign is reversed
/// relative to the phi method: positive means a coarse tail.
pub fn folk_ward_geometric(cumul: &[f64], um: &[f64]) -> Result<FolkWardStats, StatisticsError> {
    let phi: Vec<f64> = um.iter().map(|&d| -(d / 1000.0).log2()).collect();
    let [l5, l16, l25, l50, l75, l84, l95] =
        folk_ward_phi(cumul, &phi, "um")?.map(|p| (1000.0 * 2f64.powf(-p)).ln());
    Ok(FolkWardStats {
        mean: ((l16 + l50 + l84) / 3.0).exp(),
        std: ((l84 - l16) / 4.0 + (l95 - l5) / 6.6).exp(),
        skewness: safe_ratio(l16 + l84 - 2.0 * l50, 2.0 * (l84 - l16))
            + safe_ratio(l5 + l95 - 2.0 * l50, 2.0 * (l95 - l5)),
        kurtosis: safe_ratio(l95 - l5, 2.44 * (l75 - l25)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
