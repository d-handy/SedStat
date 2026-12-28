//! Aggregation of a grain size distribution into clay, silt, sand and
//! gravel fractions.

use std::fmt;

use crate::percentiles::PercentileInterpolation;

/// Where silt ends and sand begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiltSandBoundary {
    /// 63 µm: Wentworth (1922), Folk & Ward (1957), GRADISTAT, ISO 14688-1.
    Um63,
    /// 50 µm: USDA.
    Um50,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FractionError {
    LengthMismatch { bounds: usize, values: usize },
    NotIncreasing,
    ZeroTotal,
}

impl fmt::Display for FractionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { bounds, values } => write!(
                f,
                "upper_bounds_um and values must have the same length; got {bounds} and {values}."
            ),
            Self::NotIncreasing => write!(
                f,
                "upper_bounds_um must be finite, positive and strictly increasing."
            ),
            Self::ZeroTotal => write!(f, "values sum to zero."),
        }
    }
}

impl std::error::Error for FractionError {}

/// Percentages per fraction, summing to 100.
///
/// A fraction is NaN where the distribution does not resolve it: when one of
/// its limits lies inside the finest class and that class has no known lower
/// boundary. The other fractions then sum to less than 100.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fractions {
    pub clay: f64,
    pub fine_silt: f64,
    pub medium_silt: f64,
    pub coarse_silt: f64,
    pub fine_sand: f64,
    pub medium_sand: f64,
    pub coarse_sand: f64,
    pub gravel: f64,
}

/// Fraction limits in µm, finest first: each fraction lies between two
/// neighbouring limits, in the field order of [`Fractions`].
fn limits_um(boundary: SiltSandBoundary) -> [f64; 9] {
    let silt_sand = match boundary {
        SiltSandBoundary::Um63 => 63.0,
        SiltSandBoundary::Um50 => 50.0,
    };
    [
        0.0,
        2.0,
        6.3,
        20.0,
        silt_sand,
        200.0,
        630.0,
        2000.0,
        f64::INFINITY,
    ]
}

/// Cumulative percentage finer than `limit_um`.
///
/// `cumul` and `um` form a curve that starts at 0 % at `um[0]` and ends at
/// 100 %. Without `start_known`, `um[0]` is not a real boundary, so a limit
/// below `um[1]` gives NaN.
fn finer_than(
    limit_um: f64,
    cumul: &[f64],
    um: &[f64],
    start_known: bool,
    interpolation: PercentileInterpolation,
) -> f64 {
    if limit_um == 0.0 {
        return 0.0;
    }
    let first = if start_known { 0 } else { 1 };
    if limit_um < um[first] && !start_known {
        return f64::NAN;
    }
    interpolation.finer_than(limit_um, &um[first..], &cumul[first..])
}

/// Fractions of a cumulative curve as described for [`finer_than`].
///
/// As in GRADISTAT v9.1 (Blott & Pye 2001), each fraction is the cumulative
/// percentage at its upper limit minus that at its lower limit, so a class
/// that straddles a limit is split in proportion to its width in phi, or in
/// µm with [`PercentileInterpolation::Um`].
pub(crate) fn fractions_from_curve(
    cumul: &[f64],
    um: &[f64],
    start_known: bool,
    boundary: SiltSandBoundary,
    interpolation: PercentileInterpolation,
) -> Fractions {
    let finer =
        limits_um(boundary).map(|limit| finer_than(limit, cumul, um, start_known, interpolation));
    let [
        clay,
        fine_silt,
        medium_silt,
        coarse_silt,
        fine_sand,
        medium_sand,
        coarse_sand,
        gravel,
    ]: [f64; 8] = std::array::from_fn(|i| finer[i + 1] - finer[i]);
    Fractions {
        clay,
        fine_silt,
        medium_silt,
        coarse_silt,
        fine_sand,
        medium_sand,
        coarse_sand,
        gravel,
    }
}

/// Fractions of a distribution given by the upper boundary of each class.
///
/// Empty classes at either end are ignored. The finest occupied class has a
/// known lower boundary only if an empty class lies below it; otherwise
/// fraction limits inside it give NaN, see [`Fractions`].
pub fn compute_fractions(
    upper_bounds_um: &[f64],
    values: &[f64],
    boundary: SiltSandBoundary,
) -> Result<Fractions, FractionError> {
    if upper_bounds_um.len() != values.len() {
        return Err(FractionError::LengthMismatch {
            bounds: upper_bounds_um.len(),
            values: values.len(),
        });
    }
    let increasing = upper_bounds_um.windows(2).all(|w| w[0] < w[1]);
    if !increasing || upper_bounds_um.iter().any(|&b| !(b.is_finite() && b > 0.0)) {
        return Err(FractionError::NotIncreasing);
    }
    let total: f64 = values.iter().fold(0.0, |acc, &v| acc + v);
    if total == 0.0 {
        return Err(FractionError::ZeroTotal);
    }
    let first = values.iter().position(|&v| v > 0.0).unwrap_or(0);
    let last = values
        .iter()
        .rposition(|&v| v > 0.0)
        .unwrap_or(values.len() - 1);
    let mut cumul = vec![0.0];
    let mut running = 0.0;
    for &v in &values[first..=last] {
        running += v;
        cumul.push(running / total * 100.0);
    }
    if let Some(end) = cumul.last_mut() {
        *end = 100.0;
    }
    let start = if first > 0 {
        upper_bounds_um[first - 1]
    } else {
        0.0
    };
    let mut um = vec![start];
    um.extend_from_slice(&upper_bounds_um[first..=last]);
    Ok(fractions_from_curve(
        &cumul,
        &um,
        first > 0,
        boundary,
        PercentileInterpolation::Phi,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fr(bounds: &[f64], values: &[f64], b: SiltSandBoundary) -> Fractions {
        compute_fractions(bounds, values, b).unwrap()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn class_on_a_limit_belongs_to_the_finer_fraction() {
        // Classes up to 2, 20, 63 and 250 µm with 25 % each, the finest class
        // above an empty one so that its lower boundary is known. The class
        // up to 63 µm is coarse silt, not fine sand.
        let f = fr(
            &[1.0, 2.0, 20.0, 63.0, 250.0],
            &[0.0, 25.0, 25.0, 25.0, 25.0],
            SiltSandBoundary::Um63,
        );
        assert_eq!(f.clay, 25.0);
        assert!(close(f.fine_silt + f.medium_silt, 25.0));
        assert!(close(f.coarse_silt, 25.0));
        assert!(close(f.fine_sand + f.medium_sand, 25.0));
        assert_eq!(f.gravel, 0.0);
    }

    #[test]
    fn straddling_class_is_split_in_phi() {
        // 2-20 µm is split at 6.3 µm and 63-250 µm at 200 µm by width in phi.
        let f = fr(
            &[1.0, 2.0, 20.0, 63.0, 250.0],
            &[0.0, 25.0, 25.0, 25.0, 25.0],
            SiltSandBoundary::Um63,
        );
        let share = |lo: f64, cut: f64, hi: f64| (cut / lo).log2() / (hi / lo).log2();
        assert!(close(f.fine_silt, 25.0 * share(2.0, 6.3, 20.0)));
        assert!(close(f.fine_sand, 25.0 * share(63.0, 200.0, 250.0)));
        assert!((f.fine_silt - 12.458).abs() < 1e-3);
        assert!((f.fine_sand - 20.953).abs() < 1e-3);
    }

    #[test]
    fn limits_inside_a_finest_class_without_lower_boundary_are_nan() {
        // Sieve data: the pan holds everything below 63 µm, with no lower
        // boundary, so clay and the silt grades cannot be resolved.
        let f = fr(&[63.0, 125.0], &[10.0, 90.0], SiltSandBoundary::Um63);
        assert!(f.clay.is_nan());
        assert!(f.fine_silt.is_nan());
        assert!(f.medium_silt.is_nan());
        assert!(f.coarse_silt.is_nan());
        assert!(close(f.fine_sand, 90.0));
        assert_eq!(f.gravel, 0.0);
    }

    #[test]
    fn finest_class_ending_on_the_clay_limit_is_all_clay() {
        let f = fr(&[2.0, 20.0], &[40.0, 60.0], SiltSandBoundary::Um63);
        assert!(close(f.clay, 40.0));
        assert!(close(f.fine_silt + f.medium_silt, 60.0));
    }

    #[test]
    fn usda_moves_the_silt_sand_boundary_to_50_um() {
        let bounds = [40.0, 50.0, 63.0];
        let values = [0.0, 0.0, 100.0];
        assert!(close(
            fr(&bounds, &values, SiltSandBoundary::Um50).fine_sand,
            100.0
        ));
        assert!(close(
            fr(&bounds, &values, SiltSandBoundary::Um63).coarse_silt,
            100.0
        ));
    }

    #[test]
    fn scales_to_100_percent() {
        let f = fr(
            &[0.5, 1.0, 10.0, 100.0, 3000.0],
            &[0.0, 1.0, 1.0, 1.0, 1.0],
            SiltSandBoundary::Um63,
        );
        let sum = f.clay
            + f.fine_silt
            + f.medium_silt
            + f.coarse_silt
            + f.fine_sand
            + f.medium_sand
            + f.coarse_sand
            + f.gravel;
        assert!(close(sum, 100.0));
    }

    #[test]
    fn rejects_bounds_that_are_not_increasing() {
        for bounds in [
            [2.0, 1.0],
            [-5.0, 2.0],
            [2.0, f64::INFINITY],
            [f64::NAN, 2.0],
        ] {
            assert_eq!(
                compute_fractions(&bounds, &[50.0, 50.0], SiltSandBoundary::Um63),
                Err(FractionError::NotIncreasing)
            );
        }
    }

    #[test]
    fn rejects_zero_total_and_length_mismatch() {
        assert_eq!(
            compute_fractions(&[1.0, 4.0], &[0.0, 0.0], SiltSandBoundary::Um63),
            Err(FractionError::ZeroTotal)
        );
        assert_eq!(
            compute_fractions(&[1.0, 4.0], &[1.0], SiltSandBoundary::Um63),
            Err(FractionError::LengthMismatch {
                bounds: 2,
                values: 1
            })
        );
    }
}
