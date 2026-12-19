//! Aggregation of a grain size distribution into clay, silt, sand and
//! gravel fractions.

use std::fmt;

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
    ZeroTotal,
}

impl fmt::Display for FractionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { bounds, values } => write!(
                f,
                "upper_bounds_um and values must have the same length; got {bounds} and {values}."
            ),
            Self::ZeroTotal => write!(
                f,
                "Total is zero — all values are zero or no classes match known fractions."
            ),
        }
    }
}

impl std::error::Error for FractionError {}

/// Percentages per fraction, summing to 100.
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

/// `[lower, upper)` in µm for each fraction, in the field order of
/// [`Fractions`].
fn bounds_um(boundary: SiltSandBoundary) -> [(f64, f64); 8] {
    let silt_sand = match boundary {
        SiltSandBoundary::Um63 => 63.0,
        SiltSandBoundary::Um50 => 50.0,
    };
    [
        (0.0, 2.0),
        (2.0, 6.3),
        (6.3, 20.0),
        (20.0, silt_sand),
        (silt_sand, 200.0),
        (200.0, 630.0),
        (630.0, 2000.0),
        (2000.0, f64::INFINITY),
    ]
}

/// Sums `values` into fractions by each class's upper boundary and scales
/// the result to 100 %. A class whose upper boundary falls in no fraction
/// (negative, infinite or NaN) is left out.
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
    let bounds = bounds_um(boundary);
    let mut totals = [0.0_f64; 8];
    for (&ub, &val) in upper_bounds_um.iter().zip(values) {
        if let Some(i) = bounds.iter().position(|&(lo, hi)| lo <= ub && ub < hi) {
            totals[i] += val;
        }
    }
    let total: f64 = totals.iter().fold(0.0, |acc, &t| acc + t);
    if total == 0.0 {
        return Err(FractionError::ZeroTotal);
    }
    let scale = 100.0 / total;
    let [
        clay,
        fine_silt,
        medium_silt,
        coarse_silt,
        fine_sand,
        medium_sand,
        coarse_sand,
        gravel,
    ] = totals.map(|t| t * scale);
    Ok(Fractions {
        clay,
        fine_silt,
        medium_silt,
        coarse_silt,
        fine_sand,
        medium_sand,
        coarse_sand,
        gravel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fr(bounds: &[f64], values: &[f64], b: SiltSandBoundary) -> Fractions {
        compute_fractions(bounds, values, b).unwrap()
    }

    #[test]
    fn lower_bound_inclusive_upper_exclusive() {
        let f = fr(&[2.0], &[100.0], SiltSandBoundary::Um63);
        assert_eq!(f.fine_silt, 100.0);
        let f = fr(&[63.0], &[100.0], SiltSandBoundary::Um63);
        assert_eq!(f.fine_sand, 100.0);
    }

    #[test]
    fn usda_moves_the_silt_sand_boundary_to_50_um() {
        let f = fr(&[55.0], &[100.0], SiltSandBoundary::Um50);
        assert_eq!(f.fine_sand, 100.0);
        let f = fr(&[55.0], &[100.0], SiltSandBoundary::Um63);
        assert_eq!(f.coarse_silt, 100.0);
    }

    #[test]
    fn scales_to_100_percent() {
        let f = fr(
            &[1.0, 10.0, 100.0, 3000.0],
            &[1.0, 1.0, 1.0, 1.0],
            SiltSandBoundary::Um63,
        );
        let sum = f.clay + f.medium_silt + f.fine_sand + f.gravel;
        assert!((sum - 100.0).abs() < 1e-12);
        assert_eq!(f.clay, 25.0);
    }

    #[test]
    fn classes_outside_all_fractions_are_left_out() {
        let f = fr(&[-5.0, 2.0], &[50.0, 50.0], SiltSandBoundary::Um63);
        assert_eq!(f.fine_silt, 100.0);
        assert_eq!(f.clay, 0.0);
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
