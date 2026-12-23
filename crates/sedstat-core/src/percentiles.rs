//! Percentile grain diameters interpolated from a cumulative curve.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PercentileError {
    Empty,
    LengthMismatch,
}

impl fmt::Display for PercentileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "cumul is empty."),
            Self::LengthMismatch => {
                write!(f, "cumul and boundaries_um must have the same length.")
            }
        }
    }
}

impl std::error::Error for PercentileError {}

/// The GRADISTAT Table II percentile set, diameters in µm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Percentiles {
    pub p5: f64,
    pub p10: f64,
    pub p16: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p84: f64,
    pub p90: f64,
    pub p95: f64,
}

/// Grain diameter in µm converted to phi: -log2 of the diameter in mm.
pub(crate) fn phi(d_um: f64) -> f64 {
    -(d_um / 1000.0).log2()
}

/// Piecewise linear interpolation of `fp` over increasing `xp`, clamped to
/// the end values outside `xp`. Where `xp` repeats a value, the last point
/// with that value is used.
pub(crate) fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if n == 1 {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x < xp[0] {
        return fp[0];
    }
    if x.is_nan() {
        return f64::NAN;
    }
    let j = xp.partition_point(|&v| v <= x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut result = slope * (x - xp[j]) + fp[j];
    // An infinite end value makes the slope infinite; approach from the
    // other end, and on a flat segment the value is known.
    if result.is_nan() {
        result = slope * (x - xp[j + 1]) + fp[j + 1];
        if result.is_nan() && fp[j] == fp[j + 1] {
            result = fp[j];
        }
    }
    result
}

/// Grain diameter in µm at percentile `pct` (0–100) of the cumulative curve.
///
/// Interpolates in phi, i.e. on a logarithmic size axis. `cumul` holds
/// cumulative percentages and `boundaries_um` the matching class
/// boundaries; start both with the lower bound of the first class at 0 %,
/// otherwise percentiles inside the first class clamp to its upper bound.
pub fn compute_percentile(
    cumul: &[f64],
    boundaries_um: &[f64],
    pct: f64,
) -> Result<f64, PercentileError> {
    if cumul.is_empty() {
        return Err(PercentileError::Empty);
    }
    if cumul.len() != boundaries_um.len() {
        return Err(PercentileError::LengthMismatch);
    }
    let phi_bounds: Vec<f64> = boundaries_um.iter().map(|&b| phi(b)).collect();
    let phi_val = interp(pct, cumul, &phi_bounds);
    Ok(1000.0 * 2f64.powf(-phi_val))
}

/// The GRADISTAT Table II percentile set; see [`compute_percentile`].
pub fn compute_percentiles(
    cumul: &[f64],
    boundaries_um: &[f64],
) -> Result<Percentiles, PercentileError> {
    let p = |pct| compute_percentile(cumul, boundaries_um, pct);
    Ok(Percentiles {
        p5: p(5.0)?,
        p10: p(10.0)?,
        p16: p(16.0)?,
        p25: p(25.0)?,
        p50: p(50.0)?,
        p75: p(75.0)?,
        p84: p(84.0)?,
        p90: p(90.0)?,
        p95: p(95.0)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_in_phi_between_boundaries() {
        // 50 % lies 3/4 of the way from 20 % (10 µm) to 60 % (100 µm), so
        // on a log axis the diameter is 10^1.75 = 56.23 µm.
        let cumul = [0.0, 20.0, 60.0, 100.0];
        let bounds = [1.0, 10.0, 100.0, 1000.0];
        let d = compute_percentile(&cumul, &bounds, 50.0).unwrap();
        assert!((d - 10f64.powf(1.75)).abs() < 1e-9, "{d}");
    }

    #[test]
    fn hits_boundaries_exactly() {
        let cumul = [0.0, 20.0, 60.0, 100.0];
        let bounds = [1.0, 10.0, 100.0, 1000.0];
        for (pct, um) in [(0.0, 1.0), (20.0, 10.0), (60.0, 100.0), (100.0, 1000.0)] {
            let d = compute_percentile(&cumul, &bounds, pct).unwrap();
            assert!((d - um).abs() < 1e-9 * um, "P{pct}: {d}");
        }
    }

    #[test]
    fn clamps_outside_the_curve() {
        let cumul = [10.0, 50.0, 90.0];
        let bounds = [2.0, 20.0, 200.0];
        assert!((compute_percentile(&cumul, &bounds, 1.0).unwrap() - 2.0).abs() < 1e-12);
        assert!((compute_percentile(&cumul, &bounds, 99.0).unwrap() - 200.0).abs() < 1e-9);
    }

    #[test]
    fn repeated_cumulative_value_uses_the_last_point() {
        // An empty class repeats the cumulative value; P20 then falls on the
        // upper end of that class (100 µm), not its lower end (10 µm).
        let cumul = [0.0, 20.0, 20.0, 100.0];
        let bounds = [1.0, 10.0, 100.0, 1000.0];
        let d = compute_percentile(&cumul, &bounds, 20.0).unwrap();
        assert!((d - 100.0).abs() < 1e-9, "{d}");
    }

    #[test]
    fn nan_percentile_gives_nan() {
        let d = compute_percentile(&[0.0, 100.0], &[1.0, 10.0], f64::NAN).unwrap();
        assert!(d.is_nan());
    }

    #[test]
    fn rejects_empty_and_mismatched_input() {
        assert_eq!(
            compute_percentile(&[], &[], 50.0),
            Err(PercentileError::Empty)
        );
        assert_eq!(
            compute_percentile(&[0.0, 100.0], &[1.0], 50.0),
            Err(PercentileError::LengthMismatch)
        );
    }

    #[test]
    fn percentile_set_is_increasing_for_a_valid_curve() {
        let cumul = [0.0, 5.0, 30.0, 70.0, 95.0, 100.0];
        let bounds = [1.0, 4.0, 16.0, 63.0, 250.0, 1000.0];
        let p = compute_percentiles(&cumul, &bounds).unwrap();
        let v = [p.p5, p.p10, p.p16, p.p25, p.p50, p.p75, p.p84, p.p90, p.p95];
        assert!(v.windows(2).all(|w| w[0] < w[1]), "{v:?}");
        assert_eq!(p.p50, compute_percentile(&cumul, &bounds, 50.0).unwrap());
    }
}
