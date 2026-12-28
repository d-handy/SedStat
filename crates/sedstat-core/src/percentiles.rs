//! Percentile grain diameters interpolated from a cumulative curve.

use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PercentileError {
    Empty,
    LengthMismatch,
    UnknownInterpolation(String),
}

impl fmt::Display for PercentileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "cumul is empty."),
            Self::LengthMismatch => {
                write!(f, "cumul and boundaries_um must have the same length.")
            }
            Self::UnknownInterpolation(name) => {
                write!(f, "Unknown percentile interpolation {name:?}.")
            }
        }
    }
}

impl std::error::Error for PercentileError {}

/// Size axis along which the cumulative curve is interpolated within a class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PercentileInterpolation {
    /// Linear in phi, as GRADISTAT v9.1 does.
    Phi,
    /// Linear in µm, as the Beckman Coulter LS 13 320 software does.
    Um,
}

impl FromStr for PercentileInterpolation {
    type Err = PercentileError;

    /// Parses the member name of the Python `PercentileInterpolation`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "PHI" => Ok(Self::Phi),
            "UM" => Ok(Self::Um),
            _ => Err(PercentileError::UnknownInterpolation(s.to_string())),
        }
    }
}

impl PercentileInterpolation {
    /// Phi at percentile `pct` of the curve given by `cumul` and the matching
    /// `boundaries_um` and `boundaries_phi`.
    pub(crate) fn phi_at(
        self,
        pct: f64,
        cumul: &[f64],
        boundaries_um: &[f64],
        boundaries_phi: &[f64],
    ) -> f64 {
        match self {
            Self::Phi => interp(pct, cumul, boundaries_phi),
            Self::Um => phi(interp(pct, cumul, boundaries_um)),
        }
    }

    /// Cumulative percentage finer than `limit_um` on the curve given by
    /// increasing `boundaries_um` and the matching `cumul`.
    pub(crate) fn finer_than(self, limit_um: f64, boundaries_um: &[f64], cumul: &[f64]) -> f64 {
        match self {
            Self::Phi => {
                let neg_phi: Vec<f64> = boundaries_um.iter().map(|&d| -phi(d)).collect();
                interp(-phi(limit_um), &neg_phi, cumul)
            }
            Self::Um => interp(limit_um, boundaries_um, cumul),
        }
    }
}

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
/// `cumul` holds cumulative percentages and `boundaries_um` the matching
/// class boundaries; start both with the lower bound of the first class at
/// 0 %, otherwise percentiles inside the first class clamp to its upper
/// bound. `interpolation` sets the size axis within a class.
pub fn compute_percentile(
    cumul: &[f64],
    boundaries_um: &[f64],
    pct: f64,
    interpolation: PercentileInterpolation,
) -> Result<f64, PercentileError> {
    if cumul.is_empty() {
        return Err(PercentileError::Empty);
    }
    if cumul.len() != boundaries_um.len() {
        return Err(PercentileError::LengthMismatch);
    }
    Ok(match interpolation {
        PercentileInterpolation::Phi => {
            let phi_bounds: Vec<f64> = boundaries_um.iter().map(|&b| phi(b)).collect();
            1000.0 * 2f64.powf(-interp(pct, cumul, &phi_bounds))
        }
        PercentileInterpolation::Um => interp(pct, cumul, boundaries_um),
    })
}

/// The GRADISTAT Table II percentile set; see [`compute_percentile`].
pub fn compute_percentiles(
    cumul: &[f64],
    boundaries_um: &[f64],
    interpolation: PercentileInterpolation,
) -> Result<Percentiles, PercentileError> {
    let p = |pct| compute_percentile(cumul, boundaries_um, pct, interpolation);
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
        let d = compute_percentile(&cumul, &bounds, 50.0, PercentileInterpolation::Phi).unwrap();
        assert!((d - 10f64.powf(1.75)).abs() < 1e-9, "{d}");
    }

    #[test]
    fn interpolates_in_um_between_boundaries() {
        // 50 % of a curve from 0 % at 8 µm to 100 % at 16 µm: halfway in µm
        // is 12 µm, halfway in phi sqrt(8 * 16) = 11.31 µm.
        let cumul = [0.0, 100.0];
        let bounds = [8.0, 16.0];
        let um = compute_percentile(&cumul, &bounds, 50.0, PercentileInterpolation::Um).unwrap();
        let phi = compute_percentile(&cumul, &bounds, 50.0, PercentileInterpolation::Phi).unwrap();
        assert!((um - 12.0).abs() < 1e-12, "{um}");
        assert!((phi - 128f64.sqrt()).abs() < 1e-12, "{phi}");
    }

    #[test]
    fn interpolations_agree_on_boundaries() {
        let cumul = [0.0, 20.0, 60.0, 100.0];
        let bounds = [1.0, 10.0, 100.0, 1000.0];
        for pct in [0.0, 20.0, 60.0, 100.0] {
            let um = compute_percentile(&cumul, &bounds, pct, PercentileInterpolation::Um).unwrap();
            let phi =
                compute_percentile(&cumul, &bounds, pct, PercentileInterpolation::Phi).unwrap();
            assert!((um - phi).abs() < 1e-9 * um, "P{pct}: {um} vs {phi}");
        }
    }

    #[test]
    fn finer_than_inverts_the_interpolation() {
        let cumul = [0.0, 100.0];
        let bounds = [8.0, 16.0];
        let um = PercentileInterpolation::Um.finer_than(12.0, &bounds, &cumul);
        let phi = PercentileInterpolation::Phi.finer_than(128f64.sqrt(), &bounds, &cumul);
        assert!((um - 50.0).abs() < 1e-12, "{um}");
        assert!((phi - 50.0).abs() < 1e-12, "{phi}");
    }

    #[test]
    fn parses_the_python_member_names() {
        assert_eq!("PHI".parse(), Ok(PercentileInterpolation::Phi));
        assert_eq!("UM".parse(), Ok(PercentileInterpolation::Um));
        assert_eq!(
            "um".parse::<PercentileInterpolation>(),
            Err(PercentileError::UnknownInterpolation("um".to_string()))
        );
    }

    #[test]
    fn hits_boundaries_exactly() {
        let cumul = [0.0, 20.0, 60.0, 100.0];
        let bounds = [1.0, 10.0, 100.0, 1000.0];
        for (pct, um) in [(0.0, 1.0), (20.0, 10.0), (60.0, 100.0), (100.0, 1000.0)] {
            let d = compute_percentile(&cumul, &bounds, pct, PercentileInterpolation::Phi).unwrap();
            assert!((d - um).abs() < 1e-9 * um, "P{pct}: {d}");
        }
    }

    #[test]
    fn clamps_outside_the_curve() {
        let cumul = [10.0, 50.0, 90.0];
        let bounds = [2.0, 20.0, 200.0];
        assert!(
            (compute_percentile(&cumul, &bounds, 1.0, PercentileInterpolation::Phi).unwrap() - 2.0)
                .abs()
                < 1e-12
        );
        assert!(
            (compute_percentile(&cumul, &bounds, 99.0, PercentileInterpolation::Phi).unwrap()
                - 200.0)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn repeated_cumulative_value_uses_the_last_point() {
        // An empty class repeats the cumulative value; P20 then falls on the
        // upper end of that class (100 µm), not its lower end (10 µm).
        let cumul = [0.0, 20.0, 20.0, 100.0];
        let bounds = [1.0, 10.0, 100.0, 1000.0];
        let d = compute_percentile(&cumul, &bounds, 20.0, PercentileInterpolation::Phi).unwrap();
        assert!((d - 100.0).abs() < 1e-9, "{d}");
    }

    #[test]
    fn nan_percentile_gives_nan() {
        let d = compute_percentile(
            &[0.0, 100.0],
            &[1.0, 10.0],
            f64::NAN,
            PercentileInterpolation::Phi,
        )
        .unwrap();
        assert!(d.is_nan());
    }

    #[test]
    fn rejects_empty_and_mismatched_input() {
        assert_eq!(
            compute_percentile(&[], &[], 50.0, PercentileInterpolation::Phi),
            Err(PercentileError::Empty)
        );
        assert_eq!(
            compute_percentile(&[0.0, 100.0], &[1.0], 50.0, PercentileInterpolation::Phi),
            Err(PercentileError::LengthMismatch)
        );
    }

    #[test]
    fn percentile_set_is_increasing_for_a_valid_curve() {
        let cumul = [0.0, 5.0, 30.0, 70.0, 95.0, 100.0];
        let bounds = [1.0, 4.0, 16.0, 63.0, 250.0, 1000.0];
        let p = compute_percentiles(&cumul, &bounds, PercentileInterpolation::Phi).unwrap();
        let v = [p.p5, p.p10, p.p16, p.p25, p.p50, p.p75, p.p84, p.p90, p.p95];
        assert!(v.windows(2).all(|w| w[0] < w[1]), "{v:?}");
        assert_eq!(
            p.p50,
            compute_percentile(&cumul, &bounds, 50.0, PercentileInterpolation::Phi).unwrap()
        );
    }
}
