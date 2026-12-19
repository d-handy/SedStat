//! Stokes' law settling diameter for the pipette method (Guy 1969;
//! ISO 13317-2:2001). No drag-coefficient correction: ISO 13317 limits
//! Stokes' law to Reynolds numbers below 0.25, about 65 µm for quartz in
//! water at 20 °C (Goossens 2008).

use std::fmt;

/// Standard gravity in m/s².
const G_M_S2: f64 = 9.80665;

/// Range in °C for which the viscosity and density correlations are valid.
const TEMP_MIN_C: f64 = 0.0;
const TEMP_MAX_C: f64 = 40.0;

/// An input outside the range the calculation is defined for.
#[derive(Debug, Clone, PartialEq)]
pub enum StokesError {
    TempOutOfRange {
        temp_c: f64,
    },
    NonPositiveTime {
        time_s: f64,
    },
    NonPositiveDepth {
        depth_cm: f64,
    },
    NonPositiveDiameter {
        diameter_um: f64,
    },
    ParticleNotDenserThanWater {
        particle_density_g_cm3: f64,
        temp_c: f64,
        water_density_g_cm3: f64,
    },
}

// The messages match the former Python implementation. `{:?}` prints floats
// the way Python's repr does (41.0, 0.1), except NaN.
impl fmt::Display for StokesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TempOutOfRange { temp_c } => write!(
                f,
                "temp_c must be between {TEMP_MIN_C:.0} and {TEMP_MAX_C:.0} (the range the \
                 viscosity/density correlations below are valid for); got {temp_c:?}."
            ),
            Self::NonPositiveTime { time_s } => {
                write!(f, "time_s must be positive; got {time_s:?}.")
            }
            Self::NonPositiveDepth { depth_cm } => {
                write!(f, "depth_cm must be positive; got {depth_cm:?}.")
            }
            Self::NonPositiveDiameter { diameter_um } => {
                write!(f, "diameter_um must be positive; got {diameter_um:?}.")
            }
            Self::ParticleNotDenserThanWater {
                particle_density_g_cm3,
                temp_c,
                water_density_g_cm3,
            } => write!(
                f,
                "particle_density_g_cm3 ({particle_density_g_cm3:?}) must exceed the water \
                 density at {temp_c:?} C ({water_density_g_cm3:.4} g/cm3) — a particle this \
                 light would not settle by gravity."
            ),
        }
    }
}

impl std::error::Error for StokesError {}

fn validate_temp_c(temp_c: f64) -> Result<(), StokesError> {
    // `contains` is false for NaN, so NaN is rejected.
    if (TEMP_MIN_C..=TEMP_MAX_C).contains(&temp_c) {
        Ok(())
    } else {
        Err(StokesError::TempOutOfRange { temp_c })
    }
}

/// Dynamic viscosity of water in Pa·s.
///
/// Vogel-type correlation `2.414e-5 · 10^(247.8 / (T + 133.15))`. Within
/// 0.1 % of Kestin, Sokolov & Wakeham (1978) at 20 and 25 °C, about 2 % low
/// at 0 °C.
pub fn water_viscosity_pa_s(temp_c: f64) -> Result<f64, StokesError> {
    validate_temp_c(temp_c)?;
    Ok(2.414e-5 * 10f64.powf(247.8 / (temp_c + 133.15)))
}

/// Density of pure water in kg/m³, from the Millero & Poisson (1981) /
/// UNESCO (1981) polynomial.
pub fn water_density_kg_m3(temp_c: f64) -> Result<f64, StokesError> {
    validate_temp_c(temp_c)?;
    let t = temp_c;
    Ok(
        999.842594 + 6.793952e-2 * t - 9.095290e-3 * t.powf(2.0) + 1.001685e-4 * t.powf(3.0)
            - 1.120083e-6 * t.powf(4.0)
            + 6.536336e-9 * t.powf(5.0),
    )
}

/// Checks shared by both settling functions. Returns the water density in
/// kg/m³ so the callers do not compute it twice.
fn validate_settling_inputs(
    time_s: f64,
    depth_cm: f64,
    temp_c: f64,
    particle_density_g_cm3: f64,
) -> Result<f64, StokesError> {
    // `<=` rather than `!(> 0)`: NaN passes, as in the Python version.
    if time_s <= 0.0 {
        return Err(StokesError::NonPositiveTime { time_s });
    }
    if depth_cm <= 0.0 {
        return Err(StokesError::NonPositiveDepth { depth_cm });
    }
    let rho_f_kg_m3 = water_density_kg_m3(temp_c)?;
    let water_density_g_cm3 = rho_f_kg_m3 / 1000.0;
    if particle_density_g_cm3 <= water_density_g_cm3 {
        return Err(StokesError::ParticleNotDenserThanWater {
            particle_density_g_cm3,
            temp_c,
            water_density_g_cm3,
        });
    }
    Ok(rho_f_kg_m3)
}

/// Equivalent spherical diameter in µm of the largest particle still in
/// suspension at `depth_cm` after `time_s`.
pub fn stokes_settling_diameter_um(
    time_s: f64,
    depth_cm: f64,
    temp_c: f64,
    particle_density_g_cm3: f64,
) -> Result<f64, StokesError> {
    let rho_f = validate_settling_inputs(time_s, depth_cm, temp_c, particle_density_g_cm3)?;
    let h_m = depth_cm / 100.0;
    let rho_s = particle_density_g_cm3 * 1000.0;
    let eta = water_viscosity_pa_s(temp_c)?;
    let d_m = (18.0 * eta * h_m / (time_s * (rho_s - rho_f) * G_M_S2)).sqrt();
    Ok(d_m * 1e6)
}

/// Time in s for a particle of `diameter_um` to settle past `depth_cm`; the
/// inverse of [`stokes_settling_diameter_um`].
pub fn stokes_settling_time_s(
    diameter_um: f64,
    depth_cm: f64,
    temp_c: f64,
    particle_density_g_cm3: f64,
) -> Result<f64, StokesError> {
    if diameter_um <= 0.0 {
        return Err(StokesError::NonPositiveDiameter { diameter_um });
    }
    let rho_f = validate_settling_inputs(1.0, depth_cm, temp_c, particle_density_g_cm3)?;
    let h_m = depth_cm / 100.0;
    let rho_s = particle_density_g_cm3 * 1000.0;
    let eta = water_viscosity_pa_s(temp_c)?;
    let d_m = diameter_um / 1e6;
    Ok(18.0 * eta * h_m / (d_m.powf(2.0) * (rho_s - rho_f) * G_M_S2))
}

#[cfg(test)]
mod tests {
    use super::*;

    const QUARTZ_G_CM3: f64 = 2.65;

    fn rel_diff(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]
    fn viscosity_matches_kestin_reference_values() {
        assert!(rel_diff(water_viscosity_pa_s(20.0).unwrap(), 1.002e-3) < 1e-3);
        assert!(rel_diff(water_viscosity_pa_s(25.0).unwrap(), 0.890e-3) < 1e-3);
    }

    #[test]
    fn viscosity_decreases_with_temperature() {
        let values: Vec<f64> = [0.0, 10.0, 20.0, 30.0, 40.0]
            .iter()
            .map(|&t| water_viscosity_pa_s(t).unwrap())
            .collect();
        assert!(values.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn density_matches_reference_values() {
        assert!((water_density_kg_m3(0.0).unwrap() - 999.84).abs() < 0.01);
        assert!((water_density_kg_m3(20.0).unwrap() - 998.21).abs() < 0.01);
        assert!((water_density_kg_m3(40.0).unwrap() - 992.22).abs() < 0.01);
    }

    #[test]
    fn density_has_its_maximum_near_4c() {
        let at_4 = water_density_kg_m3(4.0).unwrap();
        assert!(at_4 > water_density_kg_m3(0.0).unwrap());
        assert!(at_4 > water_density_kg_m3(20.0).unwrap());
    }

    #[test]
    fn temperature_range_is_inclusive_and_rejects_nan() {
        assert!(water_viscosity_pa_s(0.0).is_ok());
        assert!(water_viscosity_pa_s(40.0).is_ok());
        for t in [-0.01, 40.01, f64::NAN] {
            assert!(matches!(
                water_density_kg_m3(t),
                Err(StokesError::TempOutOfRange { .. })
            ));
        }
    }

    // Krumbein & Pettijohn (1938), p. 102: a 0.05 mm quartz sphere settles
    // at 0.196 cm/s in water at 15 °C and 0.223 cm/s at 20 °C.
    #[test]
    fn recovers_50_um_quartz_sphere_from_krumbein_pettijohn() {
        for (temp_c, v_cm_s) in [(15.0, 0.196), (20.0, 0.223)] {
            let depth_cm = 10.0;
            let time_s = depth_cm / v_cm_s;
            let d = stokes_settling_diameter_um(time_s, depth_cm, temp_c, QUARTZ_G_CM3).unwrap();
            assert!(rel_diff(d, 50.0) < 0.02, "{temp_c} °C: {d} µm");
        }
    }

    #[test]
    fn settling_time_inverts_settling_diameter() {
        let d = stokes_settling_diameter_um(3600.0, 10.0, 20.0, QUARTZ_G_CM3).unwrap();
        let t = stokes_settling_time_s(d, 10.0, 20.0, QUARTZ_G_CM3).unwrap();
        assert!(rel_diff(t, 3600.0) < 1e-9);
    }

    #[test]
    fn invalid_settling_inputs_are_rejected() {
        let e = |r: Result<f64, StokesError>| r.unwrap_err();
        assert!(matches!(
            e(stokes_settling_diameter_um(0.0, 10.0, 20.0, QUARTZ_G_CM3)),
            StokesError::NonPositiveTime { .. }
        ));
        assert!(matches!(
            e(stokes_settling_diameter_um(60.0, 0.0, 20.0, QUARTZ_G_CM3)),
            StokesError::NonPositiveDepth { .. }
        ));
        assert!(matches!(
            e(stokes_settling_diameter_um(60.0, 10.0, 41.0, QUARTZ_G_CM3)),
            StokesError::TempOutOfRange { .. }
        ));
        let water_g_cm3 = water_density_kg_m3(20.0).unwrap() / 1000.0;
        assert!(matches!(
            e(stokes_settling_diameter_um(60.0, 10.0, 20.0, water_g_cm3)),
            StokesError::ParticleNotDenserThanWater { .. }
        ));
        assert!(matches!(
            e(stokes_settling_time_s(0.0, 10.0, 20.0, QUARTZ_G_CM3)),
            StokesError::NonPositiveDiameter { .. }
        ));
    }

    #[test]
    fn nan_time_passes_validation_as_in_python() {
        let d = stokes_settling_diameter_um(f64::NAN, 10.0, 20.0, QUARTZ_G_CM3).unwrap();
        assert!(d.is_nan());
    }

    #[test]
    fn messages_match_the_python_wording() {
        assert_eq!(
            StokesError::NonPositiveTime { time_s: -1.0 }.to_string(),
            "time_s must be positive; got -1.0."
        );
        assert_eq!(
            StokesError::TempOutOfRange { temp_c: 41.0 }.to_string(),
            "temp_c must be between 0 and 40 (the range the viscosity/density correlations \
             below are valid for); got 41.0."
        );
    }
}
