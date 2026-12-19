//! PyO3 bindings for `sedstat-core`, built by maturin as `sedstat._core`.

#[pyo3::pymodule]
mod _core {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use sedstat_core::stokes;

    fn value_error(e: stokes::StokesError) -> PyErr {
        PyValueError::new_err(e.to_string())
    }

    #[pyfunction]
    fn water_viscosity_pa_s(temp_c: f64) -> PyResult<f64> {
        stokes::water_viscosity_pa_s(temp_c).map_err(value_error)
    }

    #[pyfunction]
    fn water_density_kg_m3(temp_c: f64) -> PyResult<f64> {
        stokes::water_density_kg_m3(temp_c).map_err(value_error)
    }

    #[pyfunction]
    fn stokes_settling_diameter_um(
        time_s: f64,
        depth_cm: f64,
        temp_c: f64,
        particle_density_g_cm3: f64,
    ) -> PyResult<f64> {
        stokes::stokes_settling_diameter_um(time_s, depth_cm, temp_c, particle_density_g_cm3)
            .map_err(value_error)
    }

    #[pyfunction]
    fn stokes_settling_time_s(
        diameter_um: f64,
        depth_cm: f64,
        temp_c: f64,
        particle_density_g_cm3: f64,
    ) -> PyResult<f64> {
        stokes::stokes_settling_time_s(diameter_um, depth_cm, temp_c, particle_density_g_cm3)
            .map_err(value_error)
    }
}
