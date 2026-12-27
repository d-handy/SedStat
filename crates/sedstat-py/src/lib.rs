//! PyO3 bindings for `sedstat-core`, built by maturin as `sedstat._core`.

#[pyo3::pymodule]
mod _core {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use sedstat_core::bimodality;
    use sedstat_core::classification::{self, Measure, Scheme};
    use sedstat_core::fractions::{self, Fractions};
    use sedstat_core::statistics::{self, FolkWardStats, MomentStats};
    use sedstat_core::{percentiles, stokes};

    fn value_error(e: impl std::fmt::Display) -> PyErr {
        PyValueError::new_err(e.to_string())
    }

    fn moment_list(m: MomentStats) -> [f64; 4] {
        [m.mean, m.std, m.skewness, m.kurtosis]
    }

    fn folk_ward_list(s: FolkWardStats) -> [f64; 4] {
        [s.mean, s.std, s.skewness, s.kurtosis]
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

    #[pyfunction]
    fn compute_percentile(cumul: Vec<f64>, boundaries_um: Vec<f64>, pct: f64) -> PyResult<f64> {
        percentiles::compute_percentile(&cumul, &boundaries_um, pct).map_err(value_error)
    }

    /// Returns P5, P10, P16, P25, P50, P75, P84, P90, P95.
    #[pyfunction]
    fn compute_percentiles(cumul: Vec<f64>, boundaries_um: Vec<f64>) -> PyResult<[f64; 9]> {
        let p = percentiles::compute_percentiles(&cumul, &boundaries_um).map_err(value_error)?;
        Ok([p.p5, p.p10, p.p16, p.p25, p.p50, p.p75, p.p84, p.p90, p.p95])
    }

    /// Returns clay, fine/medium/coarse silt, fine/medium/coarse sand, gravel.
    #[pyfunction]
    fn compute_fractions(
        upper_bounds_um: Vec<f64>,
        values: Vec<f64>,
        scheme: &str,
    ) -> PyResult<[f64; 8]> {
        let boundary = scheme
            .parse::<Scheme>()
            .map_err(value_error)?
            .silt_sand_boundary();
        Ok(fraction_list(
            fractions::compute_fractions(&upper_bounds_um, &values, boundary)
                .map_err(value_error)?,
        ))
    }

    fn fraction_list(f: Fractions) -> [f64; 8] {
        [
            f.clay,
            f.fine_silt,
            f.medium_silt,
            f.coarse_silt,
            f.fine_sand,
            f.medium_sand,
            f.coarse_sand,
            f.gravel,
        ]
    }

    /// Returns mean, std, skewness, kurtosis, as do the four functions below.
    #[pyfunction]
    fn moments_arithmetic(midpoints_um: Vec<f64>, values: Vec<f64>) -> PyResult<[f64; 4]> {
        statistics::moments_arithmetic(&midpoints_um, &values)
            .map(moment_list)
            .map_err(value_error)
    }

    #[pyfunction]
    fn moments_geometric(midpoints_um: Vec<f64>, values: Vec<f64>) -> PyResult<[f64; 4]> {
        statistics::moments_geometric(&midpoints_um, &values)
            .map(moment_list)
            .map_err(value_error)
    }

    #[pyfunction]
    fn moments_logarithmic(midpoints_phi: Vec<f64>, values: Vec<f64>) -> PyResult<[f64; 4]> {
        statistics::moments_logarithmic(&midpoints_phi, &values)
            .map(moment_list)
            .map_err(value_error)
    }

    #[pyfunction]
    fn folk_ward_logarithmic(cumul: Vec<f64>, phi: Vec<f64>) -> PyResult<[f64; 4]> {
        statistics::folk_ward_logarithmic(&cumul, &phi)
            .map(folk_ward_list)
            .map_err(value_error)
    }

    #[pyfunction]
    fn folk_ward_geometric(cumul: Vec<f64>, um: Vec<f64>) -> PyResult<[f64; 4]> {
        statistics::folk_ward_geometric(&cumul, &um)
            .map(folk_ward_list)
            .map_err(value_error)
    }

    #[pyfunction]
    #[pyo3(signature = (classes_um, values, pct, finest_lower_um=None))]
    fn compute_percentile_from_distribution(
        classes_um: Vec<f64>,
        values: Vec<f64>,
        pct: f64,
        finest_lower_um: Option<f64>,
    ) -> PyResult<f64> {
        statistics::compute_percentile(&classes_um, &values, pct, finest_lower_um)
            .map_err(value_error)
    }

    /// The normalised values; the arithmetic, geometric and logarithmic
    /// moments and Folk & Ward log and geo, each as mean, std, skewness,
    /// kurtosis; P5 to P95 as in `compute_percentiles`; the fractions as in
    /// `compute_fractions`; the descriptions as key/name pairs; and the lower
    /// boundary of the finest class with whether it was assumed.
    type AllStatistics = (
        Vec<f64>,
        [[f64; 4]; 5],
        [f64; 9],
        [f64; 8],
        Vec<(&'static str, Option<&'static str>)>,
        (f64, bool),
    );

    #[pyfunction]
    #[pyo3(signature = (classes_um, values, scheme, finest_lower_um=None))]
    fn compute_all(
        classes_um: Vec<f64>,
        values: Vec<f64>,
        scheme: &str,
        finest_lower_um: Option<f64>,
    ) -> PyResult<AllStatistics> {
        let scheme: Scheme = scheme.parse().map_err(value_error)?;
        let s = statistics::compute_all(&classes_um, &values, scheme, finest_lower_um)
            .map_err(value_error)?;
        let p = s.percentiles;
        Ok((
            s.values,
            [
                moment_list(s.arithmetic),
                moment_list(s.geometric),
                moment_list(s.logarithmic),
                folk_ward_list(s.folk_ward_log),
                folk_ward_list(s.folk_ward_geo),
            ],
            [p.p5, p.p10, p.p16, p.p25, p.p50, p.p75, p.p84, p.p90, p.p95],
            fraction_list(s.fractions),
            s.descriptions,
            (s.finest_lower_um, s.finest_lower_assumed),
        ))
    }

    /// Class name of `value`; `measure` is a `Classifier` method name and
    /// `scheme` a `ClassificationScheme` member name.
    #[pyfunction]
    fn classify(measure: &str, value: f64, scheme: &str) -> PyResult<Option<&'static str>> {
        let measure: Measure = measure.parse().map_err(value_error)?;
        let scheme: Scheme = scheme.parse().map_err(value_error)?;
        Ok(classification::classify(measure, value, scheme))
    }

    #[pyfunction]
    fn sorting_class_names(scheme: &str) -> PyResult<Vec<&'static str>> {
        let scheme: Scheme = scheme.parse().map_err(value_error)?;
        Ok(classification::sorting_class_names(scheme))
    }

    /// A negative `smooth_window` skips the smoothing, as 0 and 1 do.
    #[pyfunction]
    fn detect_modes(
        classes_um: Vec<f64>,
        values: Vec<f64>,
        min_pct: f64,
        smooth_window: i64,
        min_prominence: Option<f64>,
        min_separation: Option<f64>,
    ) -> PyResult<Vec<(f64, f64)>> {
        bimodality::detect_modes(
            &classes_um,
            &values,
            min_pct,
            usize::try_from(smooth_window).unwrap_or(0),
            min_prominence,
            min_separation,
        )
        .map_err(value_error)
    }

    #[pyfunction]
    fn bimodality_coefficient(skewness: f64, kurtosis: f64) -> f64 {
        bimodality::bimodality_coefficient(skewness, kurtosis)
    }
}
