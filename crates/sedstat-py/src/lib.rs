//! PyO3 bindings for `sedstat-core`, built by maturin as `sedstat._core`.

#[pyo3::pymodule]
mod _core {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use sedstat_core::bimodality;
    use sedstat_core::classification::{self, Measure, Scheme};
    use sedstat_core::fractions::{self, Fractions};
    use sedstat_core::io::beckman_coulter::{self, DeviceStats};
    use sedstat_core::io::sieve_pipette::{
        self, CsvSample, Distribution, OverlapStrategy, PipetteBasis, PipetteRow, Settling,
        SieveRow,
    };
    use sedstat_core::percentiles::PercentileInterpolation;
    use sedstat_core::statistics::{self, ArithmeticMidpoint, FolkWardStats, MomentStats};
    use sedstat_core::stokes;

    fn value_error(e: impl std::fmt::Display) -> PyErr {
        PyValueError::new_err(e.to_string())
    }

    fn moment_list(m: MomentStats) -> [f64; 4] {
        [m.mean, m.std, m.skewness, m.kurtosis]
    }

    fn folk_ward_list(s: FolkWardStats) -> [f64; 4] {
        [s.mean, s.std, s.skewness, s.kurtosis]
    }

    type AvContent = (
        Vec<f64>,
        Vec<f64>,
        Option<f64>,
        Option<String>,
        Option<f64>,
        Option<String>,
        Option<i64>,
        [Option<f64>; 11],
        Vec<(String, String)>,
    );

    fn device_stats_list(d: DeviceStats) -> [Option<f64>; 11] {
        [
            d.mean_um,
            d.mode_um,
            d.median_um,
            d.std_um,
            d.skew,
            d.excess_kurtosis,
            d.fw_mean_phi,
            d.fw_median_phi,
            d.fw_std_phi,
            d.fw_skew,
            d.fw_kurt,
        ]
    }

    /// Returns classes, values, concentration, group ID, density, operator,
    /// number of runs, the device statistics in `LSRecord` order, and the
    /// extra metadata as pairs.
    #[pyfunction]
    fn parse_av(content: &[u8], name: &str) -> PyResult<AvContent> {
        let av = beckman_coulter::parse_av(content, name).map_err(value_error)?;
        Ok((
            av.classes_um,
            av.values,
            av.concentration,
            av.group_id,
            av.density,
            av.operator,
            av.num_runs,
            device_stats_list(av.device),
            av.extra_meta,
        ))
    }

    /// `(mesh_um, weight_g, is_pan)` of one sieve row.
    type SieveTuple = (f64, f64, bool);
    /// `(finer_pct, size_um, time_s, depth_cm, temp_c, density_g_cm3)` of one draw.
    type PipetteTuple = (
        f64,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
    );

    fn sieve_rows(rows: Vec<SieveTuple>) -> Vec<SieveRow> {
        rows.into_iter()
            .map(|(mesh_um, weight_g, is_pan)| SieveRow {
                mesh_um,
                weight_g,
                is_pan,
            })
            .collect()
    }

    fn pipette_rows(rows: Vec<PipetteTuple>) -> Vec<PipetteRow> {
        rows.into_iter()
            .map(
                |(finer_pct, size_um, time_s, depth_cm, temp_c, density_g_cm3)| PipetteRow {
                    finer_pct,
                    size_um,
                    time_s,
                    depth_cm,
                    temp_c,
                    density_g_cm3,
                },
            )
            .collect()
    }

    fn distribution_pair(d: Distribution) -> (Vec<f64>, Vec<f64>) {
        (d.classes_um, d.values)
    }

    #[pyfunction]
    fn sieve_to_distribution(rows: Vec<SieveTuple>) -> PyResult<(Vec<f64>, Vec<f64>)> {
        sieve_pipette::sieve_to_distribution(&sieve_rows(rows))
            .map(distribution_pair)
            .map_err(value_error)
    }

    #[pyfunction]
    fn pipette_to_distribution(rows: Vec<PipetteTuple>) -> PyResult<(Vec<f64>, Vec<f64>)> {
        sieve_pipette::pipette_to_distribution(&pipette_rows(rows))
            .map(distribution_pair)
            .map_err(value_error)
    }

    #[pyfunction]
    fn combine_sieve_pipette(
        sieve: Vec<SieveTuple>,
        pipette: Vec<PipetteTuple>,
        pipette_basis: &str,
        overlap_strategy: &str,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let basis: PipetteBasis = pipette_basis.parse().map_err(value_error)?;
        let overlap: OverlapStrategy = overlap_strategy.parse().map_err(value_error)?;
        sieve_pipette::combine_sieve_pipette(
            &sieve_rows(sieve),
            &pipette_rows(pipette),
            basis,
            overlap,
        )
        .map(distribution_pair)
        .map_err(value_error)
    }

    type ResolvedDistribution = Option<(Vec<f64>, Vec<f64>, &'static str)>;

    /// Returns classes, values and the method name, or `None` without rows.
    #[pyfunction]
    fn resolve_sieve_pipette_distribution(
        sieve: Vec<SieveTuple>,
        pipette: Vec<PipetteTuple>,
        pipette_basis: &str,
        overlap_strategy: &str,
    ) -> PyResult<ResolvedDistribution> {
        let basis: PipetteBasis = pipette_basis.parse().map_err(value_error)?;
        let overlap: OverlapStrategy = overlap_strategy.parse().map_err(value_error)?;
        let resolved = sieve_pipette::resolve_distribution(
            &sieve_rows(sieve),
            &pipette_rows(pipette),
            basis,
            overlap,
        )
        .map_err(value_error)?;
        Ok(resolved.map(|(d, method)| (d.classes_um, d.values, method.as_str())))
    }

    /// `(mesh_um, weight_g, group_id, is_pan)` of a sieve row read from CSV.
    type CsvSieveTuple = (f64, f64, Option<String>, bool);
    /// `(finer_pct, group_id, size_um, time_s, depth_cm, temp_c, density_g_cm3)`.
    type CsvPipetteTuple = (
        f64,
        Option<String>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
        Option<f64>,
    );
    /// `(group_id, method, classes_um, values, sieve rows, pipette rows,
    /// oversize_excluded_weight_g)` of one sample.
    type CsvSampleTuple = (
        String,
        &'static str,
        Vec<f64>,
        Vec<f64>,
        Vec<CsvSieveTuple>,
        Vec<CsvPipetteTuple>,
        Option<f64>,
    );

    fn csv_sample_tuple(s: CsvSample) -> CsvSampleTuple {
        (
            s.group_id,
            s.method.as_str(),
            s.distribution.classes_um,
            s.distribution.values,
            s.sieve_rows
                .into_iter()
                .map(|(g, r)| (r.mesh_um, r.weight_g, g, r.is_pan))
                .collect(),
            s.pipette_rows
                .into_iter()
                .map(|(g, r)| {
                    (
                        r.finer_pct,
                        g,
                        r.size_um,
                        r.time_s,
                        r.depth_cm,
                        r.temp_c,
                        r.density_g_cm3,
                    )
                })
                .collect(),
            s.oversize_excluded_weight_g,
        )
    }

    #[pyfunction]
    fn read_sieve_pipette_csv(
        content: &[u8],
        name: &str,
        pipette_basis: &str,
        overlap_strategy: &str,
    ) -> PyResult<Vec<CsvSampleTuple>> {
        let basis: PipetteBasis = pipette_basis.parse().map_err(value_error)?;
        let overlap: OverlapStrategy = overlap_strategy.parse().map_err(value_error)?;
        let samples = sieve_pipette::read_sieve_pipette_csv(content, name, basis, overlap)
            .map_err(value_error)?;
        Ok(samples.into_iter().map(csv_sample_tuple).collect())
    }

    #[pyfunction]
    fn write_sieve_pipette_csv(
        sieve: Vec<SieveTuple>,
        pipette: Vec<PipetteTuple>,
        group_id: &str,
    ) -> String {
        sieve_pipette::write_sieve_pipette_csv(&sieve_rows(sieve), &pipette_rows(pipette), group_id)
    }

    #[pyfunction]
    fn write_sieve_pipette_template(
        group_ids: Vec<String>,
        meshes_um: Vec<f64>,
        pipette_diameters_um: Vec<f64>,
        depth_cm: Option<f64>,
        temp_c: Option<f64>,
        density_g_cm3: Option<f64>,
    ) -> PyResult<String> {
        let settling = Settling {
            depth_cm,
            temp_c,
            density_g_cm3,
        };
        sieve_pipette::write_sieve_pipette_template(
            &group_ids,
            &meshes_um,
            &pipette_diameters_um,
            settling,
        )
        .map_err(value_error)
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

    #[pyfunction]
    #[pyo3(signature = (classes_um, values, pct, finest_lower_um=None, percentile_interpolation="PHI"))]
    fn compute_percentile(
        classes_um: Vec<f64>,
        values: Vec<f64>,
        pct: f64,
        finest_lower_um: Option<f64>,
        percentile_interpolation: &str,
    ) -> PyResult<f64> {
        let interpolation: PercentileInterpolation =
            percentile_interpolation.parse().map_err(value_error)?;
        statistics::compute_percentile(&classes_um, &values, pct, finest_lower_um, interpolation)
            .map_err(value_error)
    }

    /// The normalised values; the arithmetic, geometric and logarithmic
    /// moments and Folk & Ward log and geo, each as mean, std, skewness,
    /// kurtosis; P5, P10, P16, P25, P50, P75, P84, P90 and P95; the fractions as in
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
    #[pyo3(signature = (
        classes_um,
        values,
        scheme,
        finest_lower_um=None,
        percentile_interpolation="PHI",
        arithmetic_midpoint="ARITHMETIC",
    ))]
    fn compute_all(
        classes_um: Vec<f64>,
        values: Vec<f64>,
        scheme: &str,
        finest_lower_um: Option<f64>,
        percentile_interpolation: &str,
        arithmetic_midpoint: &str,
    ) -> PyResult<AllStatistics> {
        let scheme: Scheme = scheme.parse().map_err(value_error)?;
        let interpolation: PercentileInterpolation =
            percentile_interpolation.parse().map_err(value_error)?;
        let midpoint: ArithmeticMidpoint = arithmetic_midpoint.parse().map_err(value_error)?;
        let s = statistics::compute_all(
            &classes_um,
            &values,
            scheme,
            finest_lower_um,
            interpolation,
            midpoint,
        )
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
