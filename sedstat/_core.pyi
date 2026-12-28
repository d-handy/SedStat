def water_viscosity_pa_s(temp_c: float) -> float: ...
def water_density_kg_m3(temp_c: float) -> float: ...
def stokes_settling_diameter_um(
    time_s: float, depth_cm: float, temp_c: float, particle_density_g_cm3: float
) -> float: ...
def stokes_settling_time_s(
    diameter_um: float, depth_cm: float, temp_c: float, particle_density_g_cm3: float
) -> float: ...
def compute_fractions(
    upper_bounds_um: list[float], values: list[float], scheme: str
) -> list[float]: ...
def compute_percentile(
    classes_um: list[float],
    values: list[float],
    pct: float,
    finest_lower_um: float | None = None,
    percentile_interpolation: str = "PHI",
) -> float: ...
def compute_all(
    classes_um: list[float],
    values: list[float],
    scheme: str,
    finest_lower_um: float | None = None,
    percentile_interpolation: str = "PHI",
    arithmetic_midpoint: str = "ARITHMETIC",
) -> tuple[
    list[float],
    list[list[float]],
    list[float],
    list[float],
    list[tuple[str, str | None]],
    tuple[float, bool],
]: ...
def classify(measure: str, value: float, scheme: str) -> str | None: ...
def sorting_class_names(scheme: str) -> list[str]: ...
def detect_modes(
    classes_um: list[float],
    values: list[float],
    min_pct: float,
    smooth_window: int,
    min_prominence: float | None,
    min_separation: float | None,
) -> list[tuple[float, float]]: ...
def bimodality_coefficient(skewness: float, kurtosis: float) -> float: ...
def parse_av(
    content: bytes, name: str
) -> tuple[
    list[float],
    list[float],
    float | None,
    str | None,
    float | None,
    str | None,
    int | None,
    list[float | None],
    list[tuple[str, str]],
]: ...
def sieve_to_distribution(
    rows: list[tuple[float, float, bool]],
) -> tuple[list[float], list[float]]: ...
def pipette_to_distribution(
    rows: list[tuple[float, float | None, float | None, float | None, float | None, float | None]],
) -> tuple[list[float], list[float]]: ...
def combine_sieve_pipette(
    sieve: list[tuple[float, float, bool]],
    pipette: list[
        tuple[float, float | None, float | None, float | None, float | None, float | None]
    ],
    pipette_basis: str,
    overlap_strategy: str,
) -> tuple[list[float], list[float]]: ...
def resolve_sieve_pipette_distribution(
    sieve: list[tuple[float, float, bool]],
    pipette: list[
        tuple[float, float | None, float | None, float | None, float | None, float | None]
    ],
    pipette_basis: str,
    overlap_strategy: str,
) -> tuple[list[float], list[float], str] | None: ...
def read_sieve_pipette_csv(
    content: bytes, name: str, pipette_basis: str, overlap_strategy: str
) -> list[
    tuple[
        str,
        str,
        list[float],
        list[float],
        list[tuple[float, float, str | None, bool]],
        list[
            tuple[
                float,
                str | None,
                float | None,
                float | None,
                float | None,
                float | None,
                float | None,
            ]
        ],
        float | None,
    ]
]: ...
def write_sieve_pipette_csv(
    sieve: list[tuple[float, float, bool]],
    pipette: list[
        tuple[float, float | None, float | None, float | None, float | None, float | None]
    ],
    group_id: str,
) -> str: ...
def write_sieve_pipette_template(
    group_ids: list[str],
    meshes_um: list[float],
    pipette_diameters_um: list[float],
    depth_cm: float | None,
    temp_c: float | None,
    density_g_cm3: float | None,
) -> str: ...
