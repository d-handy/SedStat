"""Stokes' law settling-diameter calculation for the pipette method.

Computes the equivalent settling diameter from raw physical inputs (time,
depth, water temperature, particle density), for labs that record draw
conditions rather than a pre-computed diameter from a published
settling-time table. Method: Guy (1969); ISO 13317-2:2001, fixed pipette
method.

Limitation: no drag-coefficient correction. ISO 13317 sets the maximum
Reynolds number for Stokes law at 0.25, corresponding to 65 µm for quartz
in water at 20 C (Goossens, 2008) — the coarse-silt/fine-sand boundary
where pipette analysis normally stops anyway.

The computation runs in the Rust extension ``sedstat._core``.
"""

from __future__ import annotations

from sedstat import _core

_DEFAULT_PARTICLE_DENSITY_G_CM3 = 2.65  # quartz


def water_viscosity_pa_s(temp_c: float) -> float:
    """Dynamic viscosity of water (Pa*s) at *temp_c* (deg C).

    Vogel/Andrade-type correlation:
        eta(T) = 2.414e-5 * 10^(247.8 / (T + 133.15))
    Matches the Kestin, Sokolov & Wakeham (1978) reference values closely
    from ~10-40 C (e.g. ~1.002 mPa*s at 20 C, ~0.890 mPa*s at 25 C);
    accuracy degrades toward 0 C (~2% low against their ~1.792 mPa*s
    reference value). See REFERENCES.md.

    Raises:
        ValueError: If *temp_c* is outside 0-40 or NaN.
    """
    return _core.water_viscosity_pa_s(temp_c)


def water_density_kg_m3(temp_c: float) -> float:
    """Density of pure water (kg/m^3) at *temp_c* (deg C).

    Millero & Poisson (1981) / UNESCO (1981) pure-water polynomial, valid
    0-40 C. Reproduces the known non-monotonic shape (density maximum
    ~999.97 kg/m^3 near 4 C): density(4) > density(0) and density(4) >
    density(20).

    Raises:
        ValueError: If *temp_c* is outside 0-40 or NaN.
    """
    return _core.water_density_kg_m3(temp_c)


def stokes_settling_diameter_um(
    time_s: float,
    depth_cm: float,
    temp_c: float,
    particle_density_g_cm3: float = _DEFAULT_PARTICLE_DENSITY_G_CM3,
) -> float:
    """Equivalent settling diameter (µm) for a pipette draw.

    Args:
        time_s: Elapsed settling time since the suspension was mixed (s).
        depth_cm: Sampling depth below the suspension surface (cm).
        temp_c: Water temperature (deg C), 0-40.
        particle_density_g_cm3: Particle density (g/cm3); defaults to 2.65
            (quartz).

    Returns:
        The equivalent spherical diameter (µm) of the largest particle
        still in suspension at *depth_cm* after *time_s* — i.e. every
        particle finer than this diameter is present in the draw.

    Raises:
        ValueError: If *time_s* or *depth_cm* is not positive, *temp_c* is
            outside 0-40, or the particle is not denser than water.
    """
    return _core.stokes_settling_diameter_um(time_s, depth_cm, temp_c, particle_density_g_cm3)


def stokes_settling_time_s(
    diameter_um: float,
    depth_cm: float,
    temp_c: float,
    particle_density_g_cm3: float = _DEFAULT_PARTICLE_DENSITY_G_CM3,
) -> float:
    """Elapsed time (s) for a particle of *diameter_um* to settle past *depth_cm*.

    The algebraic inverse of :func:`stokes_settling_diameter_um` — lets a
    lab work out how long to wait before drawing a sample targeting a given
    equivalent diameter, and provides a clean round-trip identity for tests.

    Raises:
        ValueError: If *diameter_um* or *depth_cm* is not positive, *temp_c*
            is outside 0-40, or the particle is not denser than water.
    """
    return _core.stokes_settling_time_s(diameter_um, depth_cm, temp_c, particle_density_g_cm3)
