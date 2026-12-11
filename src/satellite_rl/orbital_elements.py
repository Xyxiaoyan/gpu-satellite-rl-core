"""Nonsingular near-circular diagnostics derived from ECI Cartesian state."""

import jax.numpy as jnp

from satellite_rl.constants import J2, MU_EARTH, R_EARTH


def gravitational_potential(position, include_j2=True):
    """Specific gravitational potential (J/kg), whose negative gradient is gravity."""
    radius = jnp.linalg.norm(position, axis=-1)
    p2 = 0.5*(3*(position[..., 2]/radius)**2-1)
    return -MU_EARTH/radius + include_j2*MU_EARTH*J2*R_EARTH**2*p2/radius**3


def energy_semimajor_axis(state, include_j2=True):
    """Energy-equivalent length, NOT a mean orbital element.

    Conserved for the static two-body + J2 model without drag/thrust. It
    measures nonconservative orbital energy changes without J2 short periods.
    """
    energy = 0.5*jnp.sum(state[..., 3:6]**2, axis=-1) + gravitational_potential(
        state[..., :3], include_j2)
    return -MU_EARTH/(2*energy)


def initial_state(altitude_m, eccentricity, inclination_deg, mass_kg, phase_rad=0.0,
                  dtype=jnp.float64):
    """Perigee at ECI +x, RAAN and argument of perigee zero, phase=true anomaly."""
    e = jnp.asarray(eccentricity, dtype=dtype)
    f = jnp.asarray(phase_rad, dtype=dtype)
    inc = jnp.deg2rad(jnp.asarray(inclination_deg, dtype=dtype))
    a = jnp.asarray(R_EARTH + altitude_m, dtype=dtype)
    p = a * (1 - e * e)
    radius = p / (1 + e * jnp.cos(f))
    speed_factor = jnp.sqrt(MU_EARTH / p)
    position = jnp.stack((radius * jnp.cos(f), radius * jnp.sin(f) * jnp.cos(inc),
                           radius * jnp.sin(f) * jnp.sin(inc)))
    velocity = jnp.stack((-speed_factor * jnp.sin(f),
                           speed_factor * (e + jnp.cos(f)) * jnp.cos(inc),
                           speed_factor * (e + jnp.cos(f)) * jnp.sin(inc)))
    return jnp.concatenate((position, velocity, jnp.asarray([mass_kg], dtype=dtype)))


def elements(state):
    r, v = state[..., :3], state[..., 3:6]
    radius = jnp.linalg.norm(r, axis=-1)
    v2 = jnp.sum(v * v, axis=-1)
    energy = 0.5 * v2 - MU_EARTH / radius
    hvec = jnp.cross(r, v)
    evec = jnp.cross(v, hvec) / MU_EARTH - r / radius[..., None]
    return {"altitude_m": radius - R_EARTH, "semimajor_axis_m": -MU_EARTH / (2 * energy),
            "eccentricity": jnp.linalg.norm(evec, axis=-1), "e_vec": evec,
            "specific_energy_j_kg": energy, "angular_momentum_m2_s": jnp.linalg.norm(hvec, axis=-1)}
