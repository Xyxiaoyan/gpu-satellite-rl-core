"""Single-layer exponential atmosphere; values outside the validity range are NaN."""

import jax.numpy as jnp


def density(altitude_m, time_s, position_eci_m, atmosphere_params):
    """Density kg/m^3; time and ECI position are reserved for future models."""
    del time_s, position_eci_m
    p = atmosphere_params
    exponent = -(altitude_m - p.h_ref_m) / p.scale_height_m
    value = p.rho_ref_kg_m3 * jnp.exp(jnp.clip(exponent, -80.0, 80.0))
    valid = (altitude_m >= p.min_valid_altitude_m) & (altitude_m <= p.max_valid_altitude_m)
    return jnp.where(valid, value, jnp.nan)
