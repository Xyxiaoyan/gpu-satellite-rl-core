"""Signed along-velocity thrust and propellant use."""

import jax.numpy as jnp

from satellite_rl.constants import G0


def thrust_acceleration(velocity_m_s, mass_kg, signed_thrust_n):
    speed = jnp.linalg.norm(velocity_m_s, axis=-1, keepdims=True)
    unit = velocity_m_s / jnp.maximum(speed, 1e-12)
    return jnp.asarray(signed_thrust_n)[..., None] * unit / jnp.asarray(mass_kg)[..., None]


def mass_flow_kg_s(signed_thrust_n, isp_s):
    return -jnp.abs(signed_thrust_n) / (isp_s * G0)


def available_burn_time_s(mass_kg, dry_mass_kg, signed_thrust_n, isp_s):
    return jnp.maximum(mass_kg - dry_mass_kg, 0.0) * isp_s * G0 / jnp.maximum(jnp.abs(signed_thrust_n), 1e-30)
