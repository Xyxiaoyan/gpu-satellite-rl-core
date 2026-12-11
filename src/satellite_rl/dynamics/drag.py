"""Drag relative to a rigidly corotating atmosphere."""

import jax.numpy as jnp

from satellite_rl.constants import OMEGA_EARTH


def relative_velocity(position_m, velocity_m_s):
    omega_cross_r = jnp.stack(
        (-OMEGA_EARTH * position_m[..., 1], OMEGA_EARTH * position_m[..., 0],
         jnp.zeros_like(position_m[..., 2])), axis=-1)
    return velocity_m_s - omega_cross_r


def drag_acceleration(position_m, velocity_m_s, mass_kg, rho_kg_m3, cd, area_m2):
    v_rel = relative_velocity(position_m, velocity_m_s)
    speed = jnp.linalg.norm(v_rel, axis=-1, keepdims=True)
    rho = jnp.asarray(rho_kg_m3)
    mass = jnp.asarray(mass_kg)
    return -0.5 * cd * area_m2 * rho[..., None] * speed * v_rel / mass[..., None]
