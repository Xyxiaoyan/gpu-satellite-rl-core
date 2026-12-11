"""Two-body and J2 acceleration in ECI, SI units."""

import jax.numpy as jnp

from satellite_rl.constants import J2, MU_EARTH, R_EARTH


def two_body_acceleration(position_m):
    r2 = jnp.sum(position_m * position_m, axis=-1, keepdims=True)
    return -MU_EARTH * position_m / (r2 * jnp.sqrt(r2))


def j2_acceleration(position_m):
    x, y, z = jnp.moveaxis(position_m, -1, 0)
    r2 = jnp.sum(position_m * position_m, axis=-1)
    q = 5.0 * z * z / r2
    factor = 1.5 * J2 * MU_EARTH * R_EARTH**2 / (r2**2 * jnp.sqrt(r2))
    return factor[..., None] * jnp.stack((x * (q - 1), y * (q - 1), z * (q - 3)), axis=-1)
