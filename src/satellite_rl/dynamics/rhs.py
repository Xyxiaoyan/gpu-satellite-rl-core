"""Seven-component Cartesian state derivative."""

import jax
import jax.numpy as jnp

from satellite_rl.constants import R_EARTH
from satellite_rl.dynamics.atmosphere import density
from satellite_rl.dynamics.drag import drag_acceleration
from satellite_rl.dynamics.gravity import j2_acceleration, two_body_acceleration
from satellite_rl.dynamics.thrust import mass_flow_kg_s, thrust_acceleration


def state_derivative(state, time_s, signed_thrust_n, params, *, density_fn=density):
    position, velocity, mass = state[..., :3], state[..., 3:6], state[..., 6]
    acc = two_body_acceleration(position)
    acc = acc + jax.lax.cond(params.include_j2, lambda _: j2_acceleration(position),
                             lambda _: jnp.zeros_like(position), operand=None)

    def drag_term(_):
        altitude = jnp.linalg.norm(position, axis=-1) - R_EARTH
        rho = density_fn(altitude, time_s, position, params.atmosphere)
        return drag_acceleration(position, velocity, mass, rho, params.cd, params.drag_area_m2)

    acc = acc + jax.lax.cond(params.include_drag, drag_term,
                             lambda _: jnp.zeros_like(position), operand=None)
    acc = acc + thrust_acceleration(velocity, mass, signed_thrust_n)
    mdot = jnp.broadcast_to(mass_flow_kg_s(signed_thrust_n, params.isp_s), mass.shape)
    return jnp.concatenate((velocity, acc, mdot[..., None]), axis=-1)
