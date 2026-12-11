"""RK4 with exact substep splits at thrust and propellant boundaries."""

import math

import jax
import jax.numpy as jnp

from satellite_rl.dynamics.rhs import state_derivative
from satellite_rl.dynamics.atmosphere import density
from satellite_rl.dynamics.thrust import available_burn_time_s


def rk4_step(state, time_s, h_s, signed_thrust_n, params, *, density_fn=density):
    h = jnp.asarray(h_s)[..., None]
    k1 = state_derivative(state, time_s, signed_thrust_n, params, density_fn=density_fn)
    k2 = state_derivative(state + 0.5 * h * k1, time_s + 0.5 * h_s,
                          signed_thrust_n, params, density_fn=density_fn)
    k3 = state_derivative(state + 0.5 * h * k2, time_s + 0.5 * h_s,
                          signed_thrust_n, params, density_fn=density_fn)
    k4 = state_derivative(state + h * k3, time_s + h_s, signed_thrust_n,
                          params, density_fn=density_fn)
    return state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def propagate_interval(state, signed_thrust_n, burn_duration_s, params, *,
                       integration_dt_s: float, control_dt_s: float,
                       density_fn=density, epoch_elapsed_s=0.0,
                       skip_zero_burn: bool = False):
    """Propagate one control interval. Static time arguments allow JIT/vmap reuse.

    A fixed RK4 grid is split at both burn end and fuel exhaustion. Each RK4
    stage recomputes the forces at its own state and mass.
    """
    steps = math.ceil(control_dt_s / integration_dt_s)
    burn_end = jnp.clip(burn_duration_s, 0.0, control_dt_s)

    def advance(carry, index):
        current, time_s = carry
        h = jnp.minimum(integration_dt_s, control_dt_s - time_s)
        del index
        fuel_time = available_burn_time_s(current[..., 6], params.dry_mass_kg,
                                          signed_thrust_n, params.isp_s)
        h_on = jnp.minimum(jnp.clip(burn_end - time_s, 0.0, h), fuel_time)
        effective_thrust = jnp.where(h_on > 0, signed_thrust_n, 0.0)
        if skip_zero_burn:
            after_on = jax.lax.cond(
                jnp.any(h_on > 0),
                lambda _: rk4_step(current, epoch_elapsed_s + time_s, h_on,
                                   effective_thrust, params, density_fn=density_fn),
                lambda _: current,
                operand=None,
            )
        else:
            after_on = rk4_step(current, epoch_elapsed_s + time_s, h_on,
                                effective_thrust, params, density_fn=density_fn)
        after_on = after_on.at[..., 6].set(jnp.maximum(after_on[..., 6], params.dry_mass_kg))
        after_off = rk4_step(after_on, epoch_elapsed_s + time_s + h_on,
                             h - h_on, 0.0, params, density_fn=density_fn)
        return (after_off, time_s + h), None

    (result, _), _ = jax.lax.scan(advance, (state, jnp.asarray(0.0, dtype=state.dtype)),
                                  jnp.arange(steps))
    return result
