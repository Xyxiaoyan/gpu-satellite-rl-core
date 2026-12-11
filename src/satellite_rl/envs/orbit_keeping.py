"""Single-satellite reset/step with five observations and separated done flags."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from satellite_rl.config import DynamicsParams, RunConfig
from satellite_rl.constants import R_EARTH
from satellite_rl.dynamics.rk4 import propagate_interval
from satellite_rl.envs.observation_spec import OBSERVATION_DIM
from satellite_rl.orbital_elements import elements, energy_semimajor_axis, initial_state


class EnvState(NamedTuple):
    physical: jax.Array  # [r(3), v(3), m], SI
    steps: jax.Array
    target_energy_a_m: jax.Array = 0.0


class EnvParams(NamedTuple):
    dynamics: DynamicsParams
    initial_mass_kg: float
    max_thrust_n: float
    nominal_altitude_m: float
    eccentricity: float
    inclination_deg: float
    randomize_initial_conditions: bool
    semimajor_axis_sigma_m: float
    eccentricity_sigma: float
    inclination_sigma_deg: float
    max_episode_steps: int
    min_altitude_m: float
    a_error_scale_m: float
    e_scale: float
    fuel_scale_kg: float
    w_a: float
    w_e: float
    w_fuel: float
    use_energy_reward: bool = False


def params_from_config(config: RunConfig) -> EnvParams:
    return EnvParams(
        config.dynamics, config.initial_mass_kg, config.max_thrust_N,
        config.nominal_altitude_m, config.eccentricity, config.inclination_deg,
        config.randomize_initial_conditions, config.semimajor_axis_sigma_m,
        config.eccentricity_sigma, config.inclination_sigma_deg,
        config.max_episode_steps, config.min_altitude_m, config.a_error_scale_m,
        config.e_scale, config.fuel_scale_kg, config.w_a, config.w_e, config.w_fuel,
        config.reward_mode == "energy")


def observation(state: EnvState, params: EnvParams):
    physical = state.physical
    orbital = elements(physical)
    a = jnp.where(params.use_energy_reward,
                  energy_semimajor_axis(physical, params.dynamics.include_j2),
                  orbital["semimajor_axis_m"])
    a_target = jnp.where(params.use_energy_reward, state.target_energy_a_m,
                         R_EARTH+params.nominal_altitude_m)
    e = orbital["eccentricity"]
    return jnp.stack((
        a/(R_EARTH+params.nominal_altitude_m),
        e/params.e_scale,
        (a-a_target)/params.a_error_scale_m,
        (e-params.eccentricity)/params.e_scale,
        physical[..., 6]/params.initial_mass_kg,
    ), axis=-1)


def reset_one(key, params: EnvParams, dtype=jnp.float64):
    keys = jax.random.split(key, 4)

    def randomized(_):
        altitude = params.nominal_altitude_m + params.semimajor_axis_sigma_m * jax.random.normal(keys[0], dtype=dtype)
        eccentricity = jnp.clip(params.eccentricity + params.eccentricity_sigma * jax.random.normal(keys[1], dtype=dtype), 0.0, 0.01)
        inclination = params.inclination_deg + params.inclination_sigma_deg * jax.random.normal(keys[2], dtype=dtype)
        phase = 2*jnp.pi*jax.random.uniform(keys[3], dtype=dtype)
        return altitude, eccentricity, inclination, phase

    def nominal(_):
        return (jnp.asarray(params.nominal_altitude_m, dtype),
                jnp.asarray(params.eccentricity, dtype),
                jnp.asarray(params.inclination_deg, dtype),
                jnp.asarray(0.0, dtype))

    altitude, eccentricity, inclination, phase = jax.lax.cond(
        params.randomize_initial_conditions, randomized, nominal, operand=None)
    physical = initial_state(altitude, eccentricity, inclination,
                             params.initial_mass_kg, phase, dtype=dtype)
    reference = initial_state(params.nominal_altitude_m, eccentricity, inclination,
                              params.initial_mass_kg, phase, dtype=dtype)
    target = energy_semimajor_axis(reference, params.dynamics.include_j2)
    state = EnvState(physical, jnp.asarray(0, dtype=jnp.int32), target)
    return state, observation(state, params)


def step_one(key, state: EnvState, action, params: EnvParams, *,
             integration_dt_s: float, control_dt_s: float):
    """Return next state, observation, reward, terminated, truncated, info."""
    del key  # dynamics are deterministic; caller keeps keys for independent resets
    action = jnp.clip(action, -1.0, 1.0)
    thrust = action[0] * params.max_thrust_n
    burn_s = (action[1]+1.0)*0.5*control_dt_s
    physical = propagate_interval(state.physical, thrust, burn_s, params.dynamics,
                                  integration_dt_s=integration_dt_s,
                                  control_dt_s=control_dt_s)
    return _finish_step(state, physical, params)


def _finish_step(state: EnvState, physical, params: EnvParams):
    """Shared single/batch reward and termination logic after propagation."""
    steps = state.steps + 1
    finite = jnp.all(jnp.isfinite(physical), axis=-1)
    safe_physical = jnp.where(finite[..., None], physical, state.physical)
    next_state = EnvState(safe_physical, steps, state.target_energy_a_m)
    orbital = elements(safe_physical)
    altitude = orbital["altitude_m"]
    mass_ok = safe_physical[..., 6] >= params.dynamics.dry_mass_kg-1e-8
    terminated = (~finite) | (~mass_ok) | (altitude < params.min_altitude_m) | (
        altitude > params.dynamics.atmosphere.max_valid_altitude_m)
    truncated = (steps >= params.max_episode_steps) & (~terminated)
    fuel = jnp.maximum(state.physical[..., 6]-safe_physical[..., 6], 0.0)
    osculating_error = orbital["semimajor_axis_m"]-(R_EARTH+params.nominal_altitude_m)
    energy_error = energy_semimajor_axis(safe_physical, params.dynamics.include_j2)-state.target_energy_a_m
    a_error = jnp.where(params.use_energy_reward, energy_error, osculating_error)
    reward_a = -params.w_a*(a_error/params.a_error_scale_m)**2
    reward_e = -params.w_e*(orbital["eccentricity"]/params.e_scale)**2
    reward_fuel = -params.w_fuel*fuel/params.fuel_scale_kg
    reward = jnp.where(finite, reward_a+reward_e+reward_fuel, -100.0)
    obs = jnp.where(finite[..., None], observation(next_state, params),
                    jnp.zeros_like(physical[..., :OBSERVATION_DIM]))
    info = {"reward_a": reward_a, "reward_e": reward_e,
            "reward_fuel": reward_fuel, "fuel_used_kg": fuel,
            "a_error_m": a_error, "energy_a_error_m": energy_error,
            "osculating_a_error_m": osculating_error, "eccentricity": orbital["eccentricity"],
            "altitude_m": altitude}
    return next_state, obs, reward, terminated, truncated, info


def reset_batch(keys, params: EnvParams, dtype=jnp.float64):
    return jax.vmap(reset_one, in_axes=(0, None, None))(keys, params, dtype)


def step_batch(keys, states, actions, params: EnvParams, *,
               integration_dt_s: float, control_dt_s: float):
    return jax.vmap(lambda k, s, a: step_one(
        k, s, a, params, integration_dt_s=integration_dt_s,
        control_dt_s=control_dt_s))(keys, states, actions)


def step_batch_with_density(keys, states, actions, params: EnvParams, *,
                            integration_dt_s: float, control_dt_s: float,
                            epoch_elapsed_s, density_fn):
    """Batch-first JAX step: one density callback per RK4 stage, not per satellite.

    ``epoch_elapsed_s`` is the global physical time since the configured MSIS
    epoch; it does not reset when an individual RL episode resets.
    """
    del keys  # deterministic dynamics; reset keys remain independent
    actions = jnp.clip(actions, -1.0, 1.0)
    thrust = actions[:, 0] * params.max_thrust_n
    burn_s = jnp.where(thrust != 0.0, (actions[:, 1] + 1.0) * 0.5 * control_dt_s, 0.0)
    physical = propagate_interval(
        states.physical, thrust, burn_s, params.dynamics,
        integration_dt_s=integration_dt_s, control_dt_s=control_dt_s,
        density_fn=density_fn, epoch_elapsed_s=epoch_elapsed_s, skip_zero_burn=True,
    )
    return _finish_step(states, physical, params)


def reset_done(keys, states, observations, done, params: EnvParams, dtype=jnp.float64):
    """Reset masked environments only, keeping active trajectories untouched."""
    fresh_states, fresh_obs = reset_batch(keys, params, dtype)
    physical = jnp.where(done[:, None], fresh_states.physical, states.physical)
    steps = jnp.where(done, fresh_states.steps, states.steps)
    obs = jnp.where(done[:, None], fresh_obs, observations)
    target = jnp.where(done, fresh_states.target_energy_a_m, states.target_energy_a_m)
    return EnvState(physical, steps, target), obs
