"""Small pure-JAX PPO for throughput and functional smoke tests."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from satellite_rl.envs.orbit_keeping import reset_done, step_batch, step_batch_with_density
from satellite_rl.envs.observation_spec import OBSERVATION_DIM


class TrainState(NamedTuple):
    params: dict
    optimizer_state: object
    env_states: object
    observations: jax.Array
    env_keys: jax.Array
    key: jax.Array


def init_network(key, hidden_size=64):
    keys = jax.random.split(key, 4)

    def layer(k, inputs, outputs, scale=1.0):
        return {"w": jax.random.normal(k, (inputs, outputs), dtype=jnp.float32)
                * (scale*jnp.sqrt(2.0/inputs)),
                "b": jnp.zeros((outputs,), dtype=jnp.float32)}

    return {"l1": layer(keys[0], OBSERVATION_DIM, hidden_size),
            "l2": layer(keys[1], hidden_size, hidden_size),
            "policy": layer(keys[2], hidden_size, 2, scale=0.01),
            "value": layer(keys[3], hidden_size, 1, scale=1.0),
            "log_std": jnp.full((2,), -0.5, dtype=jnp.float32)}


def network(params, observations):
    obs = jnp.asarray(observations, dtype=jnp.float32)
    h = jnp.tanh(obs @ params["l1"]["w"] + params["l1"]["b"])
    h = jnp.tanh(h @ params["l2"]["w"] + params["l2"]["b"])
    mean = h @ params["policy"]["w"] + params["policy"]["b"]
    value = jnp.squeeze(h @ params["value"]["w"] + params["value"]["b"], axis=-1)
    return mean, jnp.clip(params["log_std"], -5.0, 2.0), value


def gaussian_log_prob(raw_action, mean, log_std):
    z = (raw_action-mean)/jnp.exp(log_std)
    return jnp.sum(-0.5*z*z-log_std-0.5*jnp.log(2*jnp.pi), axis=-1)


def sample_action(params, observations, key):
    mean, log_std, value = network(params, observations)
    raw = mean+jnp.exp(log_std)*jax.random.normal(key, mean.shape, dtype=mean.dtype)
    return raw, jnp.tanh(raw), gaussian_log_prob(raw, mean, log_std), value


def ppo_loss(params, minibatch, clip_epsilon, value_coefficient, entropy_coefficient):
    obs, raw_actions, old_logp, advantages, returns = minibatch
    mean, log_std, value = network(params, obs)
    logp = gaussian_log_prob(raw_actions, mean, log_std)
    ratio = jnp.exp(logp-old_logp)
    clipped = jnp.clip(ratio, 1.0-clip_epsilon, 1.0+clip_epsilon)
    actor_loss = -jnp.mean(jnp.minimum(ratio*advantages, clipped*advantages))
    critic_loss = 0.5*jnp.mean((value-returns)**2)
    entropy = jnp.sum(log_std+0.5*jnp.log(2*jnp.pi*jnp.e))
    loss = actor_loss+value_coefficient*critic_loss-entropy_coefficient*entropy
    return loss, (actor_loss, critic_loss, entropy)


def compute_gae(rewards, terminated, done, values, next_values, gamma, gae_lambda):
    """Bootstrap through time truncation, but stop recursion at any reset boundary."""
    num_envs = rewards.shape[1]

    def gae_step(next_advantage, values_at_t):
        reward, term, episode_end, value, next_value = values_at_t
        delta = reward+gamma*next_value*(1.0-term)-value
        advantage = delta+gamma*gae_lambda*(1.0-episode_end)*next_advantage
        return advantage, advantage

    _, reversed_advantages = jax.lax.scan(
        gae_step, jnp.zeros((num_envs,), rewards.dtype),
        (rewards[::-1], terminated[::-1], done[::-1], values[::-1],
         next_values[::-1]))
    advantages = reversed_advantages[::-1]
    return advantages, advantages+values


def make_train_iteration(config, env_params, *, num_envs, rollout_steps,
                         ppo_epochs, minibatch_size, gamma, gae_lambda,
                         clip_epsilon, value_coefficient, entropy_coefficient,
                         learning_rate, density_fn=None):
    """Build a JIT-able iteration that collects on GPU and updates PPO on GPU."""
    total = num_envs*rollout_steps
    if total % minibatch_size:
        raise ValueError("num_envs * rollout_steps must divide minibatch_size")
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate))
    minibatches = total//minibatch_size
    dtype = jnp.float64 if config.jax_enable_x64 else jnp.float32

    def iteration(train_state, epoch_elapsed_s=0.0):
        params = train_state.params

        def collect(carry, _):
            states, obs, env_keys, key, elapsed_s = carry
            key, action_key = jax.random.split(key)
            raw, actions, old_logp, values = sample_action(params, obs, action_key)
            split_keys = jax.vmap(jax.random.split)(env_keys)
            next_keys, step_keys = split_keys[:, 0], split_keys[:, 1]
            if density_fn is None:
                next_states, next_obs, rewards, terminated, truncated, info = step_batch(
                    step_keys, states, actions, env_params,
                    integration_dt_s=config.integration_dt_s,
                    control_dt_s=config.control_dt_s)
            else:
                next_states, next_obs, rewards, terminated, truncated, info = step_batch_with_density(
                    step_keys, states, actions, env_params,
                    integration_dt_s=config.integration_dt_s,
                    control_dt_s=config.control_dt_s,
                    epoch_elapsed_s=elapsed_s, density_fn=density_fn)
            done = terminated | truncated
            _, _, next_value = network(params, next_obs)
            carry_states, carry_obs = reset_done(next_keys, next_states, next_obs,
                                                 done, env_params, dtype)
            transition = (jnp.asarray(obs, jnp.float32), raw, old_logp, values,
                          jnp.asarray(rewards, jnp.float32), terminated, done,
                          next_value, info["fuel_used_kg"], info["a_error_m"],
                          info["eccentricity"])
            return (carry_states, carry_obs, next_keys, key,
                    elapsed_s + config.control_dt_s), transition

        (env_states, observations, env_keys, key, final_elapsed_s), traj = jax.lax.scan(
            collect, (train_state.env_states, train_state.observations,
                      train_state.env_keys, train_state.key, epoch_elapsed_s), None,
            length=rollout_steps)
        obs, raw, old_logp, values, rewards, terminated, done, next_values, fuel, a_error, eccentricity = traj

        advantages, returns = compute_gae(
            rewards, terminated, done, values, next_values, gamma, gae_lambda)
        advantages = (advantages-jnp.mean(advantages))/(jnp.std(advantages)+1e-8)
        data = (obs.reshape(total, OBSERVATION_DIM), raw.reshape(total, 2), old_logp.reshape(total),
                advantages.reshape(total), returns.reshape(total))

        def one_epoch(carry, _):
            network_params, optimizer_state, rng = carry
            rng, perm_key = jax.random.split(rng)
            indices = jax.random.permutation(perm_key, total).reshape(minibatches, minibatch_size)

            def one_minibatch(inner_carry, ids):
                network_params, optimizer_state = inner_carry
                mini = tuple(array[ids] for array in data)
                (loss, aux), grads = jax.value_and_grad(ppo_loss, has_aux=True)(
                    network_params, mini, clip_epsilon, value_coefficient,
                    entropy_coefficient)
                updates, optimizer_state = optimizer.update(grads, optimizer_state, network_params)
                network_params = optax.apply_updates(network_params, updates)
                return (network_params, optimizer_state), (loss, *aux)

            (network_params, optimizer_state), losses = jax.lax.scan(
                one_minibatch, (network_params, optimizer_state), indices)
            return (network_params, optimizer_state, rng), jnp.stack(
                [jnp.mean(component) for component in losses])

        (params, optimizer_state, key), epoch_losses = jax.lax.scan(
            one_epoch, (params, train_state.optimizer_state, key), None,
            length=ppo_epochs)
        new_state = TrainState(params, optimizer_state, env_states, observations,
                               env_keys, key)
        losses = jnp.mean(epoch_losses, axis=0)
        metrics = {"loss": losses[0], "actor_loss": losses[1],
                   "critic_loss": losses[2], "entropy": losses[3],
                   "mean_reward": jnp.mean(rewards),
                   "mean_abs_a_error_m": jnp.mean(jnp.abs(a_error)),
                   "mean_eccentricity": jnp.mean(eccentricity),
                   "mean_fuel_kg": jnp.mean(fuel),
                   "terminated_fraction": jnp.mean(terminated),
                   "truncated_fraction": jnp.mean(done & ~terminated)}
        if density_fn is not None:
            return new_state, metrics, final_elapsed_s
        return new_state, metrics

    return jax.jit(iteration), optimizer
