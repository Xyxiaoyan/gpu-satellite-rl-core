"""Train JAX PPO with the shared CPU NRLMSISE-00 density callback."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from satellite_rl.config import load_config
from satellite_rl.constants import R_EARTH
from satellite_rl.dynamics.msis_cpu import MsisCpuPool
from satellite_rl.envs.orbit_keeping import params_from_config, reset_batch, step_batch_with_density
from satellite_rl.orbital_elements import elements
from satellite_rl.rl.ppo import TrainState, init_network, make_train_iteration, network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo_msis_350km.yaml"))
    parser.add_argument("--altitude-km", type=float, choices=(350.0, 550.0))
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.altitude_km is not None:
        raw["orbit"]["nominal_altitude_m"] = args.altitude_km * 1000.0
    if args.num_envs is not None:
        raw["num_envs"] = args.num_envs
    if args.updates is not None:
        raw["training"]["updates"] = args.updates
    if args.eval_steps is not None:
        raw["training"]["eval_steps"] = args.eval_steps
    output = args.output or Path("runs") / f"jax-ppo-msis-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    config = load_config(output / "config.yaml")
    if config.atmosphere_model != "nrlmsise00" or config.msis is None:
        parser.error("config must select nrlmsise00")
    if not config.jax_enable_x64:
        parser.error("MSISE PPO comparison requires FP64 orbit states")
    train = raw["training"]
    n = int(raw["num_envs"])
    updates = int(train["updates"])
    rollout = int(train["rollout_steps"])
    if n < 1 or updates < 1 or rollout < 1 or n * rollout % int(train["minibatch_size"]):
        parser.error("invalid environment count, updates or PPO minibatch size")
    jax.config.update("jax_enable_x64", True)
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError(f"GPU training requested but JAX selected {device}")
    if not jax.devices("cpu"):
        raise RuntimeError("MSISE callback requires a JAX CPU device; set JAX_PLATFORMS=cuda,cpu")
    params = params_from_config(config)
    key = jax.random.PRNGKey(config.seed)
    key, reset_key, network_key = jax.random.split(key, 3)
    env_keys = jax.random.split(reset_key, n)
    states, obs = jax.jit(lambda keys: reset_batch(keys, params, jnp.float64))(env_keys)
    weights = init_network(network_key, int(train["hidden_size"]))
    eval_steps = min(int(train["eval_steps"]), config.max_episode_steps)

    with MsisCpuPool(config.msis) as pool:
        iteration, optimizer = make_train_iteration(
            config, params, num_envs=n, rollout_steps=rollout,
            ppo_epochs=int(train["ppo_epochs"]),
            minibatch_size=int(train["minibatch_size"]),
            gamma=float(train["gamma"]), gae_lambda=float(train["gae_lambda"]),
            clip_epsilon=float(train["clip_epsilon"]),
            value_coefficient=float(train["value_coefficient"]),
            entropy_coefficient=float(train["entropy_coefficient"]),
            learning_rate=float(train["learning_rate"]),
            density_fn=pool.jax_density)
        state = TrainState(weights, optimizer.init(weights), states, obs, env_keys, key)
        elapsed_s = jnp.asarray(0.0, dtype=jnp.float64)
        rows = []
        compile_s = None
        train_start = time.perf_counter()
        for index in range(updates):
            start = time.perf_counter()
            state, metrics, elapsed_s = iteration(state, elapsed_s)
            jax.block_until_ready((state, metrics, elapsed_s))
            wall_s = time.perf_counter() - start
            if index == 0:
                compile_s = wall_s
            values = jax.device_get(metrics)
            row = {"update": index + 1, "elapsed_s": wall_s,
                   **{name: float(value) for name, value in values.items()}}
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(f"nonfinite JAX MSISE PPO metrics at update {index + 1}: {row}")
            rows.append(row)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps({"update": index + 1, "reward": row["mean_reward"],
                              "a_error_m": row["mean_abs_a_error_m"], "elapsed_s": wall_s}), flush=True)
            if (index + 1) % 10 == 0 or index + 1 == updates:
                checkpoint = output / "checkpoint"
                checkpoint.mkdir(exist_ok=True)
                (checkpoint / "latest.pkl").write_bytes(pickle.dumps(jax.device_get(state)))
        train_wall_s = time.perf_counter() - train_start
        summary = {"backend": "JAX PPO + CPU NRLMSISE-00", "device": str(device),
                   "device_kind": device.device_kind, "python_version": platform.python_version(),
                   "jax_version": jax.__version__, "state_dtype": str(states.physical.dtype),
                   "network_dtype": str(weights["l1"]["w"].dtype),
                   "atmosphere_model": config.atmosphere_model,
                   "msis_input": pool.input_metadata(), "msis_workers": config.msis.workers,
                   "msis_queries_after_training": pool.query_count,
                   "num_envs": n, "rollout_steps": rollout, "updates": updates,
                   "transitions": n * rollout * updates,
                   "physics_dt_s": config.integration_dt_s, "control_dt_s": config.control_dt_s,
                   "first_update_including_compile_s": compile_s,
                   "training_wall_s": train_wall_s,
                   "training_transitions_per_s_including_compile": n * rollout * updates / train_wall_s,
                   "steady_transitions_per_s": (n * rollout * (updates - 1) /
                       sum(row["elapsed_s"] for row in rows[1:])) if updates > 1 else None,
                   "last_update": rows[-1]}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if not args.skip_eval:
            result = evaluate(config, params, state.params, n, eval_steps, pool,
                              output / "eval_semimajor_axis_curve.csv")
            (output / "eval_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(output), **summary}, indent=2), flush=True)


def evaluate(config, params, weights, n, steps, pool, trajectory_output: Path):
    """Evaluate osculating semi-major axis on matched JAX initial states."""
    keys = jax.random.split(jax.random.PRNGKey(config.seed + 1000), n)
    initial_states, initial_obs = reset_batch(keys, params, jnp.float64)
    target_a_m = R_EARTH + config.nominal_altitude_m
    initial_a_m = np.asarray(elements(initial_states.physical)["semimajor_axis_m"])

    def run(policy: str):
        def body(carry, _):
            states, obs, elapsed_s, already_done = carry
            if policy == "ppo":
                mean, _, _ = network(weights, obs)
                actions = jnp.tanh(mean)
            else:
                actions = jnp.zeros((n, 2), dtype=jnp.float32)
            next_states, next_obs, reward, terminated, truncated, info = step_batch_with_density(
                keys, states, actions, params,
                integration_dt_s=config.integration_dt_s,
                control_dt_s=config.control_dt_s,
                epoch_elapsed_s=elapsed_s, density_fn=pool.jax_density)
            active = ~already_done
            done = already_done | terminated | truncated
            error = info["osculating_a_error_m"]
            a_m = target_a_m + error
            energy_error = info["energy_a_error_m"]
            sample = (jnp.where(active, reward, 0.0),
                      jnp.where(active, jnp.abs(error), 0.0),
                      jnp.where(active, error**2, 0.0),
                      jnp.where(active, energy_error**2, 0.0),
                      jnp.where(active, info["eccentricity"], 0.0),
                      jnp.where(active, info["fuel_used_kg"], 0.0),
                      active.astype(jnp.float64), a_m, energy_error)
            return (next_states, next_obs, elapsed_s + config.control_dt_s, done), sample

        (_, _, _, done), traj = jax.lax.scan(
            body, (initial_states, initial_obs, jnp.asarray(0.0, jnp.float64),
                   jnp.zeros(n, dtype=jnp.bool_)), None, length=steps)
        reward, abs_error, sq_error, energy_sq_error, eccentricity, fuel, active, a_m, energy_error = traj
        count = jnp.maximum(active.sum(), 1.0)
        metrics = {"mean_reward_per_transition": reward.sum() / count,
                "mean_abs_semimajor_axis_error_m": abs_error.sum() / count,
                "semimajor_axis_error_rmse_m": jnp.sqrt(sq_error.sum() / count),
                "energy_error_mse_m2": energy_sq_error.sum() / count,
                "energy_error_rmse_m": jnp.sqrt(energy_sq_error.sum() / count),
                "mean_eccentricity": eccentricity.sum() / count,
                "mean_fuel_kg_per_episode": fuel.sum() / n,
                "mean_completed_steps": active.sum() / n,
                "done_fraction": done.astype(jnp.float32).mean()}
        return metrics, a_m, active, energy_error

    results = {}
    trajectory_rows = []
    energy_curve_rows = []
    for policy in ("ppo", "zero_thrust"):
        metrics, a_m, active, energy_error = jax.jit(lambda: run(policy))()
        jax.block_until_ready((metrics, a_m, active, energy_error))
        results[policy] = {name: float(value) for name, value in jax.device_get(metrics).items()}
        values = np.asarray(a_m)
        masks = np.asarray(active, dtype=bool)
        energy_values = np.asarray(energy_error)
        for index in range(steps):
            current_errors = energy_values[index][masks[index]]
            if current_errors.size == 0:
                continue
            energy_curve_rows.append({
                "policy": policy,
                "time_s": (index + 1) * config.control_dt_s,
                "energy_error_rmse_m": float(np.sqrt(np.mean(current_errors**2))),
                "active_envs": int(current_errors.size),
            })
        for index in range(steps + 1):
            current = initial_a_m if index == 0 else values[index - 1][masks[index - 1]]
            if current.size == 0:
                continue
            trajectory_rows.append({
                "policy": policy,
                "time_s": index * config.control_dt_s,
                "mean_semimajor_axis_m": float(np.mean(current)),
                "p05_semimajor_axis_m": float(np.percentile(current, 5)),
                "p95_semimajor_axis_m": float(np.percentile(current, 95)),
                "target_semimajor_axis_m": target_a_m,
                "active_envs": int(current.size),
            })
    with trajectory_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trajectory_rows[0]))
        writer.writeheader()
        writer.writerows(trajectory_rows)
    energy_curve_output = trajectory_output.parent / "eval_energy_rmse_curve.csv"
    with energy_curve_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(energy_curve_rows[0]))
        writer.writeheader()
        writer.writerows(energy_curve_rows)
    return {"num_envs": n, "steps": steps, "matched_reset_seed": config.seed + 1000,
            "metric": "osculating_semimajor_axis_m",
            "target_semimajor_axis_m": target_a_m,
            "trajectory_csv": trajectory_output.name,
            "energy_rmse_curve_csv": energy_curve_output.name,
            "msis_input": pool.input_metadata(), "results": results}


if __name__ == "__main__":
    main()
