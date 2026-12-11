"""Train and evaluate PPO on the Isaac Lab satellite task with Torch FP64 RK4.

Run with the installed Isaac Lab Python after the NVIDIA GPU is available:
  PYTHONPATH=src /path/to/isaaclab/bin/python scripts/train_isaaclab_ppo.py --headless
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import yaml
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Isaac Lab satellite PPO training")
parser.add_argument("--config", type=Path, default=Path("configs/isaaclab_ppo_350km.yaml"))
parser.add_argument("--output", type=Path)
parser.add_argument("--num-envs", type=int)
parser.add_argument("--updates", type=int)
parser.add_argument("--eval-steps", type=int)
parser.add_argument("--altitude-km", type=float, choices=(350.0, 550.0))
parser.add_argument("--skip-eval", action="store_true")
parser.add_argument("--eval-checkpoint", type=Path,
                    help="Evaluate an existing checkpoint without training")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0")
args = parser.parse_args()
raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
if args.num_envs is not None:
    raw["num_envs"] = args.num_envs
if args.updates is not None:
    raw["training"]["updates"] = args.updates
if args.eval_steps is not None:
    raw["training"]["eval_steps"] = args.eval_steps
if args.altitude_km is not None:
    raw["orbit"]["nominal_altitude_m"] = args.altitude_km * 1000.0
physics = raw["physics"]
training = raw["training"]
num_envs = int(raw["num_envs"])
rollout_steps = int(training["rollout_steps"])
updates = int(training["updates"])
substeps = round(physics["control_dt_s"] / physics["integration_dt_s"])
if (num_envs < 1 or rollout_steps < 1 or updates < 1 or
        abs(substeps * physics["integration_dt_s"] - physics["control_dt_s"]) > 1e-9 or
        num_envs * rollout_steps % int(training["minibatch_size"])):
    parser.error("invalid environment count, updates, time-step ratio or PPO minibatch size")
if physics["atmosphere"]["model"] not in ("exponential", "nrlmsise00") or raw["reward"]["mode"] != "energy":
    parser.error("PPO experiment requires exponential or NRLMSISE-00 atmosphere and energy reward")
out = args.output or Path("runs") / f"isaaclab-ppo-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
if args.eval_checkpoint:
    if not out.is_dir():
        parser.error("--output must name an existing run directory in evaluation mode")
else:
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from satellite_rl.constants import MU_EARTH, OMEGA_EARTH, R_EARTH  # noqa: E402
from satellite_rl.isaaclab_env.orbit_env import SatelliteOrbitEnv, SatelliteOrbitEnvCfg  # noqa: E402
from satellite_rl.isaaclab_env.physics_torch import orbital_elements  # noqa: E402
from satellite_rl.rl.ppo_torch import ActorCritic, ppo_update  # noqa: E402


def configure_environment():
    cfg = SatelliteOrbitEnvCfg()
    cfg.seed = int(raw["seed"])
    cfg.sim.device = args.device
    cfg.scene.num_envs = num_envs
    cfg.physics_dt_s = float(physics["integration_dt_s"])
    cfg.control_dt_s = float(physics["control_dt_s"])
    cfg.decimation = substeps
    cfg.sim.dt = cfg.physics_dt_s / 1000.0
    cfg.sim.render_interval = substeps
    cfg.max_episode_steps = int(raw["env"]["max_episode_steps"])
    cfg.episode_length_s = cfg.max_episode_steps * cfg.control_dt_s / 1000.0
    cfg.propagation_backend = "torch_rk4"
    cfg.include_j2 = bool(physics["include_j2"])
    cfg.include_drag = bool(physics["include_drag"])
    cfg.atmosphere_model = str(physics["atmosphere"]["model"])
    atmosphere = physics["atmosphere"]
    cfg.rho_ref_kg_m3 = float(atmosphere["rho_ref_kg_m3"])
    cfg.h_ref_m = float(atmosphere["h_ref_m"])
    cfg.scale_height_m = float(atmosphere["scale_height_m"])
    cfg.atmosphere_min_valid_altitude_m = float(atmosphere.get("min_valid_altitude_m", 150000.0))
    cfg.atmosphere_max_valid_altitude_m = float(atmosphere.get("max_valid_altitude_m", 1000000.0))
    if cfg.atmosphere_model == "nrlmsise00":
        cfg.msis_epoch_utc = str(atmosphere["epoch_utc"])
        cfg.msis_f107 = float(atmosphere["f107"])
        cfg.msis_f107a = float(atmosphere["f107a"])
        cfg.msis_ap7 = tuple(float(x) for x in atmosphere["ap7"])
        cfg.msis_geomagnetic_activity = int(atmosphere.get("geomagnetic_activity", -1))
        cfg.msis_workers = int(atmosphere.get("workers", 0))
        cfg.msis_start_method = str(atmosphere.get("start_method", "forkserver"))
        cfg.msis_stage_samples = 4
    satellite = raw["satellite"]
    cfg.initial_mass_kg = float(satellite["initial_mass_kg"])
    cfg.dry_mass_kg = float(satellite["dry_mass_kg"])
    cfg.drag_area_m2 = float(satellite["drag_area_m2"])
    cfg.cd = float(satellite["cd"])
    cfg.max_thrust_n = float(satellite["max_thrust_N"])
    cfg.isp_s = float(satellite["isp_s"])
    cfg.satellite_cfg.spawn.mass_props.mass = cfg.initial_mass_kg
    orbit = raw["orbit"]
    cfg.nominal_altitude_m = float(orbit["nominal_altitude_m"])
    cfg.eccentricity = float(orbit["eccentricity"])
    cfg.inclination_deg = float(orbit["inclination_deg"])
    cfg.randomize_initial_conditions = bool(orbit["randomize_initial_conditions"])
    cfg.semimajor_axis_sigma_m = float(orbit["semimajor_axis_sigma_m"])
    cfg.eccentricity_sigma = float(orbit["eccentricity_sigma"])
    cfg.inclination_sigma_deg = float(orbit["inclination_sigma_deg"])
    cfg.min_altitude_m = float(raw["env"]["min_altitude_m"])
    reward = raw["reward"]
    cfg.reward_mode = "energy"
    for key in ("a_error_scale_m", "e_scale", "fuel_scale_kg", "w_a", "w_e", "w_fuel"):
        setattr(cfg, key, float(reward[key]))
    return cfg


def synchronize():
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)


def rule_actions(env):
    """Same energy feedback and drag feedforward used by JAX control reports."""
    x = env.physical_state()
    position, velocity, mass = x[:, :3], x[:, 3:6], x[:, 6]
    radius = torch.linalg.vector_norm(position, dim=-1)
    altitude = radius - R_EARTH
    rho = env.cfg.rho_ref_kg_m3 * torch.exp(
        (-(altitude - env.cfg.h_ref_m) / env.cfg.scale_height_m).clamp(-80.0, 80.0))
    corotation = torch.stack((-OMEGA_EARTH * position[:, 1],
                              OMEGA_EARTH * position[:, 0], torch.zeros_like(radius)), dim=-1)
    relative = velocity - corotation
    drag = (-0.5 * env.cfg.cd * env.cfg.drag_area_m2 * rho
            * torch.linalg.vector_norm(relative, dim=-1) / mass).unsqueeze(-1) * relative
    # Use full FP64 state, rather than the FP32 policy observation, for feedback.
    from satellite_rl.isaaclab_env.physics_torch import energy_semimajor_axis_si
    energy_a = energy_semimajor_axis_si(x, env.cfg.include_j2)
    power = (-MU_EARTH / (2.0 * energy_a.square())
             * (energy_a - env._target_energy_a_m) / 3600.0)
    if env.cfg.include_drag:
        power -= (drag * velocity).sum(dim=-1)
    thrust = mass * power / torch.linalg.vector_norm(velocity, dim=-1)
    return torch.stack((
        (thrust / env.cfg.max_thrust_n).clamp(-1.0, 1.0).float(),
        torch.ones_like(thrust, dtype=torch.float32)), dim=-1)


@torch.no_grad()
def evaluate(env, model, steps: int, seed: int, trajectory_output: Path):
    results = {}
    trajectory_rows = []
    energy_curve_rows = []
    target_a_m = R_EARTH + env.cfg.nominal_altitude_m
    for policy in training.get("eval_policies", ("ppo", "zero_thrust", "rule_based")):
        env._rng.manual_seed(seed)
        env._physics_step_count = 0  # matched UTC epoch for each evaluation policy
        observation, _ = env.reset()
        obs = observation["policy"]
        done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        position, velocity = env._local_state()
        a_history = [orbital_elements(position, velocity)[0].clone()]
        active_history = [~done]
        energy_error_history = []
        sums = {name: torch.zeros(env.num_envs, dtype=torch.float64, device=env.device)
                for name in ("reward", "abs_sma_error_m", "squared_sma_error_m2",
                             "squared_energy_error_m2",
                             "eccentricity", "fuel_kg", "steps")}
        for _ in range(steps):
            if policy == "ppo":
                mean, _, _ = model(obs)
                action = mean.tanh()
            elif policy == "zero_thrust":
                action = torch.zeros((env.num_envs, 2), device=env.device)
            else:
                action = rule_actions(env)
            action = torch.where(done[:, None], torch.zeros_like(action), action)
            next_observation, reward, terminated, truncated, info = env.step(action)
            active = ~done
            error = info["osculating_a_error_m"].double()
            a_history.append((target_a_m + error).clone())
            active_history.append(active.clone())
            sums["reward"] += torch.where(active, reward.double(), 0.0)
            sums["abs_sma_error_m"] += torch.where(active, error.abs(), 0.0)
            sums["squared_sma_error_m2"] += torch.where(active, error.square(), 0.0)
            energy_error = info["a_error_m"].double()
            energy_error_history.append(energy_error.clone())
            sums["squared_energy_error_m2"] += torch.where(active, energy_error.square(), 0.0)
            sums["eccentricity"] += torch.where(active, info["eccentricity"].double(), 0.0)
            sums["fuel_kg"] += torch.where(active, info["fuel_used_kg"], 0.0)
            sums["steps"] += active.double()
            done |= terminated | truncated
            obs = next_observation["policy"]
        count = sums["steps"].sum().clamp_min(1.0)
        results[policy] = {
            "mean_reward_per_transition": float(sums["reward"].sum() / count),
            "mean_abs_semimajor_axis_error_m": float(sums["abs_sma_error_m"].sum() / count),
            "semimajor_axis_error_rmse_m": float((sums["squared_sma_error_m2"].sum() / count).sqrt()),
            "energy_error_mse_m2": float(sums["squared_energy_error_m2"].sum() / count),
            "energy_error_rmse_m": float((sums["squared_energy_error_m2"].sum() / count).sqrt()),
            "mean_eccentricity": float(sums["eccentricity"].sum() / count),
            "mean_fuel_kg_per_episode": float(sums["fuel_kg"].mean()),
            "mean_completed_steps": float(sums["steps"].mean()),
            "done_fraction": float(done.float().mean()),
        }
        all_a = torch.stack(a_history).cpu().numpy()
        all_active = torch.stack(active_history).cpu().numpy().astype(bool)
        all_energy_error = torch.stack(energy_error_history).cpu().numpy()
        for index in range(steps):
            current_errors = all_energy_error[index][all_active[index]]
            if current_errors.size == 0:
                continue
            energy_curve_rows.append({
                "policy": policy,
                "time_s": (index + 1) * env.cfg.control_dt_s,
                "energy_error_rmse_m": float(np.sqrt(np.mean(current_errors**2))),
                "active_envs": int(current_errors.size),
            })
        for index in range(steps + 1):
            current = all_a[index][all_active[index]]
            if current.size == 0:
                continue
            trajectory_rows.append({
                "policy": policy,
                "time_s": index * env.cfg.control_dt_s,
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
    return results


def main():
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Isaac Lab PPO training requires an accessible CUDA GPU")
    torch.manual_seed(int(raw["seed"]))
    torch.cuda.manual_seed_all(int(raw["seed"]))
    cfg = configure_environment()
    env = SatelliteOrbitEnv(cfg=cfg)
    try:
        model = ActorCritic(hidden_size=int(training["hidden_size"])).to(env.device)
        if args.eval_checkpoint:
            checkpoint = torch.load(args.eval_checkpoint, map_location=env.device,
                                    weights_only=False)
            model.load_state_dict(checkpoint["model"])
            eval_steps = min(int(training["eval_steps"]), cfg.max_episode_steps)
            curve = out / "eval_energy_curve.csv"
            results = evaluate(env, model, eval_steps, cfg.seed + 1000, curve)
            evaluation = {"num_envs": num_envs, "steps": eval_steps,
                          "matched_reset_seed": cfg.seed + 1000,
                          "metric": "energy_equivalent_length_m",
                          "results": results}
            (out / "eval_energy_summary.json").write_text(
                json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(evaluation, indent=2), flush=True)
            return
        optimizer = torch.optim.Adam(model.parameters(), lr=float(training["learning_rate"]))
        observation, _ = env.reset()
        obs = observation["policy"]
        rows = []
        start_training = time.perf_counter()
        for update in range(updates):
            start = time.perf_counter()
            trajectory = {name: [] for name in (
                "obs", "raw", "logp", "values", "rewards", "terminated", "done", "next_values")}
            diagnostics = {name: [] for name in ("a_error_m", "eccentricity", "fuel_used_kg")}
            with torch.no_grad():
                for _ in range(rollout_steps):
                    action, raw_action, logp, value = model.act(obs)
                    next_observation, reward, terminated, truncated, info = env.step(action)
                    next_obs = next_observation["policy"]
                    _, _, next_value = model(next_obs)
                    if truncated.any():
                        _, _, terminal_value = model(info["terminal_observation"])
                        next_value = torch.where(truncated, terminal_value, next_value)
                    transition = (obs, raw_action, logp, value, reward.float(),
                                  terminated.clone(), (terminated | truncated).clone(), next_value)
                    for name, value_at_t in zip(trajectory, transition):
                        trajectory[name].append(value_at_t.clone())
                    for name in diagnostics:
                        diagnostics[name].append(info[name].clone())
                    obs = next_obs
            batch = {name: torch.stack(items) for name, items in trajectory.items()}
            losses = ppo_update(model, optimizer, batch,
                epochs=int(training["ppo_epochs"]), minibatch_size=int(training["minibatch_size"]),
                gamma=float(training["gamma"]), gae_lambda=float(training["gae_lambda"]),
                clip_epsilon=float(training["clip_epsilon"]),
                value_coefficient=float(training["value_coefficient"]),
                entropy_coefficient=float(training["entropy_coefficient"]))
            synchronize()
            row = {"update": update + 1, "elapsed_s": time.perf_counter() - start,
                   "mean_reward": float(batch["rewards"].mean()),
                   "mean_abs_a_error_m": float(torch.stack(diagnostics["a_error_m"]).abs().mean()),
                   "mean_eccentricity": float(torch.stack(diagnostics["eccentricity"]).mean()),
                   "mean_fuel_kg": float(torch.stack(diagnostics["fuel_used_kg"]).mean()),
                   "terminated_fraction": float(batch["terminated"].float().mean()),
                   "truncated_fraction": float((batch["done"] & ~batch["terminated"]).float().mean()),
                   **losses}
            if not all(math_isfinite(value) for value in row.values()):
                raise FloatingPointError(f"non-finite PPO metric at update {update + 1}: {row}")
            rows.append(row)
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps({"update": update + 1, "reward": row["mean_reward"],
                              "a_error_m": row["mean_abs_a_error_m"],
                              "elapsed_s": row["elapsed_s"]}), flush=True)
            if (update + 1) % 10 == 0 or update + 1 == updates:
                save_checkpoint(out, model, optimizer, update + 1)
        synchronize()
        summary = {
            "device": str(env.device), "gpu": torch.cuda.get_device_name(env.device),
            "python_version": platform.python_version(), "torch_version": torch.__version__,
            "propagation_backend": cfg.propagation_backend, "state_dtype": str(env.physical_state().dtype),
            "atmosphere_model": cfg.atmosphere_model,
            "msis_input": env._msis_density.input_metadata() if env._msis_density is not None else None,
            "msis_queries_total_after_training": env.msis_query_count,
            "policy_dtype": str(next(model.parameters()).dtype),
            "num_envs": num_envs, "rollout_steps": rollout_steps, "updates": updates,
            "transitions": num_envs * rollout_steps * updates,
            "physics_dt_s": cfg.physics_dt_s, "control_dt_s": cfg.control_dt_s,
            "training_wall_s": time.perf_counter() - start_training,
            "last_update": rows[-1],
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(env.device),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(env.device),
        }
        summary["training_transitions_per_s"] = summary["transitions"] / summary["training_wall_s"]
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if not args.skip_eval:
            eval_steps = min(int(training["eval_steps"]), cfg.max_episode_steps)
            curve = out / "eval_semimajor_axis_curve.csv"
            results = evaluate(env, model, eval_steps, cfg.seed + 1000, curve)
            evaluation = {"num_envs": num_envs, "steps": eval_steps,
                          "matched_reset_seed": cfg.seed + 1000,
                          "metric": "osculating_semimajor_axis_m",
                          "target_semimajor_axis_m": R_EARTH + cfg.nominal_altitude_m,
                          "trajectory_csv": curve.name,
                          "results": results}
            (out / "eval_summary.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(out), **summary}, indent=2), flush=True)
    finally:
        env.close()
        simulation_app.close()


def math_isfinite(value):
    import math
    return math.isfinite(value)


def save_checkpoint(out, model, optimizer, update):
    checkpoint_dir = out / "checkpoint"
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save({"update": update, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "seed": raw["seed"],
                "config": raw}, checkpoint_dir / "latest.pt")


if __name__ == "__main__":
    main()
