"""DirectRLEnv with PhysX or Torch RK4 as the satellite orbit propagator.

Import this module only after AppLauncher has started Isaac Sim.
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from satellite_rl.config import MsisSettings
from satellite_rl.dynamics.msis_cpu import MsisCpuPool
from satellite_rl.isaaclab_env.rk4_torch import propagate_physics_step
from satellite_rl.isaaclab_env.physics_torch import (
    LENGTH_SCALE_M,
    R_EARTH_SIM,
    TIME_SCALE_S,
    burn_time_and_fuel,
    initial_orbit,
    orbital_acceleration,
    orbital_elements,
    energy_semimajor_axis_si,
    rk4_stage_mean_drag_and_density,
)


@configclass
class SatelliteOrbitEnvCfg(DirectRLEnvCfg):
    """Default 350 km test task; scene units are scaled, not SI units."""

    seed = 42
    physics_dt_s = 10.0
    control_dt_s = 600.0
    max_episode_steps = 800
    decimation = 60
    episode_length_s = max_episode_steps * control_dt_s / TIME_SCALE_S
    action_space = 2
    observation_space = 5
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=physics_dt_s / TIME_SCALE_S, render_interval=decimation, gravity=(0.0, 0.0, 0.0))
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1, env_spacing=0.1, replicate_physics=True, clone_in_fabric=False
    )
    satellite_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Satellite",
        spawn=sim_utils.SphereCfg(
            radius=0.01,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                linear_damping=0.0,
                angular_damping=0.0,
                sleep_threshold=0.0,
                stabilization_threshold=0.0,
                max_linear_velocity=100.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(),
    )

    nominal_altitude_m = 350_000.0
    eccentricity = 0.0001
    inclination_deg = 51.6
    randomize_phase = False
    randomize_initial_conditions = False
    semimajor_axis_sigma_m = 100.0
    eccentricity_sigma = 2.0e-5
    inclination_sigma_deg = 0.01
    include_j2 = True
    include_drag = True
    initial_mass_kg = 10.0
    dry_mass_kg = 9.0
    drag_area_m2 = 0.05
    cd = 2.2
    max_thrust_n = 0.001
    isp_s = 1500.0
    rho_ref_kg_m3 = 3.725e-12
    h_ref_m = 400_000.0
    scale_height_m = 58_515.0
    atmosphere_min_valid_altitude_m = 150_000.0
    atmosphere_max_valid_altitude_m = 1_000_000.0
    atmosphere_model = "exponential"  # or "nrlmsise00"; requires pymsis
    msis_epoch_utc = "2024-01-01T12:00:00"
    msis_f107 = 150.0
    msis_f107a = 145.0
    msis_ap7 = (8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0)
    msis_geomagnetic_activity = -1
    msis_workers = 0
    msis_start_method = "forkserver"
    msis_collect_worker_metrics = False
    msis_stage_samples = 4  # 4=RK4-stage density queries; 1=legacy mode
    propagation_backend = "physx"  # or "torch_rk4": Torch owns the ECI orbit
    min_altitude_m = 200_000.0
    max_altitude_m = 1_000_000.0
    a_error_scale_m = 100.0
    e_scale = 0.001
    fuel_scale_kg = 0.00001
    w_a = 1.0
    w_e = 0.1
    w_fuel = 0.01
    reward_mode = "osculating"  # or "energy", matching the JAX report task


class SatelliteOrbitEnv(DirectRLEnv):
    cfg: SatelliteOrbitEnvCfg

    def __init__(self, cfg: SatelliteOrbitEnvCfg, render_mode: str | None = None, **kwargs):
        if cfg.atmosphere_model not in ("exponential", "nrlmsise00"):
            raise ValueError("atmosphere_model must be 'exponential' or 'nrlmsise00'")
        if cfg.msis_stage_samples not in (1, 4):
            raise ValueError("msis_stage_samples must be 1 or 4")
        if cfg.propagation_backend not in ("physx", "torch_rk4"):
            raise ValueError("propagation_backend must be 'physx' or 'torch_rk4'")
        if cfg.reward_mode not in ("osculating", "energy"):
            raise ValueError("reward_mode must be 'osculating' or 'energy'")
        if cfg.reward_mode == "energy" and cfg.propagation_backend != "torch_rk4":
            raise ValueError("energy reward requires the FP64 torch_rk4 backend")
        if (cfg.propagation_backend == "torch_rk4" and cfg.atmosphere_model == "nrlmsise00"
                and cfg.msis_stage_samples != 4):
            raise ValueError("torch_rk4 with MSIS requires four density stages")
        super().__init__(cfg, render_mode, **kwargs)
        self._engine_mass_kg = cfg.initial_mass_kg
        # Propellant changes can be below one FP32 ULP at a 10 kg starting mass.
        self._mass_kg = torch.full((self.num_envs,), cfg.initial_mass_kg, device=self.device, dtype=torch.float64)
        self._fuel_step_kg = torch.zeros_like(self._mass_kg)
        self._target_energy_a_m = torch.zeros_like(self._mass_kg)
        self._signed_thrust_n = torch.zeros_like(self._mass_kg)
        self._burn_duration_s = torch.zeros_like(self._mass_kg)
        self._substep_index = 0
        self._physics_step_count = 0
        self._msis_query_count = 0
        self._torch_state_eci = (
            torch.zeros((self.num_envs, 7), device=self.device, dtype=torch.float64)
            if cfg.propagation_backend == "torch_rk4" else None
        )
        self._last_density_kg_m3: torch.Tensor | None = None
        if cfg.atmosphere_model == "nrlmsise00":
            self._msis_density = MsisCpuPool(MsisSettings(
                cfg.msis_epoch_utc, cfg.msis_f107, cfg.msis_f107a, cfg.msis_ap7,
                cfg.msis_geomagnetic_activity, cfg.msis_workers, cfg.msis_start_method,
            ), collect_worker_metrics=cfg.msis_collect_worker_metrics)
        else:
            self._msis_density = None
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(cfg.seed)

    def close(self) -> None:
        model = getattr(self, "_msis_density", None)
        if model is not None:
            model.close()
        super().close()

    def _setup_scene(self):
        self._satellite = RigidObject(self.cfg.satellite_cfg)
        self.scene.rigid_objects["satellite"] = self._satellite
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

    def _local_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(self, "_torch_state_eci", None) is not None:
            return (self._torch_state_eci[:, :3] / LENGTH_SCALE_M,
                    self._torch_state_eci[:, 3:6] * TIME_SCALE_S / LENGTH_SCALE_M)
        return (
            self._satellite.data.root_link_pos_w - self.scene.env_origins,
            self._satellite.data.root_com_lin_vel_w,
        )

    def physical_state(self) -> torch.Tensor:
        """Return [r ECI m, v ECI m/s, physical mass kg] for comparisons."""
        if getattr(self, "_torch_state_eci", None) is not None:
            return self._torch_state_eci.clone()
        position, velocity = self._local_state()
        return torch.cat(
            (position.double() * LENGTH_SCALE_M,
             velocity.double() * LENGTH_SCALE_M / TIME_SCALE_S,
             self._mass_kg.unsqueeze(-1)),
            dim=-1,
        )

    @property
    def last_density_kg_m3(self) -> torch.Tensor | None:
        """Last MSIS density, or weighted stage mean for four-stage mode."""
        return self._last_density_kg_m3

    @property
    def msis_query_count(self) -> int:
        return self._msis_query_count

    def _query_msis_density(self, position_sim: torch.Tensor, elapsed_s: float) -> torch.Tensor:
        position_eci_m = position_sim.detach().cpu().numpy().astype("float64") * LENGTH_SCALE_M
        density_cpu = self._msis_density.density(position_eci_m, elapsed_s)
        self._msis_query_count += 1
        return torch.as_tensor(density_cpu, device=position_sim.device, dtype=position_sim.dtype)

    def _density_at_eci(self, position_eci_m: torch.Tensor, time_s: torch.Tensor) -> torch.Tensor:
        """Same SI ECI/time density contract used by JAX RK4 stages."""
        altitude = torch.linalg.vector_norm(position_eci_m, dim=-1) - R_EARTH_SIM * LENGTH_SCALE_M
        valid = (torch.isfinite(position_eci_m).all(dim=-1)
                 & torch.isfinite(altitude)
                 & (altitude >= self.cfg.atmosphere_min_valid_altitude_m)
                 & (altitude <= self.cfg.atmosphere_max_valid_altitude_m))
        if self.cfg.atmosphere_model == "exponential":
            exponent = (-(altitude - self.cfg.h_ref_m) / self.cfg.scale_height_m).clamp(-80.0, 80.0)
            density = self.cfg.rho_ref_kg_m3 * torch.exp(exponent)
        else:
            fallback = torch.tensor([R_EARTH_SIM * LENGTH_SCALE_M + 400_000.0, 0.0, 0.0],
                                    device=position_eci_m.device, dtype=position_eci_m.dtype)
            safe_position = torch.where(valid[:, None], position_eci_m, fallback)
            density_cpu = self._msis_density.density(
                safe_position.detach().cpu().numpy(), time_s.detach().cpu().numpy(),
            )
            self._msis_query_count += 1
            density = torch.as_tensor(density_cpu, device=position_eci_m.device,
                                      dtype=position_eci_m.dtype)
        density = torch.where(valid, density, torch.full_like(density, float("nan")))
        self._last_density_kg_m3 = density
        return density

    def _sync_torch_orbit_to_sim(self, env_ids: torch.Tensor | None = None) -> None:
        """Copy the authoritative RK4 position to a stationary display body."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        root_state = self._satellite.data.default_root_state[env_ids].clone()
        root_state[:, :3] = (
            self._torch_state_eci[env_ids, :3] / LENGTH_SCALE_M
        ).to(root_state.dtype) + self.scene.env_origins[env_ids]
        root_state[:, 7:13] = 0.0
        self._satellite.write_root_state_to_sim(root_state, env_ids)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        clipped = actions.clamp(-1.0, 1.0)
        self._signed_thrust_n = clipped[:, 0] * self.cfg.max_thrust_n
        self._burn_duration_s = (clipped[:, 1] + 1.0) * 0.5 * self.cfg.control_dt_s
        self._fuel_step_kg.zero_()
        self._substep_index = 0

    def _apply_action(self) -> None:
        if self._torch_state_eci is not None:
            initial_mass = self._torch_state_eci[:, 6]
            next_state = propagate_physics_step(
                self._torch_state_eci, self._signed_thrust_n,
                self._burn_duration_s, self._substep_index * self.cfg.physics_dt_s,
                self._physics_step_count * self.cfg.physics_dt_s,
                self.cfg.physics_dt_s, self.cfg, self._density_at_eci,
            )
            self._torch_state_eci = next_state
            self._mass_kg = next_state[:, 6]
            self._fuel_step_kg += (initial_mass - next_state[:, 6]).clamp_min(0.0)
            self._sync_torch_orbit_to_sim()
            self._substep_index += 1
            self._physics_step_count += 1
            return
        position, velocity = self._local_state()
        on_s, fuel_kg = burn_time_and_fuel(
            self._mass_kg, self._signed_thrust_n, self._burn_duration_s,
            self._substep_index * self.cfg.physics_dt_s,
            self.cfg.physics_dt_s, self.cfg.dry_mass_kg, self.cfg.isp_s,
        )
        effective_thrust = self._signed_thrust_n * (on_s / self.cfg.physics_dt_s)
        density_kg_m3 = None
        stage_drag = None
        if self._msis_density is not None and self.cfg.include_drag:
            elapsed_s = self._physics_step_count * self.cfg.physics_dt_s
            if self.cfg.msis_stage_samples == 4:
                stage_drag, density_kg_m3 = rk4_stage_mean_drag_and_density(
                    position, velocity, self._mass_kg.to(position.dtype),
                    effective_thrust.to(position.dtype), self.cfg.physics_dt_s,
                    elapsed_s, self._query_msis_density,
                    include_j2=self.cfg.include_j2, cd=self.cfg.cd,
                    drag_area_m2=self.cfg.drag_area_m2,
                    rho_ref_kg_m3=self.cfg.rho_ref_kg_m3,
                    h_ref_m=self.cfg.h_ref_m,
                    scale_height_m=self.cfg.scale_height_m,
                )
            else:
                density_kg_m3 = self._query_msis_density(position, elapsed_s)
        self._last_density_kg_m3 = density_kg_m3
        acceleration = orbital_acceleration(
            position, velocity, self._mass_kg.to(position.dtype), effective_thrust.to(position.dtype),
            include_j2=self.cfg.include_j2,
            include_drag=self.cfg.include_drag and stage_drag is None,
            cd=self.cfg.cd, drag_area_m2=self.cfg.drag_area_m2,
            rho_ref_kg_m3=self.cfg.rho_ref_kg_m3,
            h_ref_m=self.cfg.h_ref_m, scale_height_m=self.cfg.scale_height_m,
            density_kg_m3=density_kg_m3,
        )
        if stage_drag is not None:
            acceleration = acceleration + stage_drag
        force = (self._engine_mass_kg * acceleration).to(position.dtype).unsqueeze(1)
        self._satellite.permanent_wrench_composer.set_forces_and_torques(forces=force, is_global=True)
        self._mass_kg = torch.maximum(self._mass_kg - fuel_kg, torch.as_tensor(self.cfg.dry_mass_kg, device=self.device))
        self._fuel_step_kg += fuel_kg
        self._substep_index += 1
        self._physics_step_count += 1

    def _get_observations(self) -> dict[str, torch.Tensor]:
        position, velocity = self._local_state()
        a_m, eccentricity = orbital_elements(position, velocity)
        target_a_m = R_EARTH_SIM * LENGTH_SCALE_M + self.cfg.nominal_altitude_m
        if self.cfg.reward_mode == "energy":
            a_m = energy_semimajor_axis_si(self._torch_state_eci, self.cfg.include_j2)
            target_a_m = self._target_energy_a_m
        observation = torch.stack(
            (a_m / target_a_m,
             eccentricity / self.cfg.e_scale,
             (a_m - target_a_m) / self.cfg.a_error_scale_m,
             (eccentricity - self.cfg.eccentricity) / self.cfg.e_scale,
             (self._mass_kg / self.cfg.initial_mass_kg).to(a_m.dtype)),
            dim=-1,
        )
        return {"policy": observation.to(torch.float32)}

    def _get_rewards(self) -> torch.Tensor:
        position, velocity = self._local_state()
        a_m, eccentricity = orbital_elements(position, velocity)
        target_a_m = R_EARTH_SIM * LENGTH_SCALE_M + self.cfg.nominal_altitude_m
        self.extras["osculating_a_error_m"] = a_m - target_a_m
        if self.cfg.reward_mode == "energy":
            a_m = energy_semimajor_axis_si(self._torch_state_eci, self.cfg.include_j2)
            target_a_m = self._target_energy_a_m
        reward_a = -self.cfg.w_a * ((a_m - target_a_m) / self.cfg.a_error_scale_m).square()
        reward_e = -self.cfg.w_e * (eccentricity / self.cfg.e_scale).square()
        reward_fuel = (-self.cfg.w_fuel * self._fuel_step_kg / self.cfg.fuel_scale_kg).to(a_m.dtype)
        self.extras["reward_a"] = reward_a
        self.extras["reward_e"] = reward_e
        self.extras["reward_fuel"] = reward_fuel
        self.extras["a_error_m"] = a_m - target_a_m
        self.extras["eccentricity"] = eccentricity
        self.extras["fuel_used_kg"] = self._fuel_step_kg.clone()
        # DirectRLEnv resets completed episodes before returning its observation.
        # PPO uses this pre-reset observation to bootstrap time limits correctly.
        self.extras["terminal_observation"] = self._get_observations()["policy"]
        return (reward_a + reward_e + reward_fuel).to(torch.float32)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        position, velocity = self._local_state()
        altitude_m = (torch.linalg.vector_norm(position, dim=-1) - R_EARTH_SIM) * LENGTH_SCALE_M
        finite = torch.isfinite(position).all(dim=-1) & torch.isfinite(velocity).all(dim=-1) & torch.isfinite(self._mass_kg)
        terminated = (~finite) | (altitude_m < self.cfg.min_altitude_m) | (altitude_m > self.cfg.max_altitude_m)
        # The configured decision count is exact; converting through scaled
        # scene seconds can make ceil(episode_length_s / step_dt) one step late.
        truncated = self.episode_length_buf >= self.cfg.max_episode_steps
        return terminated, truncated

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._satellite.reset(env_ids)
        super()._reset_idx(env_ids)
        self._mass_kg[env_ids] = self.cfg.initial_mass_kg
        self._fuel_step_kg[env_ids] = 0.0
        self._signed_thrust_n[env_ids] = 0.0
        self._burn_duration_s[env_ids] = 0.0
        phase_dtype = torch.float64 if self._torch_state_eci is not None else torch.float32
        phase = torch.zeros(len(env_ids), device=self.device, dtype=phase_dtype)
        if self.cfg.randomize_phase or self.cfg.randomize_initial_conditions:
            phase = 2.0 * math.pi * torch.rand(len(env_ids), device=self.device,
                                               dtype=phase_dtype, generator=self._rng)
        altitude = torch.full_like(phase, self.cfg.nominal_altitude_m)
        eccentricity = torch.full_like(phase, self.cfg.eccentricity)
        inclination = torch.full_like(phase, self.cfg.inclination_deg)
        if self.cfg.randomize_initial_conditions:
            altitude += self.cfg.semimajor_axis_sigma_m * torch.randn(
                phase.shape, device=self.device, dtype=phase_dtype, generator=self._rng)
            eccentricity = (eccentricity + self.cfg.eccentricity_sigma * torch.randn(
                phase.shape, device=self.device, dtype=phase_dtype, generator=self._rng)).clamp(0.0, 0.01)
            inclination += self.cfg.inclination_sigma_deg * torch.randn(
                phase.shape, device=self.device, dtype=phase_dtype, generator=self._rng)
        position, velocity = initial_orbit(
            phase, altitude, eccentricity, inclination
        )
        if self.cfg.reward_mode == "energy":
            reference_position, reference_velocity = initial_orbit(
                phase, self.cfg.nominal_altitude_m, eccentricity, inclination)
            reference_state = torch.cat((
                reference_position * LENGTH_SCALE_M,
                reference_velocity * LENGTH_SCALE_M / TIME_SCALE_S,
                torch.full((len(env_ids), 1), self.cfg.initial_mass_kg,
                           device=self.device, dtype=phase_dtype),
            ), dim=-1)
            self._target_energy_a_m[env_ids] = energy_semimajor_axis_si(
                reference_state, self.cfg.include_j2)
        root_state = self._satellite.data.default_root_state[env_ids].clone()
        root_state[:, :3] = position.to(root_state.dtype) + self.scene.env_origins[env_ids]
        if self._torch_state_eci is None:
            root_state[:, 7:10] = velocity
        else:
            root_state[:, 7:10] = 0.0
            self._torch_state_eci[env_ids] = torch.cat((
                position * LENGTH_SCALE_M,
                velocity * LENGTH_SCALE_M / TIME_SCALE_S,
                torch.full((len(env_ids), 1), self.cfg.initial_mass_kg,
                           device=self.device, dtype=phase_dtype),
            ), dim=-1)
        root_state[:, 10:13] = 0.0
        self._satellite.write_root_state_to_sim(root_state, env_ids)
