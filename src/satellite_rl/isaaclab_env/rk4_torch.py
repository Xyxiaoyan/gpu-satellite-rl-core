"""Batched SI-unit Torch RK4 orbit propagator for an Isaac Lab task mode.

This mode owns the orbit state. PhysX may display it, but does not integrate it.
The density callback receives ECI positions (m) and elapsed UTC seconds for
each RK4 stage, matching the JAX propagator's atmosphere call contract.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from satellite_rl.constants import G0, J2, MU_EARTH, OMEGA_EARTH, R_EARTH


def state_derivative(
    state: torch.Tensor,
    time_s: torch.Tensor,
    signed_thrust_n: torch.Tensor,
    cfg,
    density_at: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Return [v, a, mdot] in SI units for an entire satellite batch."""
    position, velocity, mass = state[:, :3], state[:, 3:6], state[:, 6]
    radius_sq = position.square().sum(dim=-1).clamp_min(1.0)
    radius = torch.sqrt(radius_sq)
    acceleration = -MU_EARTH * position / (radius_sq * radius).unsqueeze(-1)
    if cfg.include_j2:
        z = position[:, 2]
        q = 5.0 * z.square() / radius_sq
        vector = torch.stack((position[:, 0] * (q - 1.0),
                              position[:, 1] * (q - 1.0),
                              z * (q - 3.0)), dim=-1)
        acceleration = acceleration + (
            1.5 * J2 * MU_EARTH * R_EARTH**2
            * vector / (radius_sq.square() * radius).unsqueeze(-1)
        )
    if cfg.include_drag:
        rho = density_at(position, time_s)
        co_rotation = torch.stack((
            -OMEGA_EARTH * position[:, 1],
            OMEGA_EARTH * position[:, 0],
            torch.zeros_like(radius),
        ), dim=-1)
        relative_velocity = velocity - co_rotation
        relative_speed = torch.linalg.vector_norm(relative_velocity, dim=-1)
        acceleration = acceleration - (
            0.5 * cfg.cd * cfg.drag_area_m2 * rho * relative_speed
            / mass.clamp_min(1e-12)
        ).unsqueeze(-1) * relative_velocity
    speed = torch.linalg.vector_norm(velocity, dim=-1).clamp_min(1e-12)
    acceleration = acceleration + (
        signed_thrust_n / (mass.clamp_min(1e-12) * speed)
    ).unsqueeze(-1) * velocity
    mdot = -signed_thrust_n.abs() / (cfg.isp_s * G0)
    return torch.cat((velocity, acceleration, mdot[:, None]), dim=-1)


def rk4_step(
    state: torch.Tensor,
    time_s: torch.Tensor,
    h_s: torch.Tensor,
    signed_thrust_n: torch.Tensor,
    cfg,
    density_at: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """One vectorized RK4 step with per-environment durations."""
    h = h_s[:, None]
    k1 = state_derivative(state, time_s, signed_thrust_n, cfg, density_at)
    k2 = state_derivative(state + 0.5 * h * k1, time_s + 0.5 * h_s,
                          signed_thrust_n, cfg, density_at)
    k3 = state_derivative(state + 0.5 * h * k2, time_s + 0.5 * h_s,
                          signed_thrust_n, cfg, density_at)
    k4 = state_derivative(state + h * k3, time_s + h_s,
                          signed_thrust_n, cfg, density_at)
    return state + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def propagate_physics_step(
    state: torch.Tensor,
    signed_thrust_n: torch.Tensor,
    burn_duration_s: torch.Tensor,
    elapsed_control_s: float,
    epoch_elapsed_s: float,
    physics_dt_s: float,
    cfg,
    density_at: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Split one physical step at the burn and dry-mass boundaries."""
    count = len(state)
    h = torch.full((count,), physics_dt_s, dtype=state.dtype, device=state.device)
    t0 = torch.full_like(h, epoch_elapsed_s)
    fuel_time = ((state[:, 6] - cfg.dry_mass_kg).clamp_min(0.0)
                 * cfg.isp_s * G0 / signed_thrust_n.abs().clamp_min(1e-30))
    h_on = torch.minimum((burn_duration_s - elapsed_control_s).clamp(0.0, physics_dt_s), fuel_time)
    thrust_on = torch.where(h_on > 0.0, signed_thrust_n, torch.zeros_like(signed_thrust_n))
    if torch.any(h_on > 0.0):
        after_on = rk4_step(state, t0, h_on, thrust_on, cfg, density_at)
    else:
        after_on = state
    after_on = after_on.clone()
    after_on[:, 6] = after_on[:, 6].clamp_min(cfg.dry_mass_kg)
    return rk4_step(after_on, t0 + h_on, h - h_on,
                    torch.zeros_like(signed_thrust_n), cfg, density_at)
