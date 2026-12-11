"""Vectorized orbital forces in scaled PhysX coordinates.

One scene length unit is 1e6 metres and one scene second is 1000 SI seconds.
Scaling keeps PhysX scene magnitudes near unity, but does not increase the
effective precision of its float32 rigid-body position and velocity buffers.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from satellite_rl.constants import G0, J2, MU_EARTH, OMEGA_EARTH, R_EARTH

LENGTH_SCALE_M = 1_000_000.0
TIME_SCALE_S = 1_000.0
R_EARTH_SIM = R_EARTH / LENGTH_SCALE_M
MU_EARTH_SIM = MU_EARTH * TIME_SCALE_S**2 / LENGTH_SCALE_M**3
OMEGA_EARTH_SIM = OMEGA_EARTH * TIME_SCALE_S


def drag_acceleration_sim(
    position_sim: torch.Tensor,
    velocity_sim: torch.Tensor,
    mass_kg: torch.Tensor,
    density_kg_m3: torch.Tensor,
    cd: float,
    drag_area_m2: float,
) -> torch.Tensor:
    """Corotating drag in scene units, retaining each stage's own velocity."""
    co_rotation = torch.stack(
        (-OMEGA_EARTH_SIM * position_sim[:, 1],
         OMEGA_EARTH_SIM * position_sim[:, 0],
         torch.zeros_like(position_sim[:, 0])),
        dim=-1,
    )
    relative_velocity = velocity_sim - co_rotation
    relative_speed = torch.linalg.vector_norm(relative_velocity, dim=-1)
    return -(
        0.5 * cd * drag_area_m2 * LENGTH_SCALE_M
        * density_kg_m3 * relative_speed / mass_kg.clamp_min(1e-12)
    ).unsqueeze(-1) * relative_velocity


def orbital_acceleration(
    position_sim: torch.Tensor,
    velocity_sim: torch.Tensor,
    mass_kg: torch.Tensor,
    signed_thrust_n: torch.Tensor,
    *,
    include_j2: bool,
    include_drag: bool,
    cd: float,
    drag_area_m2: float,
    rho_ref_kg_m3: float,
    h_ref_m: float,
    scale_height_m: float,
    density_kg_m3: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return acceleration in scene length units per scene second squared.

    All inputs have a leading batch axis. ``signed_thrust_n`` is the effective
    thrust averaged over the current physics step. The caller tracks propellant.
    """
    radius_sq = torch.sum(position_sim.square(), dim=-1).clamp_min(1e-12)
    radius = torch.sqrt(radius_sq)
    acceleration = -MU_EARTH_SIM * position_sim / (radius_sq * radius).unsqueeze(-1)

    if include_j2:
        z = position_sim[:, 2]
        q = 5.0 * z.square() / radius_sq
        j2_vector = torch.stack(
            (position_sim[:, 0] * (q - 1.0),
             position_sim[:, 1] * (q - 1.0),
             z * (q - 3.0)),
            dim=-1,
        )
        acceleration = acceleration + (
            1.5 * J2 * MU_EARTH_SIM * R_EARTH_SIM**2
            * j2_vector / (radius_sq.square() * radius).unsqueeze(-1)
        )

    safe_mass = mass_kg.clamp_min(1e-12)
    if include_drag:
        if density_kg_m3 is None:
            altitude_m = (radius - R_EARTH_SIM) * LENGTH_SCALE_M
            exponent = (-(altitude_m - h_ref_m) / scale_height_m).clamp(-80.0, 80.0)
            rho = rho_ref_kg_m3 * torch.exp(exponent)
        else:
            if density_kg_m3.shape != radius.shape:
                raise ValueError("density_kg_m3 must have shape (N,)")
            rho = density_kg_m3.to(device=position_sim.device, dtype=position_sim.dtype)
        acceleration = acceleration + drag_acceleration_sim(
            position_sim, velocity_sim, safe_mass, rho, cd, drag_area_m2,
        )

    speed = torch.linalg.vector_norm(velocity_sim, dim=-1).clamp_min(1e-12)
    acceleration = acceleration + (
        signed_thrust_n * TIME_SCALE_S**2 / (LENGTH_SCALE_M * safe_mass * speed)
    ).unsqueeze(-1) * velocity_sim
    return acceleration


def rk4_stage_mean_drag_and_density(
    position_sim: torch.Tensor,
    velocity_sim: torch.Tensor,
    mass_kg: torch.Tensor,
    signed_thrust_n: torch.Tensor,
    physics_dt_s: float,
    elapsed_s: float,
    density_at: Callable[[torch.Tensor, float], torch.Tensor],
    *,
    include_j2: bool,
    cd: float,
    drag_area_m2: float,
    rho_ref_kg_m3: float,
    h_ref_m: float,
    scale_height_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Query four RK4 stages and average their individual drag accelerations.

    Stage forces predict the positions supplied to MSIS. PhysX still advances
    the real rigid body with one force for the whole physics step; stage mass
    and effective thrust are fixed within this predictor step. Return both the
    mean drag and mean density (for diagnostics).
    """
    h = physics_dt_s / TIME_SCALE_S
    half_time = elapsed_s + 0.5 * physics_dt_s
    force_kwargs = dict(
        include_j2=include_j2, include_drag=True, cd=cd,
        drag_area_m2=drag_area_m2, rho_ref_kg_m3=rho_ref_kg_m3,
        h_ref_m=h_ref_m, scale_height_m=scale_height_m,
    )

    rho1 = density_at(position_sim, elapsed_s)
    a1 = orbital_acceleration(position_sim, velocity_sim, mass_kg,
                              signed_thrust_n, density_kg_m3=rho1, **force_kwargs)
    p2 = position_sim + 0.5 * h * velocity_sim
    v2 = velocity_sim + 0.5 * h * a1
    rho2 = density_at(p2, half_time)
    a2 = orbital_acceleration(p2, v2, mass_kg, signed_thrust_n,
                              density_kg_m3=rho2, **force_kwargs)
    p3 = position_sim + 0.5 * h * v2
    v3 = velocity_sim + 0.5 * h * a2
    rho3 = density_at(p3, half_time)
    a3 = orbital_acceleration(p3, v3, mass_kg, signed_thrust_n,
                              density_kg_m3=rho3, **force_kwargs)
    p4 = position_sim + h * v3
    v4 = velocity_sim + h * a3
    rho4 = density_at(p4, elapsed_s + physics_dt_s)
    drags = (
        drag_acceleration_sim(position_sim, velocity_sim, mass_kg, rho1, cd, drag_area_m2),
        drag_acceleration_sim(p2, v2, mass_kg, rho2, cd, drag_area_m2),
        drag_acceleration_sim(p3, v3, mass_kg, rho3, cd, drag_area_m2),
        drag_acceleration_sim(p4, v4, mass_kg, rho4, cd, drag_area_m2),
    )
    return ((drags[0] + 2.0 * drags[1] + 2.0 * drags[2] + drags[3]) / 6.0,
            (rho1 + 2.0 * rho2 + 2.0 * rho3 + rho4) / 6.0)


def orbital_elements(position_sim: torch.Tensor, velocity_sim: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-body osculating semi-major axis in metres and eccentricity magnitude."""
    radius = torch.linalg.vector_norm(position_sim, dim=-1).clamp_min(1e-12)
    speed_sq = torch.sum(velocity_sim.square(), dim=-1)
    reciprocal_a = 2.0 / radius - speed_sq / MU_EARTH_SIM
    a_m = LENGTH_SCALE_M / reciprocal_a
    angular_momentum = torch.linalg.cross(position_sim, velocity_sim)
    e_vec = torch.linalg.cross(velocity_sim, angular_momentum) / MU_EARTH_SIM - position_sim / radius.unsqueeze(-1)
    return a_m, torch.linalg.vector_norm(e_vec, dim=-1)


def energy_semimajor_axis_si(state: torch.Tensor, include_j2: bool = True) -> torch.Tensor:
    """Energy-equivalent length in metres, matching the JAX training observation."""
    position = state[:, :3]
    radius = torch.linalg.vector_norm(position, dim=-1)
    z_over_r = position[:, 2] / radius
    p2 = 0.5 * (3.0 * z_over_r.square() - 1.0)
    potential = -MU_EARTH / radius
    if include_j2:
        potential = potential + MU_EARTH * J2 * R_EARTH**2 * p2 / radius**3
    energy = 0.5 * state[:, 3:6].square().sum(dim=-1) + potential
    return -MU_EARTH / (2.0 * energy)


def initial_orbit(
    phase_rad: torch.Tensor, altitude_m: float, eccentricity: float, inclination_deg: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Periapsis-referenced ECI state in scaled scene units."""
    inclination = torch.deg2rad(torch.as_tensor(inclination_deg, device=phase_rad.device, dtype=phase_rad.dtype))
    cos_f, sin_f = torch.cos(phase_rad), torch.sin(phase_rad)
    cos_i, sin_i = torch.cos(inclination), torch.sin(inclination)
    a_sim = R_EARTH_SIM + altitude_m / LENGTH_SCALE_M
    p_sim = a_sim * (1.0 - eccentricity**2)
    radius = p_sim / (1.0 + eccentricity * cos_f)
    speed_factor = (MU_EARTH_SIM / p_sim) ** 0.5
    position = torch.stack((radius * cos_f, radius * sin_f * cos_i, radius * sin_f * sin_i), dim=-1)
    velocity = torch.stack(
        (-speed_factor * sin_f,
         speed_factor * (eccentricity + cos_f) * cos_i,
         speed_factor * (eccentricity + cos_f) * sin_i),
        dim=-1,
    )
    return position, velocity


def burn_time_and_fuel(
    mass_kg: torch.Tensor,
    signed_thrust_n: torch.Tensor,
    requested_burn_s: torch.Tensor,
    elapsed_s: float,
    physics_dt_s: float,
    dry_mass_kg: float,
    isp_s: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exactly account for burn and fuel time within one fixed PhysX step."""
    requested_on_s = (requested_burn_s - elapsed_s).clamp(0.0, physics_dt_s)
    thrust_magnitude = signed_thrust_n.abs()
    fuel_limited_s = (mass_kg - dry_mass_kg).clamp_min(0.0) * isp_s * G0 / thrust_magnitude.clamp_min(1e-30)
    on_s = torch.minimum(requested_on_s, fuel_limited_s)
    fuel_kg = thrust_magnitude * on_s / (isp_s * G0)
    return on_s, fuel_kg
