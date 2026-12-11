"""Validated configuration and JAX-friendly scalar parameter tuples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import yaml


class AtmosphereParams(NamedTuple):
    rho_ref_kg_m3: float
    h_ref_m: float
    scale_height_m: float
    min_valid_altitude_m: float
    max_valid_altitude_m: float


class DynamicsParams(NamedTuple):
    atmosphere: AtmosphereParams
    include_j2: bool
    include_drag: bool
    cd: float
    drag_area_m2: float
    dry_mass_kg: float
    isp_s: float


@dataclass(frozen=True)
class MsisSettings:
    epoch_utc: str
    f107: float
    f107a: float
    ap7: tuple[float, ...]
    geomagnetic_activity: int
    workers: int
    start_method: str = "forkserver"


@dataclass(frozen=True)
class RunConfig:
    seed: int
    jax_enable_x64: bool
    integration_dt_s: float
    control_dt_s: float
    dynamics: DynamicsParams
    initial_mass_kg: float
    max_thrust_N: float
    nominal_altitude_m: float
    eccentricity: float
    inclination_deg: float
    randomize_initial_conditions: bool = True
    semimajor_axis_sigma_m: float = 50.0
    eccentricity_sigma: float = 0.00002
    inclination_sigma_deg: float = 0.01
    max_episode_steps: int = 80
    min_altitude_m: float = 200000.0
    a_error_scale_m: float = 5000.0
    e_scale: float = 0.005
    fuel_scale_kg: float = 0.0001
    w_a: float = 1.0
    w_e: float = 0.1
    w_fuel: float = 0.01
    reward_mode: str = "osculating"
    atmosphere_model: str = "exponential"
    msis: MsisSettings | None = None


def load_config(path: str | Path) -> RunConfig:
    with Path(path).open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    p, sat, orb = raw["physics"], raw["satellite"], raw["orbit"]
    atm = p["atmosphere"]
    atmosphere_model = str(atm["model"])
    if atmosphere_model not in ("exponential", "nrlmsise00"):
        raise ValueError("Atmosphere model must be exponential or nrlmsise00")
    atmosphere = AtmosphereParams(*(float(atm[k]) for k in (
        "rho_ref_kg_m3", "h_ref_m", "scale_height_m",
        "min_valid_altitude_m", "max_valid_altitude_m")))
    dynamics = DynamicsParams(
        atmosphere, bool(p["include_j2"]), bool(p["include_drag"]),
        float(sat["cd"]), float(sat["drag_area_m2"]),
        float(sat["dry_mass_kg"]), float(sat["isp_s"]),
    )
    env = raw.get("env", {})
    reward = raw.get("reward", {})
    msis = None
    if atmosphere_model == "nrlmsise00":
        import numpy as np

        ap7 = tuple(float(value) for value in atm["ap7"])
        msis = MsisSettings(
            str(atm["epoch_utc"]), float(atm["f107"]), float(atm["f107a"]),
            ap7, int(atm.get("geomagnetic_activity", -1)), int(atm.get("workers", 4)),
            str(atm.get("start_method", "forkserver")),
        )
        try:
            valid_epoch = not np.isnat(np.datetime64(msis.epoch_utc, "ns"))
        except (TypeError, ValueError):
            valid_epoch = False
        if (not valid_epoch or len(ap7) != 7 or
                not np.isfinite((msis.f107, msis.f107a, *ap7)).all() or
                msis.geomagnetic_activity not in (-1, 1) or msis.workers < 0 or
                msis.start_method not in ("spawn", "forkserver")):
            raise ValueError("Invalid NRLMSISE-00 epoch, indices, Ap mode, worker count or start method")
    config = RunConfig(
        int(raw["seed"]), bool(raw["jax_enable_x64"]),
        float(p["integration_dt_s"]), float(p["control_dt_s"]), dynamics,
        float(sat["initial_mass_kg"]), float(sat["max_thrust_N"]),
        float(orb["nominal_altitude_m"]), float(orb["eccentricity"]),
        float(orb["inclination_deg"]),
        bool(orb.get("randomize_initial_conditions", True)),
        float(orb.get("semimajor_axis_sigma_m", 50.0)),
        float(orb.get("eccentricity_sigma", 0.00002)),
        float(orb.get("inclination_sigma_deg", 0.01)),
        int(env.get("max_episode_steps", 80)),
        float(env.get("min_altitude_m", 200000.0)),
        float(reward.get("a_error_scale_m", 5000.0)),
        float(reward.get("e_scale", 0.005)),
        float(reward.get("fuel_scale_kg", 0.0001)),
        float(reward.get("w_a", 1.0)),
        float(reward.get("w_e", 0.1)),
        float(reward.get("w_fuel", 0.01)),
        str(reward.get("mode", "osculating")), atmosphere_model, msis,
    )
    if atmosphere.rho_ref_kg_m3 <= 0 or atmosphere.scale_height_m <= 0:
        raise ValueError("Atmospheric density and scale height must be positive")
    if config.reward_mode not in ("osculating", "energy"):
        raise ValueError("Reward mode must be osculating or energy")
    if not atmosphere.min_valid_altitude_m < config.nominal_altitude_m < atmosphere.max_valid_altitude_m:
        raise ValueError("Nominal orbit is outside atmosphere model validity range")
    if atmosphere_model == "nrlmsise00" and (
        atmosphere.min_valid_altitude_m < 0 or atmosphere.max_valid_altitude_m > 1_000_000.0
    ):
        raise ValueError("NRLMSISE-00 valid altitude range must stay within 0–1000 km")
    if not (config.integration_dt_s > 0 and config.control_dt_s > 0):
        raise ValueError("Time steps must be positive")
    if not (0 <= config.eccentricity < 1):
        raise ValueError("Eccentricity must be in [0, 1)")
    if not (0 < dynamics.dry_mass_kg <= config.initial_mass_kg):
        raise ValueError("Require 0 < dry mass <= initial mass")
    if dynamics.isp_s <= 0 or config.max_thrust_N < 0 or dynamics.drag_area_m2 < 0 or dynamics.cd < 0:
        raise ValueError("Invalid satellite propulsion or drag parameters")
    if (config.max_episode_steps < 1 or config.min_altitude_m < 0 or
            min(config.a_error_scale_m, config.e_scale, config.fuel_scale_kg) <= 0 or
            min(config.semimajor_axis_sigma_m, config.eccentricity_sigma,
                config.inclination_sigma_deg, config.w_a, config.w_e, config.w_fuel) < 0):
        raise ValueError("Invalid orbit randomization, episode or reward parameters")
    return config


def configure_jax(config: RunConfig):
    """Set precision before creating JAX arrays, then report the actual devices."""
    import jax

    jax.config.update("jax_enable_x64", config.jax_enable_x64)
    return jax.devices()
