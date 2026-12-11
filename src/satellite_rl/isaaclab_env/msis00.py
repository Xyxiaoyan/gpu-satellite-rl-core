"""Common CPU NRLMSISE-00 model for JAX and Isaac Lab stage batches.

The orbit state is in a simplified inertial frame. Earth rotation uses GMST
with UTC as an approximation to UT1; precession, nutation and polar motion
are omitted. Coordinates supplied to MSIS are WGS84 geodetic coordinates.
"""

from __future__ import annotations

import numpy as np

from satellite_rl.constants import R_EARTH

WGS84_FLATTENING = 1.0 / 298.257223563
WGS84_E2 = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING)
WGS84_B_M = R_EARTH * (1.0 - WGS84_FLATTENING)
MSIS_MODEL_VERSION = 0  # pymsis: NRLMSISE-00


def gmst_rad(date_utc: np.datetime64 | np.ndarray) -> float | np.ndarray:
    """Approximate Greenwich mean sidereal angle, treating UTC as UT1."""
    unix_s = (date_utc - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
    jd = 2440587.5 + unix_s / 86400.0
    centuries = (jd - 2451545.0) / 36525.0
    degrees = (
        280.46061837 + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * centuries**2 - centuries**3 / 38710000.0
    )
    angle = np.deg2rad(degrees % 360.0)
    return float(angle) if np.ndim(angle) == 0 else angle


def eci_to_geodetic(position_eci_m: np.ndarray, date_utc: np.datetime64 | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return WGS84 longitude/latitude in degrees and height in km."""
    position = np.asarray(position_eci_m, dtype=np.float64)
    if position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("position_eci_m must have shape (N, 3)")
    angle = gmst_rad(date_utc)
    cosine, sine = np.cos(angle), np.sin(angle)
    x = cosine * position[:, 0] + sine * position[:, 1]
    y = -sine * position[:, 0] + cosine * position[:, 1]
    z = position[:, 2]
    p = np.hypot(x, y)
    auxiliary = np.arctan2(z * R_EARTH, p * WGS84_B_M)
    second_eccentricity_sq = (R_EARTH**2 - WGS84_B_M**2) / WGS84_B_M**2
    latitude = np.arctan2(
        z + second_eccentricity_sq * WGS84_B_M * np.sin(auxiliary)**3,
        p - WGS84_E2 * R_EARTH * np.cos(auxiliary)**3,
    )
    prime_vertical_radius = R_EARTH / np.sqrt(1.0 - WGS84_E2 * np.sin(latitude)**2)
    height = np.divide(p, np.cos(latitude), out=np.zeros_like(p), where=p > 1e-9) - prime_vertical_radius
    height = np.where(p > 1e-9, height, np.abs(z) - WGS84_B_M)
    return np.rad2deg(np.arctan2(y, x)), np.rad2deg(latitude), height / 1000.0


class Msis00BatchDensity:
    """Evaluate one aligned ECI-position/time batch with pymsis on CPU."""

    def __init__(
        self, epoch_utc: str, f107: float, f107a: float, ap7: tuple[float, ...],
        geomagnetic_activity: int = -1,
    ):
        import pymsis

        self._pymsis = pymsis
        self.epoch_utc = np.datetime64(epoch_utc, "ns")
        if np.isnat(self.epoch_utc):
            raise ValueError("epoch_utc must be a valid UTC timestamp")
        if len(ap7) != 7 or not np.isfinite(ap7).all() or not np.isfinite([f107, f107a]).all():
            raise ValueError("MSIS requires finite F10.7 values and seven Ap values")
        if geomagnetic_activity not in (-1, 1):
            raise ValueError("geomagnetic_activity must be -1 (3-hourly Ap) or 1 (daily Ap)")
        self.f107 = float(f107)
        self.f107a = float(f107a)
        self.ap7 = np.asarray(ap7, dtype=np.float64)
        self.geomagnetic_activity = geomagnetic_activity

    def density(self, position_eci_m: np.ndarray, elapsed_s: float | np.ndarray) -> np.ndarray:
        """Return aligned mass density in kg/m³ for scalar or per-position times."""
        elapsed = np.asarray(elapsed_s, dtype=np.float64)
        if not np.isfinite(elapsed).all():
            raise ValueError("elapsed_s must be finite")
        if elapsed.ndim > 1 or (elapsed.ndim == 1 and elapsed.shape[0] != len(position_eci_m)):
            raise ValueError("elapsed_s must be scalar or have one value per position")
        date_utc = self.epoch_utc + np.rint(elapsed * 1e9).astype("timedelta64[ns]")
        longitude_deg, latitude_deg, altitude_km = eci_to_geodetic(position_eci_m, date_utc)
        if not np.isfinite(altitude_km).all() or ((altitude_km < 0.0) | (altitude_km > 1000.0)).any():
            raise ValueError("NRLMSISE-00 altitude must be finite and within 0–1000 km")
        count = len(altitude_km)
        output = self._pymsis.calculate(
            np.broadcast_to(date_utc, (count,)), longitude_deg, latitude_deg, altitude_km,
            f107s=np.full(count, self.f107),
            f107as=np.full(count, self.f107a),
            aps=np.broadcast_to(self.ap7, (count, 7)).copy(),
            version=MSIS_MODEL_VERSION,
            geomagnetic_activity=self.geomagnetic_activity,
        )
        density = np.asarray(output[..., self._pymsis.Variable.MASS_DENSITY], dtype=np.float64).reshape(count)
        if not np.isfinite(density).all() or (density <= 0.0).any():
            raise ValueError("NRLMSISE-00 returned nonfinite or nonpositive density")
        return density
