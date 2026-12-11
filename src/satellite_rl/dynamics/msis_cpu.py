"""Shared host-side NRLMSISE-00 batches for JAX and Isaac Lab.

Both frontends submit an ECI position batch and elapsed UTC seconds to this
same CPU adapter. JAX imports are local to the optional device callback, so
Isaac Lab can use the CPU adapter without installing JAX in its environment.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from satellite_rl.config import MsisSettings
from satellite_rl.constants import R_EARTH
from satellite_rl.isaaclab_env.msis00 import MSIS_MODEL_VERSION, Msis00BatchDensity


_worker_model: Msis00BatchDensity | None = None


def _init_worker(settings: MsisSettings) -> None:
    global _worker_model
    _worker_model = Msis00BatchDensity(
        settings.epoch_utc, settings.f107, settings.f107a,
        settings.ap7, settings.geomagnetic_activity,
    )


def _calculate_chunk(job: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    assert _worker_model is not None
    positions, elapsed_s = job
    return _worker_model.density(positions, elapsed_s)


def _calculate_chunk_with_metrics(job: tuple[np.ndarray, np.ndarray]):
    start = time.process_time()
    density = _calculate_chunk(job)
    cpu_s = time.process_time() - start
    with open("/proc/self/statm", encoding="ascii") as stream:
        resident_pages = int(stream.readline().split()[1])
    rss_mib = resident_pages * os.sysconf("SC_PAGE_SIZE") / 1024.0**2
    return density, os.getpid(), cpu_s, rss_mib


class MsisCpuPool:
    """Persistent MSIS model with 0=serial or N spawned worker processes.

    Construct and close outside JIT. The entry script must use a Python main
    guard because spawned children import its main module.
    """

    def __init__(self, settings: MsisSettings, *, collect_worker_metrics: bool = False):
        if settings.start_method not in ("spawn", "forkserver"):
            raise ValueError("MSIS start_method must be 'spawn' or 'forkserver'")
        if settings.start_method not in mp.get_all_start_methods():
            raise ValueError(f"MSIS start_method {settings.start_method!r} is unavailable on this platform")
        self.settings = settings
        self.collect_worker_metrics = collect_worker_metrics
        self.query_count = 0
        self.worker_cpu_s = 0.0
        self.worker_rss_mib: dict[int, float] = {}
        self.trace_limit = 0
        self.stage_trace: list[dict[str, object]] = []
        self._serial = Msis00BatchDensity(
            settings.epoch_utc, settings.f107, settings.f107a,
            settings.ap7, settings.geomagnetic_activity,
        )
        self._pool = (
            ProcessPoolExecutor(
                max_workers=settings.workers,
                mp_context=mp.get_context(settings.start_method),
                initializer=_init_worker,
                initargs=(settings,),
            )
            if settings.workers else None
        )

    def density_numpy(self, positions_eci_m: np.ndarray,
                      epoch_elapsed_s: float | np.ndarray) -> np.ndarray:
        """Compute one aligned batch, preserving satellite order and FP64 output."""
        positions = np.asarray(positions_eci_m, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions_eci_m must have shape (N, 3)")
        if len(positions) == 0:
            return np.empty(0, dtype=np.float64)
        self.query_count += 1
        times = np.broadcast_to(np.asarray(epoch_elapsed_s, dtype=np.float64),
                                (len(positions),))
        if self._pool is None:
            density = self._serial.density(positions, times)
        else:
            active_workers = min(self.settings.workers, len(positions))
            positions_chunks = np.array_split(positions, active_workers)
            time_chunks = np.array_split(times, active_workers)
            jobs = zip(positions_chunks, time_chunks)
            if self.collect_worker_metrics:
                output = list(self._pool.map(_calculate_chunk_with_metrics, jobs))
                self.worker_cpu_s += sum(part[2] for part in output)
                for _, pid, _, rss_mib in output:
                    self.worker_rss_mib[pid] = max(rss_mib, self.worker_rss_mib.get(pid, 0.0))
                density = np.concatenate([part[0] for part in output])
            else:
                density = np.concatenate(list(self._pool.map(_calculate_chunk, jobs)))
        if len(self.stage_trace) < self.trace_limit:
            self.stage_trace.append({
                "position_eci_m": positions[0].tolist(),
                "epoch_elapsed_s": float(times[0]),
                "density_kg_m3": float(density[0]),
            })
        return density

    def density(self, positions_eci_m: np.ndarray,
                epoch_elapsed_s: float | np.ndarray) -> np.ndarray:
        """Common CPU density API for the Torch/PhysX and JAX frontends."""
        return self.density_numpy(positions_eci_m, epoch_elapsed_s)

    def input_metadata(self) -> dict[str, object]:
        """Record the physical MSIS inputs without backend-specific details."""
        return {
            "model": "NRLMSISE-00",
            "pymsis_model_version": MSIS_MODEL_VERSION,
            "epoch_utc": self.settings.epoch_utc,
            "f107": self.settings.f107,
            "f107a": self.settings.f107a,
            "ap7": list(self.settings.ap7),
            "geomagnetic_activity": self.settings.geomagnetic_activity,
        }

    def jax_density(self, altitude_m, time_s, position_eci_m, atmosphere_params):
        """Return batched JAX density through one host callback per RK4 stage."""
        import jax
        import jax.numpy as jnp

        valid = (jnp.isfinite(position_eci_m).all(axis=-1)
                 & jnp.isfinite(altitude_m)
                 & (altitude_m >= atmosphere_params.min_valid_altitude_m)
                 & (altitude_m <= atmosphere_params.max_valid_altitude_m))
        fallback = jnp.asarray((R_EARTH + 400_000.0, 0.0, 0.0),
                               dtype=position_eci_m.dtype)
        safe_position = jnp.where(valid[..., None], position_eci_m, fallback)
        output_spec = jax.ShapeDtypeStruct(altitude_m.shape, position_eci_m.dtype)

        def calculate(positions, times):
            return self.density_numpy(positions, times).astype(positions.dtype)

        rho = jax.pure_callback(calculate, output_spec, safe_position, time_s,
                                vmap_method="sequential")
        return jnp.where(valid, rho, jnp.nan)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
