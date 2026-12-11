# GPU Satellite RL Simulator — Core Code

This repository contains the core implementation used for a 350 km satellite orbit-keeping experiment:

- FP64 JAX batched orbit propagation and PPO;
- FP64 PyTorch RK4 propagation inside Isaac Lab, with a separate PhysX rigid-body path;
- batched NRLMSISE-00 density calculations shared by the two environments.

The orbital model uses two-body gravity, J2, co-rotating atmospheric drag, low thrust and fixed-step RK4. The included experiment configurations use a 10 s integration step, a 300 s decision interval, 128 environments and 100 PPO updates. The training reward uses a J2-corrected energy-equivalent length. It is a diagnostic length derived from orbital energy, not a mean orbital element.

## Layout

| Path | Purpose |
|---|---|
| `src/satellite_rl/dynamics/` | JAX force models, RK4 and CPU MSISE process pool |
| `src/satellite_rl/envs/` | Batched JAX orbit-keeping environment |
| `src/satellite_rl/isaaclab_env/` | Isaac Lab environment, PyTorch RK4 and shared MSISE adapter |
| `src/satellite_rl/rl/` | JAX and PyTorch PPO implementations |
| `scripts/train_ppo_msis.py` | JAX training entry point |
| `scripts/train_isaaclab_ppo.py` | Isaac Lab training entry point |
| `configs/` | Configuration of the 350 km MSISE training runs |

## Requirements and usage

Use Python 3.11. Install the package in a JAX environment with `pip install -e .`; install a CUDA-compatible JAX build for GPU execution. The Isaac Lab path additionally requires a working Isaac Lab and PyTorch installation in its own environment. Follow the official installation instructions for the versions compatible with your CUDA driver.

From the repository root, run the two training entry points in their respective environments:

```bash
python scripts/train_ppo_msis.py --config configs/jax_ppo_msis_350km.yaml
python scripts/train_isaaclab_ppo.py --config configs/isaaclab_ppo_msis_350km.yaml --headless
```

The PhysX path uses its backend's FP32 state buffers. The reported orbit-keeping training used the PyTorch FP64 RK4 path. The files here contain source and configuration only; they do not include test scripts, benchmarks, trained checkpoints, run outputs or the course report.
