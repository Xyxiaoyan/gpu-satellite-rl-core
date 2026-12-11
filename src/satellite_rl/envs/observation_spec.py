"""Shared five-component observation contract; no JAX import on the CPU path."""

OBSERVATION_NAMES = ("a", "e", "delta_a", "delta_e", "m")
OBSERVATION_DIM = len(OBSERVATION_NAMES)
