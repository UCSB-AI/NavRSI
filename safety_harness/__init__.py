"""Benchmark-independent safety hook optimization."""

# Register orchestration-only modes without changing the evaluation config parser
# fingerprint (and invalidating existing model rollouts).
from .config import MODES
MODES.add("independent_best_of_n")
