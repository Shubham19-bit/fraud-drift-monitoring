"""Global seeding so that every run is reproducible from its ``--seed``."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed ``random`` and ``numpy`` and return a fresh ``Generator`` for the seed.

    Library code should prefer the returned generator over the legacy global state.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    return np.random.default_rng(seed)


def lgbm_seed_params(seed: int, num_threads: int = 1) -> dict[str, Any]:
    """LightGBM parameters that pin every internal source of randomness.

    ``num_threads`` defaults to 1 because multi-threaded histogram building can change
    results in the last bits; raise it deliberately for long runs and record it in the config.
    """
    return {
        "seed": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        "data_random_seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": num_threads,
    }
