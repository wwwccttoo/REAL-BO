"""Rejection sampling for cavity wall coefficients and full design vectors."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

import numpy as np

from .geometry import CavityParams

if TYPE_CHECKING:
    from .oracle import CavityOracle


DEFAULT_WALL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "a1": (-0.7, 0.7),
    "a2": (-0.5, 0.5),
    "a3": (-0.9, 0.9),
    "a4": (-0.6, 0.6),
}


# **** Geometry filter ****

def is_geometry_valid(
    params: CavityParams,
    min_gap: float = 0.05,
    max_excursion: float = 0.55,
    n_check: int = 120,
) -> bool:
    """Walls stay >= min_gap apart and within max_excursion of the unit interval."""
    eta = np.linspace(0.0, 1.0, n_check)
    xL = np.fromiter((params.x_left(float(e))  for e in eta), dtype=float)
    xR = np.fromiter((params.x_right(float(e)) for e in eta), dtype=float)
    if np.any(xR - xL < min_gap):
        return False
    if xL.min() < -max_excursion or xR.max() > 1.0 + max_excursion:
        return False
    return True


# **** Wall-coefficient sampler ****

def _sample_free_coefs(rng: np.random.Generator, bounds, wall_degree: int):
    return tuple(float(rng.uniform(*bounds[f"a{i+1}"])) for i in range(wall_degree - 1))


def sample_valid_params(
    rng: np.random.Generator,
    *,
    wall_degree: int = 5,
    bounds: "Dict[str, Tuple[float, float]] | None" = None,
    max_tries: int = 200,
) -> CavityParams:
    """Rejection-sample a CavityParams whose geometry passes is_geometry_valid."""
    bounds = bounds or DEFAULT_WALL_BOUNDS
    for _ in range(max_tries):
        a_L = _sample_free_coefs(rng, bounds, wall_degree)
        a_R = _sample_free_coefs(rng, bounds, wall_degree)
        p = CavityParams.from_coefs(a_L=a_L, a_R=a_R)
        if is_geometry_valid(p):
            return p
    raise RuntimeError(f"no valid geometry in {max_tries} tries")


# **** Full design vector ****

def sample_design_vector(
    oracle: "CavityOracle",
    rng: np.random.Generator,
    *,
    max_tries: int = 200,
) -> np.ndarray:
    """Uniformly sample q in oracle.bounds, then reject geometries that fail the gap check.

    Uses the oracle's own ``_unpack`` so fixed wall coefficients are filled in
    from the spec — the validity check sees the full geometry the solver would
    actually produce.
    """
    if oracle.dim == 0:
        return np.empty(0, dtype=float)
    bounds = oracle.bounds
    for _ in range(max_tries):
        q = rng.uniform(bounds[:, 0], bounds[:, 1])
        params, _, _, _ = oracle._unpack(q)
        if is_geometry_valid(params):
            return q
    raise RuntimeError(f"no valid geometry in {max_tries} tries")
