"""Converged-solve snapshot: pure data, no FEniCS objects."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from .geometry import CavityParams


@dataclass(frozen=True, eq=False)  # numpy arrays break structural __eq__
class Solution:
    """Everything needed to warm-start, score, or plot a solve."""
    params:          CavityParams
    n:               int
    Re:              float
    Lambda:          float
    constant_volume: bool          # fingerprints the mesh build for reconstruct()
    dof_vector:      np.ndarray
    dissipation:     float
    area:            float
    newton_iters:    int
    solve_time:      float
    obstacles:       Tuple[Tuple[float, float, float], ...] = field(default_factory=tuple)  # (x, y, radius) triples
