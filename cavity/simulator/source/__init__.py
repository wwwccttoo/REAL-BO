"""Cavity BO: curved-wall lid-driven cavity benchmark for Bayesian optimisation."""
from __future__ import annotations

from .fluid import Fluid, Newtonian, PowerLaw
from .geometry import CavityParams, build_cavity_mesh, vertical_disc_stack
from .interpolator import Interpolator
from .objective import Objective, Term
from . import terms
from .config import ValueSpec
from .oracle import CavityOracle
from .plotter import PlotStyle, Plotter, preview_mesh, preview_shape
from .sampling import (
    DEFAULT_WALL_BOUNDS,
    is_geometry_valid,
    sample_design_vector,
    sample_valid_params,
)
from .solution import Solution
from .solver import baseline_solution, reconstruct, solve_cavity
