"""Scalar functionals on a Solution — building blocks for Objective."""
from __future__ import annotations

from typing import Callable

from .solution import Solution

TermFn = Callable[[Solution], float]


# **** Zero-cost (read from Solution directly) ****

def dissipation(sol: Solution) -> float:
    return sol.dissipation


def make_gap_penalty(d_star: float = 0.4, alpha: float = 250.0) -> TermFn:
    """Hinge-quadratic penalty on the narrowest wall-to-wall distance."""
    def _fn(sol: Solution) -> float:
        return sol.params.gap_penalty(d_star, alpha)
    _fn.__name__ = f"gap_penalty(d_star={d_star}, alpha={alpha})"
    return _fn


def make_obstacle_wall_penalty(
    d_safe: float = 0.0, alpha: float = 250.0, *, include_lids: bool = True,
) -> TermFn:
    """Hinge-quadratic penalty on obstacle-wall proximity; sums over all discs.

    Reads Cartesian (x, y, radius) triples from `sol.obstacles`; returns 0 when empty.
    Set `include_lids=False` to penalise only side-wall proximity (useful when
    discs are anchored to the lid-shear band on purpose and you want BO to keep
    them off the curved left/right walls)."""
    def _fn(sol: Solution) -> float:
        obstacles = getattr(sol, "obstacles", ())
        if not obstacles:
            return 0.0
        h = sol.params.height_for_unit_area() if sol.constant_volume else 1.0
        total = 0.0
        for x_c, y_c, r_c in obstacles:
            total += sol.params.obstacle_wall_penalty(
                r_c, d_safe=d_safe, alpha=alpha, h=h, centre=(x_c, y_c),
                include_lids=include_lids,
            )
        return total
    lid_tag = "all" if include_lids else "sidewalls"
    _fn.__name__ = f"obstacle_wall_penalty[{lid_tag}](d_safe={d_safe}, alpha={alpha})"
    return _fn


# **** Field functionals (each call reconstructs ~50 ms) ****

def mean_strain_rate(sol: Solution) -> float:
    """<gamma_dot> over the cavity area."""
    from dolfin import Constant, assemble, dx, grad, inner, sqrt, sym
    from .solver import reconstruct
    u, _, mesh = reconstruct(sol)
    gd = sqrt(2.0 * inner(sym(grad(u)), sym(grad(u))))
    total = float(assemble(gd * dx(mesh)))
    area  = float(assemble(Constant(1.0) * dx(mesh)))
    return total / area


def mean_speed(sol: Solution) -> float:
    from dolfin import Constant, assemble, dx, inner, sqrt
    from .solver import reconstruct
    u, _, mesh = reconstruct(sol)
    total = float(assemble(sqrt(inner(u, u)) * dx(mesh)))
    area  = float(assemble(Constant(1.0) * dx(mesh)))
    return total / area


def peak_speed(sol: Solution) -> float:
    """Vertex-value sup |u|; cheap approximation to the FE essential supremum."""
    from dolfin import FiniteElement, FunctionSpace, inner, project, sqrt
    from .solver import reconstruct
    u, _, mesh = reconstruct(sol)
    V = FunctionSpace(mesh, FiniteElement("CG", mesh.ufl_cell(), 1))
    speed = project(sqrt(inner(u, u)), V)
    return float(speed.vector().get_local().max())
