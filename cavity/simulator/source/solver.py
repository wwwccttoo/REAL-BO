"""Steady incompressible Navier-Stokes on the deformed cavity. Taylor-Hood P2/P1 + Newton."""
from __future__ import annotations

from time import perf_counter
from typing import Sequence, Tuple

import numpy as np
from dolfin import (
    Constant, DirichletBC, FiniteElement, Function, FunctionSpace, LogLevel,
    MixedElement, NonlinearVariationalProblem, NonlinearVariationalSolver,
    SpatialCoordinate, TestFunctions, VectorElement, assemble, derivative,
    div, dx, grad, inner, set_log_level, split, sqrt, sym,
)
from ufl import tanh

from .boundary import Bottom, BottomLeftCorner, Sides, Top
from .fluid import Fluid, Newtonian
from .geometry import CavityParams, build_cavity_mesh
from .solution import Solution

set_log_level(LogLevel.WARNING)


# **** Mixed function space ****

def _build_mixed_space(mesh):
    return FunctionSpace(mesh, MixedElement([
        VectorElement("CG", mesh.ufl_cell(), 2),
        FiniteElement("CG", mesh.ufl_cell(), 1),
    ]))


# **** Solve ****

def solve_cavity(
    params: CavityParams,
    Re: float = 100.0,
    n: int = 100,
    Lambda: float = 0.0,
    *,
    fluid: "Fluid | None" = None,
    w_init: "np.ndarray | Solution | None" = None,
    constant_volume: bool = True,
    obstacle_radius: float = 0.0,
    obstacles: "Sequence[Tuple[float, float, float]] | None" = None,
    obstacle_sigma: float = 1000.0,
) -> Solution:
    """Monolithic Newton solve; returns a Solution snapshot.

    Obstacles are immersed via Brinkman-style volumetric drag `sigma * chi(x) * u`
    added to the momentum equation. Each disc contributes one term; `chi` is a
    smooth signed-distance indicator with a mesh-scale transition band so
    quadrature actually resolves it. Mesh topology is unchanged — discs are
    immersed, not meshed around — so the warm-start pool keeps working.

    Two equivalent ways to specify discs:
      - `obstacle_radius > 0` (scalar) — one disc at the cavity midline point
        (`params.midline_point(h)`, eta=0.5).
      - `obstacles=[(x, y, r), ...]`  — explicit Cartesian centres + radii in
        cavity coordinates. Use this form when you want the discs to form a
        straight vertical stack (shared x) even though the walls curve.
    Only one form may be used per call.

    Wall-collision feasibility is not enforced here; use
    `terms.make_obstacle_wall_penalty` to fold it into a BO objective.
    """
    if obstacles is not None and obstacle_radius > 0.0:
        raise ValueError("specify either `obstacle_radius` or `obstacles`, not both")
    if obstacles is None:
        if obstacle_radius > 0.0:
            h_default = (params.height_for_unit_area() if constant_volume else 1.0)
            x0, y0    = params.midline_point(h=h_default, eta=0.5)
            obstacles = ((x0, y0, obstacle_radius),)
        else:
            obstacles = ()
    obstacles = tuple(
        (float(x), float(y), float(r)) for x, y, r in obstacles if float(r) > 0.0
    )
    if fluid is None:
        fluid = Newtonian(Re=Re)

    t0 = perf_counter()
    mesh = build_cavity_mesh(params, n=n, constant_volume=constant_volume)
    W = _build_mixed_space(mesh)

    w = Function(W)
    if w_init is not None:
        init = w_init.dof_vector if isinstance(w_init, Solution) else np.asarray(w_init)
        if init.shape[0] != w.vector().size():
            raise ValueError(
                f"warm-start size {init.shape[0]} != current DOFs {w.vector().size()}"
            )
        w.vector().set_local(init)
        w.vector().apply("insert")

    u, p = split(w)
    v, q = TestFunctions(W)

    y_max = float(mesh.coordinates()[:, 1].max())
    bcs = [
        DirichletBC(W.sub(0), Constant((0.0, 0.0)),    Sides(y_max)),
        DirichletBC(W.sub(0), Constant((Lambda, 0.0)), Bottom()),
        DirichletBC(W.sub(0), Constant((1.0, 0.0)),    Top(y_max)),
        DirichletBC(W.sub(1), Constant(0.0), BottomLeftCorner(), "pointwise"),
    ]

    eta = fluid.viscosity(u)
    # FFC auto-picks ~144 quad pts/cell for eta = gd^(n-1); degree 4 is plenty for P2/P1.
    dx_q = dx(metadata={"quadrature_degree": 4})
    F = (
        inner(grad(u) * u, v) * dx_q
        + 2.0 * eta * inner(sym(grad(u)), sym(grad(v))) * dx_q
        - div(v) * p * dx_q
        - q * div(u) * dx_q
    )
    if obstacles:
        X      = SpatialCoordinate(mesh)
        # Transition band: a few mesh cells, not sub-element. The old eps=(0.02r)^2
        # form scaled with distance squared and ended up far below cell size, so
        # quadrature couldn't resolve chi and flow leaked through the disc.
        cell_h = 1.0 / max(n, 1)
        for x_c, y_c, r_c in obstacles:
            trans = Constant(max(0.5 * cell_h, 0.05 * r_c))
            dist  = sqrt((X[0] - Constant(x_c)) ** 2
                         + (X[1] - Constant(y_c)) ** 2 + Constant(1e-12))
            chi   = Constant(0.5) * (Constant(1.0)
                         - tanh((dist - Constant(r_c)) / trans))
            F += Constant(obstacle_sigma) * chi * inner(u, v) * dx_q
    problem = NonlinearVariationalProblem(F, w, bcs, derivative(F, w))
    solver = NonlinearVariationalSolver(problem)
    nps = solver.parameters["newton_solver"]
    nps["maximum_iterations"] = 100
    nps["relative_tolerance"] = 1e-8
    nps["absolute_tolerance"] = 1e-9
    n_iter, _ = solver.solve()

    u_sol, _ = w.split(deepcopy=True)
    S = sym(grad(u_sol))
    area = float(assemble(Constant(1.0) * dx(domain=mesh)))
    D    = float(assemble(2.0 * inner(S, S) * dx))

    return Solution(
        params          = params,
        n               = n,
        Re              = Re,
        Lambda          = float(Lambda),
        constant_volume = constant_volume,
        dof_vector      = w.vector().get_local().copy(),
        dissipation     = D,
        area            = area,
        newton_iters    = int(n_iter),
        solve_time      = perf_counter() - t0,
        obstacles       = obstacles,
    )


# **** Square-cavity baseline (warm-start seed) ****

def baseline_solution(
    Re: float = 100.0,
    n: int = 100,
    Lambda: float = 0.0,
    *,
    fluid: "Fluid | None" = None,
    constant_volume: bool = True,
) -> Solution:
    return solve_cavity(
        CavityParams(0.0, 0.0, 0.0, 0.0),
        Re=Re, n=n, Lambda=Lambda,
        fluid=fluid, constant_volume=constant_volume,
    )


# **** Rebuild FEniCS Functions from a stored Solution ****

def reconstruct(sol: Solution):
    """Return (u, p, mesh) from a Solution's dof_vector. Used by Plotter and tests."""
    mesh = build_cavity_mesh(sol.params, n=sol.n, constant_volume=sol.constant_volume)
    W = _build_mixed_space(mesh)
    w = Function(W)
    w.vector().set_local(sol.dof_vector)
    w.vector().apply("insert")
    u, p = w.split(deepcopy=True)
    return u, p, mesh
