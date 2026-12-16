"""
obstacle_setup.py — apply the obstacle-demo patches to a CavityOracle.

Mirrors `../../Double-Lid-Cavity/BayesianOptimization/bo_demo_obstacle.ipynb`:

  1. Monkey-patch `oracle.solve` to inject a fixed 2-disc vertical stack
     (r=0.12 at y/h ∈ {0.11, 0.89}, sigma=1e6 → near-solid obstruction).
  2. Replace `oracle.objective` with D − gap_penalty − sidewall_penalty.
     The sidewall penalty hinges on disc-to-side-wall clearance only
     (include_lids=False), since the discs are *supposed* to sit in the
     lid-shear bands.
  3. Interpolator untouched (pool is empty at load time, bounds unchanged).

The 9-D design vector (a1L..a4L, a1R..a4R, Lambda) stays — obstacles are a
flow-problem fixture, not a BO knob.

Auto-wired by `grep_bo_infra._get_oracle()` when the config basename is
`obstacle_demo.yaml`. For other configs (reduced_dim/default/lambda_variable)
the patches do not apply and the oracle behaves as usual.
"""
from __future__ import annotations


# Obstacle stack geometry (matches the notebook)
R_DISC = 0.12
Y_LOW  = 0.11
Y_HIGH = 0.89
SIGMA  = 1.0e6

# Sidewall-proximity penalty (discs vs curved L/R walls only)
D_SAFE_SIDE = 0.2
ALPHA_SIDE  = 5.0e3


def patch_oracle_for_obstacles(oracle):
    """Apply the obstacle-demo patches in place; return the oracle."""
    import source as cb

    def disc_stack(params):
        return cb.vertical_disc_stack(
            params, y_fracs=[Y_LOW, Y_HIGH], r=R_DISC,
            constant_volume=oracle.constant_volume,
        )

    def _solve_with_stack(q):
        params, Re, Lambda, _ = oracle._unpack(q)
        fluid = oracle._fluid if oracle._fluid is not None else cb.Newtonian(Re=Re)
        sol = cb.solve_cavity(
            params, Re=Re, n=oracle.n_mesh, Lambda=Lambda,
            fluid=fluid, w_init=oracle.interpolator.lookup(q),
            constant_volume=oracle.constant_volume,
            obstacles=disc_stack(params), obstacle_sigma=SIGMA,
        )
        oracle.interpolator.add(
            q, sol.dof_vector,
            n=oracle.n_mesh, constant_volume=oracle.constant_volume,
        )
        return sol

    oracle.solve = _solve_with_stack

    oracle.objective = cb.Objective(
        terms=[
            cb.Term(fn=cb.terms.dissipation,                                  weight=+1.0, name="D"),
            cb.Term(fn=cb.terms.make_gap_penalty(d_star=0.4, alpha=250.0),    weight=-1.0, name="gap"),
            cb.Term(fn=cb.terms.make_obstacle_wall_penalty(
                        d_safe=D_SAFE_SIDE, alpha=ALPHA_SIDE, include_lids=False),
                                                                              weight=-1.0, name="sidewall"),
        ],
        goal="max",
    )
    return oracle
