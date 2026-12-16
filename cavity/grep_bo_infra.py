"""
BO + CavityOracle infrastructure for the Claude-in-the-loop active learning loop.

Forked from ../sobo/grep_bo_infra.py. The plasma DNN surrogate is replaced by
CavityOracle (external editable install from ../../Double-Lid-Cavity). The
BO machinery (Sobol init, SingleTaskGP, qNEI, optimize_acqf) is unchanged.

The design-vector layout and dimensionality come from a cavity YAML config:

  state = init_bo(config_path, n_init, seed=42)
  candidates = suggest_candidates(state, n_candidates)
  state = evaluate_and_update(state, chosen_idx, candidates)
  save_state(state, path); state = load_state(path)
"""

import os, warnings
import numpy as np
import pickle
import torch
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.transforms import normalize, unnormalize
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim.optimize import optimize_acqf
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood

# FEniCS + PyTorch ship duplicate OpenMP runtimes on macOS; the cavity repo
# already sets this in its own bo_loop.py for the same reason.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")


# ── Oracle cache: one CavityOracle per absolute config path ─────────────────

_ORACLE_CACHE: dict = {}

# Patch dijitso to use conda's clang++ instead of system g++-11
try:
    import dijitso.params as _djp
    _djp_orig = _djp.default_params
    def _djp_patched():
        d = _djp_orig()
        import shutil
        conda_cxx = shutil.which('x86_64-apple-darwin13.4.0-clang++')
        if conda_cxx:
            d['build']['cxx'] = conda_cxx
        elif shutil.which('clang++'):
            d['build']['cxx'] = shutil.which('clang++')
        return d
    _djp.default_params = _djp_patched
except ImportError:
    pass


def _get_oracle(config_path: str):
    from source.oracle import CavityOracle  # lazy: avoids import cost when unused
    key = os.path.abspath(config_path)
    if key not in _ORACLE_CACHE:
        print(f"  [Oracle] Loading CavityOracle from {key} …")
        oracle = CavityOracle.from_yaml(key)
        # Obstacle-demo auto-wiring: the YAML alone doesn't inject the 2-disc
        # stack or the sidewall penalty; obstacle_setup.py does. Auto-detect
        # by basename — no CLI plumbing needed.
        if os.path.basename(key) == "obstacle_demo.yaml":
            from obstacle_setup import patch_oracle_for_obstacles
            oracle = patch_oracle_for_obstacles(oracle)
            print(f"  [Oracle] Applied obstacle_demo patches (2-disc stack + sidewall penalty)")
        # Seed the warm-start pool with a baseline (square cavity) solution
        # so the first Newton solve doesn't start from zero.
        if len(oracle.interpolator) == 0:
            import numpy as np
            from source.solver import baseline_solution
            print(f"  [Oracle] Seeding warm-start pool with baseline solve …", flush=True)
            import time as _t; _t0 = _t.time()
            _Lambda_val = oracle._Lambda_spec.value if not oracle._Lambda_spec.tunable else -1.0
            _Re_val = oracle._Re_spec.value if not oracle._Re_spec.tunable else 10.0
            base_sol = baseline_solution(
                Re=_Re_val, n=oracle.n_mesh, Lambda=_Lambda_val,
                constant_volume=oracle.constant_volume,
            )
            q_base = np.zeros(oracle.dim)
            if oracle._Lambda_spec.tunable:
                q_base[-1] = _Lambda_val
            oracle.interpolator.add(q_base, base_sol.dof_vector,
                                    Re=_Re_val, Lambda=_Lambda_val, D=base_sol.dissipation)
            print(f"  [Oracle] Warm-start seeded in {_t.time()-_t0:.1f}s (D={base_sol.dissipation:.2f})", flush=True)
        _ORACLE_CACHE[key] = oracle
    return _ORACLE_CACHE[key]


def _bounds_tensor(oracle) -> torch.Tensor:
    """oracle.bounds is shape (dim, 2); BoTorch expects (2, dim)."""
    return torch.tensor(oracle.bounds.T, dtype=torch.float64)


def evaluate_condition(q, config_path: str) -> float:
    """Evaluate a single design vector q; returns the oracle's scalar J
    (already max-signed, so higher is better)."""
    oracle = _get_oracle(config_path)
    q = np.asarray(q, dtype=float).reshape(-1)
    return oracle.evaluate(q)


# ── BO helpers ───────────────────────────────────────────────────────────────

def _std_bounds(dim: int) -> torch.Tensor:
    sb = torch.zeros(2, dim, dtype=torch.float64)
    sb[1] = 1.0
    return sb


def init_bo(config_path: str, n_init: int = 5, seed: int = None) -> dict:
    """Draw n_init Sobol points, evaluate with CavityOracle, return state."""
    from botorch.utils.sampling import draw_sobol_samples
    from botorch.utils.transforms import unnormalize

    oracle = _get_oracle(config_path)
    dim    = oracle.dim
    bounds = _bounds_tensor(oracle)
    names  = oracle.param_names

    print(f"[BO] Sobol init: {n_init} points in {dim}-D (seed={seed}) …")
    sb = _std_bounds(dim)
    kwargs = {"seed": seed} if seed is not None else {}
    init_x_norm = draw_sobol_samples(bounds=sb, n=n_init, q=1, **kwargs).squeeze(1)
    init_x      = unnormalize(init_x_norm, bounds)

    values = []
    for x in init_x:
        v = oracle.evaluate(x.numpy())
        print(f"  init: {_fmt(x.numpy(), names)} → J={v:.4f}")
        values.append(v)

    return {
        "config_path": os.path.abspath(config_path),
        "param_names": names,
        "dim":         dim,
        "train_X":     init_x,
        "train_Y":     torch.tensor(values, dtype=torch.float64).unsqueeze(-1),
        "history":     [],
        "iteration":   0,
        "init_method": f"sobol(seed={seed})",
    }


def suggest_candidates(state: dict, n_candidates: int = 10, *,
                       acq: str = "qNEI",
                       num_restarts: int = 64,
                       raw_samples: int = 256) -> np.ndarray:
    """Fit GP on current state, optimise the acquisition, return n_candidates design vectors.

    acq: 'qNEI', qNoisyExpectedImprovement with 256 quasi-Monte Carlo samples.
    """
    from botorch.models.gp_regression import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.utils.transforms import normalize, unnormalize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.optim.optimize import optimize_acqf
    from botorch.fit import fit_gpytorch_mll

    oracle = _get_oracle(state["config_path"])
    bounds = _bounds_tensor(oracle)
    dim    = state["dim"]

    train_X, train_Y = state["train_X"], state["train_Y"]
    sb = _std_bounds(dim)

    model = SingleTaskGP(
        train_X=normalize(train_X, bounds),
        train_Y=train_Y,
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)

    if acq == "qNEI":
        from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
        from botorch.sampling import SobolQMCNormalSampler
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([256]))
        acqf = qNoisyExpectedImprovement(
            model=model, X_baseline=normalize(train_X, bounds), sampler=sampler,
        )
    else:
        raise ValueError(f"acq must be 'qNEI', got {acq!r}")

    cands_norm, _ = optimize_acqf(
        acq_function=acqf,
        bounds=sb,
        q=n_candidates,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
    )
    return unnormalize(cands_norm.detach(), bounds).numpy()


def evaluate_and_update(state: dict, chosen_idx: int, candidates: np.ndarray) -> dict:
    """Evaluate candidates[chosen_idx] with CavityOracle, append to state."""
    oracle = _get_oracle(state["config_path"])
    chosen = candidates[chosen_idx:chosen_idx + 1]
    value  = oracle.evaluate(chosen.reshape(-1))

    new_x = torch.tensor(chosen, dtype=torch.float64)
    new_y = torch.tensor([[value]], dtype=torch.float64)

    state["train_X"]    = torch.cat([state["train_X"], new_x])
    state["train_Y"]    = torch.cat([state["train_Y"], new_y])
    state["iteration"] += 1
    state["history"].append({
        "iteration":  state["iteration"],
        "candidates": candidates,
        "chosen_idx": chosen_idx,
        "chosen":     chosen,
        "value":      value,
        "best":       float(state["train_Y"].max()),
    })

    best = float(state["train_Y"].max())
    print(f"  [Eval] {_fmt(chosen[0], state['param_names'])}  "
          f"J={value:.4f}  best={best:.4f}")
    return state


def _fmt(q, names) -> str:
    q = np.asarray(q, dtype=float).reshape(-1)
    return "  ".join(f"{n}={v:+.3f}" for n, v in zip(names, q))


def print_candidates(candidates: np.ndarray, names=None):
    n_cands, dim = candidates.shape
    if names is None:
        names = [f"q{i+1}" for i in range(dim)]
    header = "  ".join(f"{h:>9}" for h in names)
    print(f"\n  {'#':>2}  {header}")
    print("  " + "-" * (4 + 11 * dim))
    for i, c in enumerate(candidates):
        row = "  ".join(f"{v:>+9.4f}" for v in c)
        print(f"  {i+1:>2}  {row}")


def save_state(state: dict, path: str):
    import shutil
    # Backup before overwriting to prevent data loss on crashes
    if os.path.exists(path):
        shutil.copy2(path, path + ".bak")
    with open(path, "wb") as f:
        pickle.dump(state, f)
    print(f"  [Save] → {path}")


def load_state(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
