"""
BO + DNN infrastructure for the Claude-in-the-loop active learning loop.

This script is NOT meant to be run standalone. It exposes functions that
the Claude Code agent calls step-by-step:

  state = init_bo(n_init, seed=42)
      → draws n_init Sobol points, evaluates with DNN, returns initial state

  candidates = suggest_candidates(state, n_candidates)
      → fits GP on current data, returns N candidate conditions (numpy array)

  state = evaluate_and_update(state, chosen_idx, candidates)
      → evaluates candidates[chosen_idx] with DNN, updates BO state

  save_state(state, path)
  state = load_state(path)
"""

import os, warnings
import numpy as np
import pandas as pd
import pickle
import torch
warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR       = os.path.join(PROJECT_DIR, "Pintopin_DNN_model")
DATA_CSV        = os.path.join(PROJECT_DIR, "pintopindata.csv")

# Parameter bounds: [mA, O2_frac_decimal, mm, SLM]
BOUNDS = torch.tensor(
    [[20.000, 0.0000, 2.000, 0.500],
     [70.000, 0.2095, 15.000, 7.000]],
    dtype=torch.float64,
)


# ── DNN surrogate ────────────────────────────────────────────────────────────

def _build_surrogate():
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    model = tf.keras.models.load_model(MODEL_DIR)

    df      = pd.read_csv(DATA_CSV)
    power   = (np.array(df["Vdis"]) * np.array(df["mA"])).reshape(-1, 1)
    prod    = (
        np.sum(np.array(df[["NO", "NO2", "HONO"]]), axis=1).reshape(-1, 1)
        * (np.array(df["slm"]) + np.array(df["diluted"])).reshape(-1, 1)
    )
    outputs = np.concatenate((prod, power), axis=1)
    inputs  = np.array(df[["mA", "O2frac", "mm", "slm"]])

    np.random.seed(42)
    idx = list(range(len(inputs)))
    np.random.shuffle(idx)
    outputs, inputs = outputs[idx], inputs[idx]

    sx = MinMaxScaler().fit(inputs)
    sy = MinMaxScaler().fit(outputs)
    return model, sx, sy


_SURROGATE_CACHE = {}  # avoid reloading every call


def _get_surrogate():
    if not _SURROGATE_CACHE:
        print("  [DNN] Loading Pintopin surrogate model …")
        _SURROGATE_CACHE["m"], _SURROGATE_CACHE["sx"], _SURROGATE_CACHE["sy"] = (
            _build_surrogate()
        )
    return _SURROGATE_CACHE["m"], _SURROGATE_CACHE["sx"], _SURROGATE_CACHE["sy"]


def evaluate_condition(condition: np.ndarray) -> float:
    """
    condition : numpy array shape (1, 4) — [mA, O2_frac_decimal, mm, SLM]
    returns   : energy cost in GJ/tN  (lower = better)
    """
    model, sx, sy = _get_surrogate()
    inp_norm = sx.transform(condition)
    out      = sy.inverse_transform(model.predict(inp_norm, verbose=0)).reshape(-1)
    a = max(float(out[0]), 0.1)   # NOx production rate
    b = max(float(out[1]), 0.1)   # discharge power
    energy_cost = b / a * 60 * 24 * 1e-3 / (14 * 2.5e-6)   # GJ/tN
    return energy_cost


# ── BO helpers ───────────────────────────────────────────────────────────────

def _std_bounds():
    sb = torch.zeros(2, BOUNDS.shape[1], dtype=torch.float64)
    sb[1] = 1.0
    return sb


def init_bo(n_init: int = 5, seed: int = None) -> dict:
    """
    Draw n_init Sobol points, evaluate with DNN, return initial BO state.

    seed : integer seed for the Sobol scramble (makes init reproducible).
           If None, a random seed is used — each run starts from different points.
           Use the same seed as the baseline Sobol-only run to ensure fair comparison.
    """
    from botorch.utils.sampling import draw_sobol_samples
    from botorch.utils.transforms import unnormalize

    print(f"[BO] Sobol initialisation with {n_init} points (seed={seed}) …")
    sb = _std_bounds()
    kwargs = {"seed": seed} if seed is not None else {}
    init_x_norm = draw_sobol_samples(bounds=sb, n=n_init, q=1, **kwargs).squeeze(1)
    init_x      = unnormalize(init_x_norm, BOUNDS)

    energies = []
    for x in init_x:
        e = evaluate_condition(x.reshape(1, -1).numpy())
        print(f"  init: {_fmt(x.numpy())} → {e:.1f} GJ/tN")
        energies.append(e)

    train_X = init_x
    train_Y = -torch.tensor(energies, dtype=torch.float64).unsqueeze(-1)

    return {
        "train_X":    train_X,       # shape (N, 4)
        "train_Y":    train_Y,       # shape (N, 1), negated (maximisation)
        "history":    [],            # list of per-iteration dicts
        "iteration":  0,
        "init_method": f"sobol(seed={seed})",
    }


def suggest_candidates(state: dict, n_candidates: int = 10) -> np.ndarray:
    """
    Fit GP on current state, optimise qNEI, return n_candidates conditions.
    Returns numpy array shape (n_candidates, 4) in original parameter space.
    """
    from botorch.models.gp_regression import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.utils.transforms import normalize, unnormalize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
    from botorch.optim.optimize import optimize_acqf
    from botorch.fit import fit_gpytorch_model
    from botorch.sampling import SobolQMCNormalSampler

    train_X, train_Y = state["train_X"], state["train_Y"]
    sb = _std_bounds()

    # Fit GP
    model = SingleTaskGP(
        train_X=normalize(train_X, BOUNDS),
        train_Y=train_Y,
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_model(mll)

    # qNEI with batch size = n_candidates
    sampler = SobolQMCNormalSampler(256)
    acqf    = qNoisyExpectedImprovement(
        model=model, X_baseline=normalize(train_X, BOUNDS), sampler=sampler
    )

    cands_norm, _ = optimize_acqf(
        acq_function=acqf,
        bounds=sb,
        q=n_candidates,
        num_restarts=64,
        raw_samples=256,
    )
    return unnormalize(cands_norm.detach(), BOUNDS).numpy()   # (N, 4)


def evaluate_and_update(state: dict, chosen_idx: int, candidates: np.ndarray) -> dict:
    """
    Evaluate candidates[chosen_idx] with DNN, update BO state, return new state.
    """
    chosen    = candidates[chosen_idx:chosen_idx + 1]   # (1, 4)
    energy    = evaluate_condition(chosen)

    new_x = torch.tensor(chosen, dtype=torch.float64)
    new_y = torch.tensor([[-energy]], dtype=torch.float64)

    state["train_X"]  = torch.cat([state["train_X"], new_x])
    state["train_Y"]  = torch.cat([state["train_Y"], new_y])
    state["iteration"] += 1
    state["history"].append({
        "iteration":  state["iteration"],
        "candidates": candidates,
        "chosen_idx": chosen_idx,
        "chosen":     chosen,
        "energy":     energy,
        "best":       float(-state["train_Y"].max()),
    })

    best = float(-state["train_Y"].max())
    print(f"  [Eval] {_fmt(chosen[0])}  energy={energy:.1f} GJ/tN  "
          f"best={best:.1f} GJ/tN")
    return state


def _fmt(x) -> str:
    """Pretty-print a condition array."""
    return (f"I={x[0]:.1f}mA  O2={x[1]*100:.2f}%  "
            f"gap={x[2]:.2f}mm  flow={x[3]:.2f}SLM")


def print_candidates(candidates: np.ndarray):
    """Print numbered candidate list for easy reading."""
    print(f"\n  {'#':>2}  {'Current':>10}  {'O2%':>8}  {'Gap(mm)':>9}  {'Flow(SLM)':>10}")
    print("  " + "-"*45)
    for i, c in enumerate(candidates):
        print(f"  {i+1:>2}  {c[0]:>10.2f}  {c[1]*100:>8.3f}  {c[2]:>9.3f}  {c[3]:>10.3f}")


def save_state(state: dict, path: str):
    with open(path, "wb") as f:
        pickle.dump(state, f)
    print(f"  [Save] → {path}")


def load_state(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
