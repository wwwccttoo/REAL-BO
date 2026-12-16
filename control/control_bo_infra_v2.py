"""
BO infrastructure v2 for dual PI controller tuning of APPJ plasma jet.
4D: [Kp1, tau_i1, Kp2, tau_i2]
"""

import os, warnings, pickle
import numpy as np
import torch
warnings.filterwarnings("ignore")

from appj_oracle_v2 import simulate, evaluate, PARAM_BOUNDS, PARAM_NAMES, DT

BOUNDS = torch.tensor(PARAM_BOUNDS, dtype=torch.float64).T


def _std_bounds():
    return torch.stack([torch.zeros(4, dtype=torch.float64),
                        torch.ones(4, dtype=torch.float64)])


def init_bo(n_init=5, seed=42):
    from botorch.utils.sampling import draw_sobol_samples
    torch.manual_seed(seed)
    sobol = draw_sobol_samples(bounds=BOUNDS, n=n_init, q=1).squeeze(1)

    train_X = sobol.double()
    train_Y = torch.zeros(n_init, 1, dtype=torch.float64)

    for i in range(n_init):
        params = train_X[i].numpy()
        obj = evaluate(params, seed=seed + i)
        train_Y[i] = -obj

    state = {
        "train_X": train_X, "train_Y": train_Y,
        "history": [], "iteration": 0,
        "init_method": f"sobol(seed={seed})",
    }

    best_idx = train_Y.argmax()
    print(f"  [Init] {n_init} Sobol points (seed={seed}), best obj: {-train_Y[best_idx].item():.4f}")
    return state


def suggest_candidates(state, n_candidates=10, acq="qNEI"):
    from botorch.models.gp_regression import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.utils.transforms import normalize, unnormalize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.acquisition.monte_carlo import qNoisyExpectedImprovement
    from botorch.optim.optimize import optimize_acqf
    from botorch.fit import fit_gpytorch_model
    from botorch.sampling import SobolQMCNormalSampler

    X, Y = state["train_X"].double(), state["train_Y"].double()
    sb = _std_bounds()

    model = SingleTaskGP(
        train_X=normalize(X, BOUNDS), train_Y=Y,
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_model(mll)

    sampler = SobolQMCNormalSampler(256)
    acqf = qNoisyExpectedImprovement(
        model=model, X_baseline=normalize(X, BOUNDS), sampler=sampler,
    )

    cands_norm, _ = optimize_acqf(
        acq_function=acqf, bounds=sb,
        q=n_candidates, num_restarts=64, raw_samples=256,
    )
    return unnormalize(cands_norm.detach(), BOUNDS).numpy()


def evaluate_and_update(state, chosen_idx, candidates):
    chosen = candidates[chosen_idx:chosen_idx+1]
    params = chosen[0]
    seed = 42 + state["iteration"]
    obj = evaluate(params, seed=seed)

    new_x = torch.tensor(chosen, dtype=torch.float64)
    new_y = torch.tensor([[-obj]], dtype=torch.float64)

    state["train_X"] = torch.cat([state["train_X"], new_x])
    state["train_Y"] = torch.cat([state["train_Y"], new_y])
    state["iteration"] += 1

    best_idx = state["train_Y"].argmax()
    best_obj = -state["train_Y"][best_idx].item()

    state["history"].append({
        "iteration": state["iteration"],
        "candidates": candidates, "chosen_idx": chosen_idx,
        "chosen": chosen, "objective": obj, "best": best_obj,
    })

    print(f"  [Eval] " + ", ".join(f"{n}={v:.3e}" for n, v in zip(PARAM_NAMES, params)))
    print(f"         obj={obj:.4f}  best_so_far={best_obj:.4f}")
    return state


def print_candidates(candidates):
    print(f"\n  {'#':>3}  {'Kp1':>10}  {'tau_i1':>10}  {'Kp2':>10}  {'tau_i2':>10}")
    print("  " + "-" * 48)
    for i, c in enumerate(candidates):
        print(f"  {i+1:>3}  {c[0]:>10.4e}  {c[1]:>10.2f}  {c[2]:>10.4e}  {c[3]:>10.2f}")


def save_state(state, path):
    with open(path, "wb") as f:
        pickle.dump(state, f)
    print(f"  [Save] → {path}")


def load_state(path):
    with open(path, "rb") as f:
        return pickle.load(f)
