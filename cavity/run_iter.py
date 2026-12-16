"""
Command-line steps of the agent-in-the-loop BO iterations on the cavity flow (run through simulator/run_cavity.sh).

    run_iter.py init     --state STATE.pkl --n_init 8 --seed 1   Sobol initial points
    run_iter.py suggest  --state STATE.pkl --cands CANDS.pkl --acq qNEI --n 10   prints the candidates
    run_iter.py evaluate --state STATE.pkl --cands CANDS.pkl --idx IDX   evaluates the chosen one (0-based)
    run_iter.py status   --state STATE.pkl   prints the history
"""
import argparse, pickle, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grep_bo_infra import (suggest_candidates, evaluate_and_update,
                           print_candidates, save_state, load_state,
                           init_bo)

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(_HERE, "simulator", "configs", "obstacle_demo.yaml")   # the 9-D problem of the paper

parser = argparse.ArgumentParser()
parser.add_argument("cmd", choices=["init", "suggest", "evaluate", "status"])
parser.add_argument("--state",  default="/tmp/bo_cavity_state.pkl")
parser.add_argument("--cands",  default="/tmp/bo_cavity_cands.pkl")
parser.add_argument("--config", default=DEFAULT_CONFIG,
                    help="Path to the cavity YAML (used by init).")
parser.add_argument("--n",      type=int, default=10)
parser.add_argument("--n_init", type=int, default=5)
parser.add_argument("--seed",   type=int, default=None,
                    help="Sobol seed for 'init' (use same seed as a baseline for fair comparison).")
parser.add_argument("--idx",    type=int, default=0)
parser.add_argument("--acq",    choices=["qNEI"], default="qNEI", help="Acquisition for 'suggest'.")
args = parser.parse_args()


# ── Sobol init ──────────────────────────────────────────────────────
if args.cmd == "init":
    state = init_bo(args.config, args.n_init, seed=args.seed)
    save_state(state, args.state)

# ── BO loop ──────────────────────────────────────────
elif args.cmd == "suggest":
    state = load_state(args.state)
    if state["train_X"].shape[0] == 0:
        print("ERROR: no data points yet. Run 'init' first.")
        sys.exit(1)
    cands = suggest_candidates(state, args.n, acq=args.acq)
    print_candidates(cands, names=state["param_names"])
    with open(args.cands, "wb") as f:
        pickle.dump(cands, f)

elif args.cmd == "evaluate":
    state = load_state(args.state)
    with open(args.cands, "rb") as f:
        cands = pickle.load(f)
    state = evaluate_and_update(state, args.idx, cands)
    save_state(state, args.state)

elif args.cmd == "status":
    state = load_state(args.state)
    n = state["train_X"].shape[0]
    best = float(state["train_Y"].max())
    best_x = state["train_X"][state["train_Y"].argmax()].numpy()
    names = state["param_names"]
    print(f"\nConfig       : {state['config_path']}")
    print(f"Init method  : {state.get('init_method', 'unknown')}")
    print(f"Dim / params : {state['dim']}  ({names})")
    print(f"Data points  : {n}  (init + {state['iteration']} AL iterations)")
    print(f"Best J       : {best:.4f}")
    print("Best cond    : " + "  ".join(f"{n_}={v:+.4f}" for n_, v in zip(names, best_x)))
    if state["history"]:
        header = "  ".join(f"{h:>8}" for h in names)
        print(f"\n  {'It':>3}  {header}  {'J':>9}  {'best':>9}")
        for e in state["history"]:
            c = e["chosen"][0]
            row = "  ".join(f"{v:>+8.4f}" for v in c)
            print(f"  {e['iteration']:>3}  {row}  {e['value']:>+9.4f}  {e['best']:>+9.4f}")
