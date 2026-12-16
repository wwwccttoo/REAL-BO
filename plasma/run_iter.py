"""
Command-line steps of the agent-in-the-loop BO iterations.

    python run_iter.py init     --state STATE.pkl --n_init 5 --seed 1   Sobol initial points
    python run_iter.py suggest  --state STATE.pkl --cands CANDS.pkl --n 10   prints the candidates
    python run_iter.py evaluate --state STATE.pkl --cands CANDS.pkl --idx IDX   evaluates the chosen one (0-based)
    python run_iter.py status   --state STATE.pkl   prints the history
"""
import argparse, pickle, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grep_bo_infra import (suggest_candidates, evaluate_and_update,
                            print_candidates, save_state, load_state,
                            init_bo)

parser = argparse.ArgumentParser()
parser.add_argument("cmd", choices=["init", "suggest", "evaluate", "status"])
parser.add_argument("--state",  default="/tmp/bo_loop_state.pkl")
parser.add_argument("--cands",  default="/tmp/bo_loop_cands.pkl")
parser.add_argument("--n",      type=int,   default=10)
parser.add_argument("--n_init", type=int,   default=5)
parser.add_argument("--seed",   type=int,   default=None,
                    help="Sobol seed for 'init' (use same seed as baseline for fair comparison)")
parser.add_argument("--idx",    type=int,   default=0)
args = parser.parse_args()

# ── Sobol init ──────────────────────────────────────────────────────
if args.cmd == "init":
    state = init_bo(args.n_init, seed=args.seed)
    save_state(state, args.state)

# ── BO loop ──────────────────────────────────────────
elif args.cmd == "suggest":
    state = load_state(args.state)
    if state["train_X"].shape[0] == 0:
        print("ERROR: no data points yet. Run 'init' first.")
        sys.exit(1)
    cands = suggest_candidates(state, args.n)
    print_candidates(cands)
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
    import numpy as np
    n = state["train_X"].shape[0]
    best = float(-state["train_Y"].max())
    best_x = state["train_X"][state["train_Y"].argmax()].numpy()
    print(f"\nInit method  : {state.get('init_method', 'unknown')}")
    print(f"Data points  : {n}  (init + {state['iteration']} AL iterations)")
    print(f"Best energy  : {best:.2f} GJ/tN")
    print(f"Best cond    : I={best_x[0]:.1f}mA  O2={best_x[1]*100:.2f}%  "
          f"gap={best_x[2]:.2f}mm  flow={best_x[3]:.2f}SLM")
    if state["history"]:
        print(f"\n  {'It':>3}  {'I(mA)':>6}  {'O2%':>7}  {'gap':>6}  "
              f"{'flow':>6}  {'energy':>9}  {'best':>9}")
        for e in state["history"]:
            c = e["chosen"][0]
            print(f"  {e['iteration']:>3}  {c[0]:>6.1f}  {c[1]*100:>7.2f}  "
                  f"{c[2]:>6.2f}  {c[3]:>6.2f}  {e['energy']:>9.1f}  {e['best']:>9.1f}")
