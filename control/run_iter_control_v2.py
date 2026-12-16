"""
CLI wrapper v2 for dual PI controller tuning BO loop.
"""
import argparse, pickle, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from control_bo_infra_v2 import (init_bo, suggest_candidates, evaluate_and_update,
                                  print_candidates, save_state, load_state)
from appj_oracle_v2 import PARAM_NAMES

parser = argparse.ArgumentParser()
parser.add_argument("cmd", choices=["init", "suggest", "evaluate", "status"])
parser.add_argument("--state", default="/tmp/control_bo_v2_state.pkl")
parser.add_argument("--cands", default="/tmp/control_bo_v2_cands.pkl")
parser.add_argument("--n", type=int, default=10)
parser.add_argument("--n_init", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--idx", type=int, default=0)
args = parser.parse_args()

if args.cmd == "init":
    state = init_bo(args.n_init, seed=args.seed)
    save_state(state, args.state)

elif args.cmd == "suggest":
    state = load_state(args.state)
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
    best_idx = state["train_Y"].argmax()
    best_obj = -state["train_Y"][best_idx].item()
    best_x = state["train_X"][best_idx].numpy()

    print(f"\nInit method  : {state.get('init_method', 'unknown')}")
    print(f"Data points  : {n}  (init + {state['iteration']} AL iterations)")
    print(f"Best obj     : {best_obj:.4f}")
    print(f"Best params  : " + ", ".join(f"{pn}={v:.3e}" for pn, v in zip(PARAM_NAMES, best_x)))

    if state["history"]:
        print(f"\n  {'It':>3}  {'Kp1':>10}  {'tau_i1':>10}  {'Kp2':>10}  {'tau_i2':>10}  {'obj':>9}  {'best':>9}")
        for e in state["history"]:
            c = e["chosen"][0]
            print(f"  {e['iteration']:>3}  {c[0]:>10.4e}  {c[1]:>10.2f}  {c[2]:>10.4e}  {c[3]:>10.2f}  "
                  f"{e['objective']:>9.3f}  {e['best']:>9.3f}")
