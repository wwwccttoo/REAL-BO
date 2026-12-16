"""
PureBO v2 baseline — dual PI, no LLM, always picks candidate #0.
"""
import argparse, os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from control_bo_infra_v2 import init_bo, suggest_candidates, evaluate_and_update, save_state

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--n_iter", type=int, default=20)
parser.add_argument("--n_init", type=int, default=5)
parser.add_argument("--n_cands", type=int, default=10)
parser.add_argument("--out", type=str, required=True)
args = parser.parse_args()

state = init_bo(args.n_init, seed=args.seed)
for i in range(args.n_iter):
    print(f"\n--- PureBO v2 iter {i+1}/{args.n_iter} ---")
    cands = suggest_candidates(state, args.n_cands)
    state = evaluate_and_update(state, 0, cands)

save_state(state, args.out)
best = -state["train_Y"].max().item()
print(f"\nDone. Best objective: {best:.4f}")
