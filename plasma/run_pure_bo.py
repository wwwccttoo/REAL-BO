"""
run_pure_bo.py — Automated pure-BO trial (always picks top qEI candidate).

Runs N AL iterations: BoTorch qEI suggest → pick idx 0 → DNN evaluate.

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_pure_bo.py \
        --trial 1 \
        --n_iter 100 \
        --n_init 5 \
        --seed 42 \
        --out bo_loop_trial1.pkl
"""

import argparse, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from grep_bo_infra import (
    init_bo, suggest_candidates, evaluate_and_update,
    save_state, print_candidates
)

LOGFILE = None  # set after args parsed


def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if LOGFILE:
        with open(LOGFILE, "a") as f:
            f.write(line + "\n")


def run_trial(trial_id, n_iter, n_init, seed, out_path, n_cands=20,
              mode="pure_bo"):
    global LOGFILE
    LOGFILE = out_path.replace(".pkl", ".log")

    log(f"=== Trial {trial_id}: seed={seed}, n_init={n_init}, n_iter={n_iter}, mode={mode} ===")

    # ── Phase 0: Sobol init ───────────────────────────────────────────────────
    log("Phase 0: Sobol initialisation …")
    state = init_bo(n_init, seed=seed)
    best_init = float(-state["train_Y"].max())
    log(f"Init complete. Best after init: {best_init:.1f} GJ/tN")

    # ── Phase 1: AL iterations ────────────────────────────────────────────────
    for it in range(1, n_iter + 1):
        log(f"\n--- Iteration {it}/{n_iter} ---")

        t0 = time.time()
        log(f"  Suggesting {n_cands} candidates …")
        candidates = suggest_candidates(state, n_cands)
        log(f"  Suggest took {time.time()-t0:.1f}s")

        chosen_idx = 0   # always pick top qEI candidate
        log(f"  → Pure BO: picking candidate #1 (idx=0)")

        t1 = time.time()
        state = evaluate_and_update(state, chosen_idx, candidates)
        log(f"  Evaluate took {time.time()-t1:.1f}s")

        best = float(-state["train_Y"].max())
        log(f"  Iteration {it} best: {best:.2f} GJ/tN")

        # Save checkpoint every 10 iterations
        if it % 10 == 0:
            ckpt = out_path.replace(".pkl", f"_iter{it:03d}.pkl")
            save_state(state, ckpt)

    # ── Final save ────────────────────────────────────────────────────────────
    save_state(state, out_path)
    best_final = float(-state["train_Y"].max())
    best_x = state["train_X"][state["train_Y"].argmax()].numpy()
    log(f"\n=== Trial {trial_id} DONE ===")
    log(f"Final best: {best_final:.2f} GJ/tN")
    log(f"Best cond:  I={best_x[0]:.1f}mA  O2={best_x[1]*100:.2f}%  "
        f"gap={best_x[2]:.2f}mm  flow={best_x[3]:.2f}SLM")
    log(f"Saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial",  type=int, required=True)
    parser.add_argument("--n_iter", type=int, default=100)
    parser.add_argument("--n_init", type=int, default=5)
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--n_cands",type=int, default=20)
    parser.add_argument("--out",    type=str, required=True)
    parser.add_argument("--mode",  type=str, default="pure_bo",
                        help="Always picks top qEI candidate (idx 0)")
    args = parser.parse_args()

    run_trial(
        trial_id=args.trial,
        n_iter=args.n_iter,
        n_init=args.n_init,
        seed=args.seed,
        out_path=args.out,
        n_cands=args.n_cands,
        mode=args.mode,
    )
