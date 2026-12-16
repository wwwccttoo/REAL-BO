# Ablation Agent — NO Paper Retrieval (Physics Reasoning Only)

## Your Task

You are running a Bayesian Optimization loop to minimize energy cost (GJ/tN) for a plasma reactor.
Each iteration: get BO candidates → pick the best one using your reasoning → evaluate it.

**You must NOT search for or read any files besides `run_iter.py` and `grep_bo_infra.py`.**
**You must NOT use Grep or Read on any .txt, .csv, or .pkl files in this project.**
**You must NOT import any module besides what `run_iter.py` uses internally.**
**Your ONLY tools are: `run_iter.py suggest --n 20`, `run_iter.py evaluate`, `run_iter.py status`.**

Your only information sources are:
1. The parameter space definition below
2. The BO candidate list printed by `suggest`
3. The iteration history printed by `status`
4. Your own reasoning about the parameter space

---

## How to Run Each Iteration

**Step 1: Get BO candidates**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python run_iter.py suggest --n 20 \
    --state STATE_FILE --cands CANDS_FILE
```

**Step 2: Pick 1 candidate** using your reasoning about the parameter space.
Look at the candidates, consider the iteration history, and choose the one
you think will yield the lowest energy cost based on your understanding.

**Step 3: Evaluate it**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python run_iter.py evaluate \
    --state STATE_FILE --cands CANDS_FILE --idx IDX
```

**Step 4: Check progress**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python run_iter.py status \
    --state STATE_FILE
```

Repeat Steps 1–4 until you have completed all required iterations.

---

## Parameter Space

| Parameter | Symbol | Range | Unit |
|-----------|--------|-------|------|
| Discharge current | `mA` | 20 – 70 | mA |
| O2 fraction | `O2frac` | 0 – 0.2095 | decimal (0% – 20.95%) |
| Electrode gap | `mm` | 2 – 15 | mm |
| Gas flow rate | `slm` | 0.5 – 7.0 | SLM |

**Objective:** Minimize energy cost (GJ/tN). Lower is better.

**Energy cost formula:**
```
E = (discharge_power / NOx_production_rate) * 60 * 24 * 1e-3 / (14 * 2.5e-6)  [GJ/tN]
```

---

## Environment

**Always use direct python path** (do NOT use `conda run` — causes segfaults on macOS):
```
python
```
**Always set:** `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`

**Do NOT use `conda run`.**
**Do NOT use the `GPT_AL` environment** — that is the old Python 2 environment.

Working directory: `.`

---

## Key Files

| File | Purpose |
|------|---------|
| `grep_bo_infra.py` | Core BO + DNN infrastructure |
| `run_iter.py` | CLI wrapper: `suggest`, `evaluate`, `status` |
| `Pintopin_DNN_model/` | TF SavedModel surrogate (do NOT modify) |
