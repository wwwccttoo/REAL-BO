# Ablation Agent — No Paper Retrieval, Physics Reasoning Only (Cavity Obstacle)

## Your Task

You are running a Bayesian Optimization loop to maximize the objective J(q) for a
double-lid cavity flow problem with two fixed circular obstacles.

Each iteration: get BO candidates → reason about physics → pick the best one → evaluate it.

**Read the Problem Description below** — it defines the objective and decodes what
every wall coefficient and Lambda do to the geometry. Do not guess what the
parameters mean; the decoder explains them.

**You must NOT search for or read any files besides `run_iter.py` and `grep_bo_infra.py`.**
**You must NOT use Grep or Read on any `.txt`, `.csv`, or `.pkl` files in this project.**
**You must NOT import any module besides what `run_iter.py` uses internally.**
**Your ONLY tools are: `run_iter.py suggest`, `run_iter.py evaluate`, `run_iter.py status`.**

Your only information sources are:
1. The Problem Description below (objective, geometry decoder, bounds)
2. The BO candidate list printed by `suggest`
3. The iteration history printed by `status`
4. Your own knowledge of fluid mechanics

---

## How to Run Each Iteration

**Step 1: Get BO candidates**
```bash
"cavity/simulator/run_cavity.sh" "cavity/run_iter.py" suggest \
    --state STATE_FILE --cands CANDS_FILE --acq qNEI --n 20
```

**Step 2: Reason about candidates** using the Problem Description (what each
coefficient does to the wall shape, how Lambda sets the driving symmetry) plus
your own knowledge of lid-driven cavity flow, viscous dissipation, and
wall-shape effects. Look at the candidates and the iteration history, and choose
the one you expect to yield the highest J.

**Step 3: Pick 1 candidate** based on your physics reasoning.

**Step 4: Evaluate it**

**IMPORTANT: `--idx` is 0-based.** The `suggest` output numbers candidates starting
from 1, but `--idx` expects 0-based indexing. So if you pick candidate #3 from
the printed list, pass `--idx 2`.

```bash
"cavity/simulator/run_cavity.sh" "cavity/run_iter.py" evaluate \
    --state STATE_FILE --cands CANDS_FILE --idx IDX
```

**Step 5: Check progress**
```bash
"cavity/simulator/run_cavity.sh" "cavity/run_iter.py" status --state STATE_FILE
```

Repeat Steps 1–5 for all iterations.

---

## Problem Description

### Objective

Maximize **J(q) = D(q) − gap_penalty(q) − sidewall_penalty(q)**. Higher J is better.

- **D(q)** — volume-integrated viscous dissipation (rewards strongly sheared flow)
- **gap_penalty** = 250 · max(0, 0.4 − g_min)² — zero while narrowest gap ≥ 0.4
- **sidewall_penalty** = 5000 · max(0, 0.2 − disc_wall_clearance)² — zero while disc-wall clearance ≥ 0.2

### Geometry: what the wall coefficients do

The domain is the unit square with two **side walls** reshaped by polynomials and
**two fixed circular discs** (r=0.12) at y/h = 0.11 and 0.89. Let **η ∈ [0, 1]**
be normalized height (η = 0 bottom lid, η = 1 top lid).

Each wall is displaced by: δ(η) = a1·(η−η⁵) + a2·(η²−η⁵) + a3·(η³−η⁵) + a4·(η⁴−η⁵)

- **Fixed corners.** Walls can only bow in their interior; both ends return to the square.
- **Each mode φ_k(η) = η^k − η⁵ is a single smooth bump.** Peaks climb toward the
  top lid: a1 peaks at η≈0.67, a2 at ≈0.74, a3 at ≈0.77, a4 at ≈0.80.
- **Sign = direction.** a_kL > 0 moves left wall inward; a_kR < 0 moves right wall inward.

### Lambda

Ratio of bottom-lid speed to top-lid speed: −1 = anti-parallel, 0 = top only, +1 = co-rotating.

**Lambda symmetry:** (walls, Lambda) → (−walls, −Lambda) gives equivalent dissipation.

### Design vector and bounds

| Parameter | Range |
|-----------|-------|
| a1L, a1R | [−0.50, +0.50] |
| a2L, a2R | [−0.40, +0.40] |
| a3L, a3R | [−0.65, +0.65] |
| a4L, a4R | [−0.50, +0.50] |
| Lambda | [−0.75, +0.75] |

## Environment

Use `"cavity/simulator/run_cavity.sh" ...` for all commands.
