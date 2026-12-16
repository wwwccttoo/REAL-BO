# Ablation Agent — With HR-RRF Paper Retrieval (Cavity Obstacle, 140-paper index)

## Your Task

You are running a Bayesian Optimization loop to maximize the objective J(q) for a
double-lid cavity flow problem with two fixed circular obstacles.

Each iteration: get BO candidates → query the V2 paper index → pick the best one → evaluate it.

**Read the Problem Description below** — it defines the objective and decodes what
every wall coefficient and Lambda do to the geometry. Do not guess what the
parameters mean; the decoder explains them.

**You MUST query the V2 paper index each iteration before picking a candidate.**
**Use the V2 query script — not V1.**
**Do NOT read raw files in `new_papers_txt_143/`.**

---

## CRITICAL: How to Interpret Paper Results

The papers in this index cover many domains (cavity flows, diffusers, micromixers,
airfoils, topology optimization, wavy walls). Most study problems **without
obstacles** and at **different Reynolds numbers**. Our problem is specific:

- We have **two fixed disc obstacles** (r=0.12) inside the cavity
- We have a **sidewall penalty (alpha=5000)** on disc-to-wall clearance
- We use **Re=15** and **double-lid** driving

**Rule: When paper evidence conflicts with what you have observed from evaluated
J values, ALWAYS trust your observations.** Use papers for general physical
intuition, not as prescriptive rules for specific parameter values.

---

## How to Run Each Iteration

**Step 1: Get BO candidates**
```bash
"cavity/simulator/run_cavity.sh" "cavity/run_iter.py" suggest \
    --state STATE_FILE --cands CANDS_FILE --acq qNEI --n 10
```

**Step 2: Query the V2 140-paper index** — you MUST run EXACTLY 2 queries each iteration,
each targeting a DIFFERENT parameter that varies across candidates:
```bash
"cavity/simulator/run_cavity.sh" -c "
import sys; sys.path.insert(0, 'cavity')
from query_paper_index_cavity_v2_140 import query_papers, format_results
results = query_papers('YOUR QUERY HERE based on candidate differences', n_return=8)
print(format_results(results, show_parent=True))
"
```
Run this command EXACTLY 2 times with different queries. Not 1, not 3 — exactly 2.

The V2 index returns both the matched chunk AND its parent context (a larger
surrounding passage). Use the parent context to understand the full experimental
setting, not just the isolated chunk.

**Step 3: Pick 1 candidate** using your reasoning about cavity physics
combined with evidence from the paper search results (including parent context).
Trust your observed J values over paper heuristics.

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

## How to Write Paper Queries

Base queries on **which parameters differ most between the top candidates**, and
translate them into geometry using the Problem Description. For example, if
candidates differ mainly in Lambda and in the broad `a1` wall bump, write queries
about how lid-velocity ratio and side-wall shape affect viscous dissipation in
cavity flows.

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

The V2 paper index contains 140 papers / ~29,600 child chunks + ~9,800 parent chunks,
covering cavity flows, wall shape optimization, viscous dissipation, topology
optimization, and related domains. Three-way retrieval: HNSW vector + BM25
keyword, fused with RRF.

## Environment

Use `"cavity/simulator/run_cavity.sh" ...` for all commands.
