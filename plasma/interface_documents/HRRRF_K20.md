# Ablation Agent — With V2 Paper Index (Upgraded Retrieval)

## Your Task

You are running a Bayesian Optimization loop to minimize energy cost (GJ/tN) for a plasma reactor.
Each iteration: get BO candidates → query the paper index → pick the best one → evaluate it.

**You MUST query the paper index each iteration before picking a candidate.**
**Use `query_paper_index_v2.query_papers_v2()` (V2 index) — do NOT use `query_paper_index` (V1).**
**Do NOT use raw Grep or Read on files in `Nitrogen Fixation as NOx-131/`.**
**Do NOT read `pintopindata.csv`.**

---

## How to Run Each Iteration

**Step 1: Get BO candidates**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python run_iter.py suggest --n 20 \
    --state STATE_FILE --cands CANDS_FILE
```

**Step 2: Query the V2 paper index** — write 2–3 targeted queries based on
which parameters differ most between the top candidates:
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -c "
from query_paper_index_v2 import query_papers_v2, format_results_v2
results = query_papers_v2('YOUR QUERY HERE based on candidate differences', n_return=8)
print(format_results_v2(results, show_parent=True))
"
```
Run 2–3 queries covering the parameters that vary most across candidates.

The V2 index returns both the matched chunk AND its parent context (a larger
surrounding passage). Use the parent context to understand the full experimental
setting, not just the isolated chunk.

**Step 3: Pick 1 candidate** using your reasoning about the parameter space
combined with evidence from the paper search results (including parent context).

**Step 4: Evaluate it**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python run_iter.py evaluate \
    --state STATE_FILE --cands CANDS_FILE --idx IDX
```

**Step 5: Check progress**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python run_iter.py status \
    --state STATE_FILE
```

Repeat Steps 1–5 until you have completed all required iterations.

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

## How to Write Paper Queries

Base queries on **which parameters differ most between the top candidates**.

For example, if candidates differ mainly in gap and current, write queries
about how those parameters affect energy efficiency in plasma discharges.

The V2 paper index contains 130 papers with:
- 13,927 child chunks (precise matching, indexed in HNSW with 768d mpnet embeddings)
- 4,583 parent chunks (broader context, returned alongside matched children)
- Reactor-type metadata (glow, DBD, arc, spark, etc.) for soft-boosting
- Three-way retrieval: HNSW vector + BM25 keyword + metadata boost, fused with RRF
- Cross-encoder reranking on top candidates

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
| `query_paper_index_v2.py` | V2 semantic search (multi-retriever + cross-encoder rerank) |
| `paper_index_v2/` | V2 index: 130 papers, 768d mpnet, parent-child chunks |
| `Pintopin_DNN_model/` | TF SavedModel surrogate (do NOT modify) |
