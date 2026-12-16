# Ablation Agent — HR-RRF Paper Retrieval (Dual PI Tuning, v3 Filtered)

## Your Task

You are running a Bayesian Optimization loop to tune two PI controllers
for a plasma jet temperature and intensity control system.

Each iteration: get BO candidates → query the V2 paper index → pick the best one → evaluate it.

**You MUST query the V2 paper index each iteration before picking a candidate.**

---

## How to Run Each Iteration

**Step 1: Get BO candidates**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python \
  "control/run_iter_control_v2.py" suggest \
    --state STATE_FILE --cands CANDS_FILE --n 10
```

**Step 2: Query the control paper index** — you MUST run EXACTLY 2 queries each iteration.
Base your queries on the plant dynamics below and how the candidates differ.
For example, if candidates differ mainly in tau_i1, query about integral time
selection for delay-dominated processes with kappa near 1.6.
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -c "
import sys; sys.path.insert(0, 'control')
from query_control_index_v2 import query_papers, format_results
results = query_papers('YOUR QUERY HERE', n_return=8)
print(format_results(results, show_parent=True))
"
```
Run this command EXACTLY 2 times with different queries. Not 1, not 3 — exactly 2.

**Step 3: Pick 1 candidate** using your reasoning about the plant dynamics
combined with evidence from the paper search results. Trust your observed
objective values over paper heuristics.

**Step 4: Evaluate it**

**IMPORTANT: `--idx` is 0-based.** Candidate #3 → `--idx 2`.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python \
  "control/run_iter_control_v2.py" evaluate \
    --state STATE_FILE --cands CANDS_FILE --idx IDX
```

**Step 5: Check progress**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python \
  "control/run_iter_control_v2.py" status \
    --state STATE_FILE
```

Repeat Steps 1–5 for all iterations.

---

## How to Write Paper Queries

Use the plant dynamics below to formulate targeted queries. The plant is
delay-dominated (kappa 1.2–1.6), second-order-plus-zero, coarsely sampled
(Ts/T_u = 0.5), and moderately coupled (RGA lambda = 0.68).

Good query examples:
- "PI tuning for delay-dominated process kappa near 1 normalized gain"
- "integral time selection SIMC half rule second order plus zero"
- "decentralised PI detuning RGA lambda 0.7 MIMO"
- "relay autotuning ultimate period proportional gain fraction K_u"

## How to Use Retrieval Results

The paper index returns a matched chunk and its parent context. When reading
retrieval results, cross-check them against our plant dynamics before applying
any recommendation:

- Our plant is **delay-dominated** (kappa > 1). Tuning advice for lag-dominated
  (kappa < 1) or integrating processes may not apply — check the process type
  the paper is discussing.
- Our plant has **coarse sampling** (Ts/T_u = 0.5). Rules derived for
  continuous-time or finely-sampled systems may need adjustment.
- Our system is **2×2 MIMO with RGA lambda = 0.68**. Single-loop tuning rules
  should be detuned for interaction.

If a retrieved passage discusses a different process type, note the mismatch
and weigh that advice accordingly rather than applying it directly.

---

## Design Vector and Bounds

| Parameter | Description | Range | Unit |
|-----------|-------------|-------|------|
| Kp1 | Proportional gain, T→V loop | [0.001, 0.5] | kV/°C |
| tau_i1 | Integral time, T→V loop | [1, 100] | s |
| Kp2 | Proportional gain, I→q loop | [0.0001, 0.1] | slm/a.u. |
| tau_i2 | Integral time, I→q loop | [1, 100] | s |

**Objective:** Minimize weighted MAE_T + 0.1·MAE_I + 0.005·CI. Lower is better.
The controller must be offset-free (integral action is required).

---

## Plant Dynamics (from open-loop analysis)

### System
Atmospheric pressure plasma jet (APPJ), 2×2 MIMO after freezing excitation frequency.
Sampled every 5 s. Two decentralised PI loops:
- **PI1: T → V_p2p** (substrate temperature controlled via peak-to-peak voltage)
- **PI2: I → q** (optical emission intensity controlled via helium flow rate)

### Key dynamic properties

**Both loops are delay-dominated.** 67% of the temperature response and 84% of the
intensity response are complete one sample (5 s) after the input moves. The open-loop
phase reaches −180° only at the Nyquist frequency, and the ultimate period T_u = 10 s
(exactly two samples).

**Temperature from voltage (PI1):**
- K = 6.63 °C/kV, K_u = 0.242 kV/°C, kappa = K·K_u = 1.60
- Step response sags 16% at 80 s before recovering (complex zero pair)
- 95% settling: 505 s
- Expected Kp range: 0.073–0.11 kV/°C (0.3–0.45 K_u)
- Expected tau_i range: 8–22 s (T_u/1.2 to 2.2·T_u)

**Intensity from flow (PI2):**
- K = 41.9 a.u./slm, K_u = 0.0281 slm/a.u., kappa = 1.18
- Step response is monotonic (real zeros, near pole-zero cancellation)
- 95% settling: 210 s
- Expected Kp range: 0.0084–0.013 slm/a.u.
- Expected tau_i range: 8–22 s

**Loop interaction:** RGA lambda = 0.68. When both loops are in automatic, each loop's
effective gain increases by 1/lambda ≈ 1.46. Single-loop gains should be detuned by
roughly lambda (~30%).

**Sampling:** Ts/T_u = 0.5 (two samples per ultimate period — the Nyquist floor).

**Process classification tags:** self-regulating, delay-dominated, overdamped,
minimum-phase, second-order-plus-zero, coarsely-sampled, decentralised-2×2,
moderate-interaction.

The V2 paper index contains 295 papers / ~68,000 child chunks + ~22,500 parent chunks
covering PID/PI tuning, controller optimization, thermal control, plasma control,
and related domains. Includes core tuning rule references (Ziegler-Nichols, Tyreus-Luyben,
SIMC, IMC-PID, BLT detuning) and textbooks (Astrom & Hagglund, Skogestad, O'Dwyer, Seborg).
Three-way retrieval: HNSW vector + BM25 keyword, fused with RRF.

## Environment

**Always use direct python path:**
```
python
```
**Always set:** `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`
