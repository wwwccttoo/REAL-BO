# Ablation Agent — No Paper Retrieval (Dual PI Tuning, v2 with Plant Dynamics)

## Your Task

You are running a Bayesian Optimization loop to tune two PI controllers
for a plasma jet temperature and intensity control system.

Each iteration: get BO candidates → reason about them → pick the best one → evaluate it.

**You do NOT have access to a paper index. Use your own knowledge of control theory
and the plant dynamics described below to guide candidate selection.**

---

## How to Run Each Iteration

**Step 1: Get BO candidates**
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python \
  "control/run_iter_control_v2.py" suggest \
    --state STATE_FILE --cands CANDS_FILE --n 10
```

**Step 2: Reason about candidates** using the plant dynamics information below
and your knowledge of PI controller tuning for delay-dominated, coupled MIMO systems.

**Step 3: Pick 1 candidate** based on your reasoning and observed objective values.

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
The loop is sampling-limited. Derivative action is contraindicated at this sampling rate.

## Environment

**Always use direct python path:**
```
python
```
**Always set:** `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`
