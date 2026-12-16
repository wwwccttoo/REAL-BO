"""
APPJ Control Oracle v2 — Dual PI controllers for plasma jet.

State-space model from Gidon et al. (2018).
  x_{k+1} = A x_k + B u_k,  y_k = C x_k

Control strategy (loop pairing):
  PI1: T → V_p2p  (Kp1, tau_i1)  — temperature via voltage
  PI2: I → q      (Kp2, tau_i2)  — intensity via gas flow

4D optimization: [Kp1, tau_i1, Kp2, tau_i2]
Objective: weighted MAE_T + MAE_I + CI penalty. Offset-free (integral action required).
"""

import numpy as np

A = np.array([
    [ 2.59, -7.40,  5.85,  0.15, -4.46, -2.92,  7.25],
    [ 2.68, -7.68,  6.04,  0.16, -4.63, -2.99,  7.49],
    [ 2.76, -7.90,  6.18,  0.17, -4.77, -3.11,  7.75],
    [-0.47,  1.10, -0.65, -0.03,  0.78,  0.97, -0.73],
    [-0.37,  0.85, -0.50, -0.02,  0.63,  0.72, -0.34],
    [-0.48,  1.13, -0.68, -0.03,  0.81,  0.89, -0.68],
    [-0.45,  1.05, -0.64, -0.03,  0.76,  0.86, -0.60],
])

B = np.array([
    [ 4.46,  2.25, -13.68],
    [ 3.71,  2.18,  -9.47],
    [ 2.63,  1.41,  -5.20],
    [ 6.83,  3.34,  35.40],
    [ 0.91, -0.01,   2.55],
    [-0.56, -0.23,  -0.41],
    [ 0.30,  0.14,  -0.001],
])

C = np.array([
    [1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
])

NOM_U = np.array([8.0, 16.0, 1.2])
NOM_Y = np.array([58.0, 87.0])
U_MIN = np.array([6.0, 13.0, 0.8])
U_MAX = np.array([9.5, 18.0, 1.8])
DT = 5.0


class PIController:
    def __init__(self, kp, tau_i, dt, u_min, u_max):
        self.kp = kp
        self.tau_i = max(tau_i, 1e-6)
        self.dt = dt
        self.u_min = u_min
        self.u_max = u_max
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def __call__(self, error):
        self.integral += error * self.dt
        u = self.kp * (error + self.integral / self.tau_i)
        u_clipped = np.clip(u, self.u_min, self.u_max)
        if u != u_clipped:
            self.integral -= error * self.dt
        return u_clipped


def make_scenario(n_steps, dt):
    """
    Setpoint tracking + disturbance scenario.
    Phase 1 (0-50s):    steady at nominal (T=58, I=87)
    Phase 2 (50-200s):  T setpoint step to 50°C
    Phase 3 (200-350s): I setpoint step to 100 a.u.
    Phase 4 (350-500s): disturbance (sep distance +2mm)
    Phase 5 (500-650s): T setpoint to 55°C, disturbance removed
    Phase 6 (650-800s): I setpoint to 90 a.u.
    """
    t = np.arange(n_steps) * dt
    T_ref = np.full(n_steps, 58.0)
    I_ref = np.full(n_steps, 87.0)
    d_sep = np.zeros(n_steps)

    for i, ti in enumerate(t):
        if ti >= 50:
            T_ref[i] = 50.0
        if ti >= 200:
            I_ref[i] = 100.0
        if 350 <= ti < 500:
            d_sep[i] = 2.0
        if ti >= 500:
            T_ref[i] = 55.0
        if ti >= 650:
            I_ref[i] = 90.0

    return T_ref, I_ref, d_sep


def simulate(kp1, tau_i1, kp2, tau_i2, n_steps=170, dt=DT, noise_std=0.1, seed=None):
    """
    PI1: T → V_p2p (kp1, tau_i1)
    PI2: I → q     (kp2, tau_i2)
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    T_ref, I_ref, d_sep = make_scenario(n_steps, dt)

    pi1 = PIController(kp1, tau_i1, dt,
                        u_min=U_MIN[0] - NOM_U[0], u_max=U_MAX[0] - NOM_U[0])
    pi2 = PIController(kp2, tau_i2, dt,
                        u_min=U_MIN[2] - NOM_U[2], u_max=U_MAX[2] - NOM_U[2])

    x = np.zeros(7)
    T_hist, I_hist = [], []
    u_V_hist, u_q_hist = [], []

    for k in range(n_steps):
        y_dev = C @ x
        y_abs = y_dev + NOM_Y + rng.randn(2) * noise_std

        T_hist.append(y_abs[0])
        I_hist.append(y_abs[1])

        e_T = T_ref[k] - y_abs[0]
        e_I = I_ref[k] - y_abs[1]

        du_V = pi1(e_T)
        du_q = pi2(e_I)

        d_u = np.array([0.3 * d_sep[k], -0.15 * d_sep[k], 0.0])
        u_dev = np.array([du_V, 0.0, du_q]) + d_u

        u_V_hist.append(du_V + NOM_U[0])
        u_q_hist.append(du_q + NOM_U[2])

        x = A @ x + B @ u_dev

    T_hist = np.array(T_hist)
    I_hist = np.array(I_hist)
    u_V_hist = np.array(u_V_hist)
    u_q_hist = np.array(u_q_hist)

    b = 6
    MAE_T = np.mean(np.abs(T_hist[b:] - T_ref[b:]))
    MAE_I = np.mean(np.abs(I_hist[b:] - I_ref[b:]))
    CI = np.sum(np.abs(np.diff(u_V_hist[b:]))) + np.sum(np.abs(np.diff(u_q_hist[b:])))

    unstable = np.any(np.abs(T_hist) > 200) or np.any(np.abs(I_hist) > 500)

    return {
        "MAE_T": MAE_T,
        "MAE_I": MAE_I,
        "CI": CI,
        "unstable": unstable,
        "objective": MAE_T + 0.1 * MAE_I + 0.005 * CI if not unstable else 1e4,
        "T_hist": T_hist, "I_hist": I_hist,
        "T_ref": T_ref, "I_ref": I_ref,
        "u_V": u_V_hist, "u_q": u_q_hist,
    }


# ── BO interface ───────────────────────────────────────────────────────────

PARAM_NAMES = ["Kp1", "tau_i1", "Kp2", "tau_i2"]

# Bounds informed by the plant analysis:
# Kp1 (T→V): K_u = 0.242 kV/°C, expect 0.3-0.45 K_u → 0.07-0.11
# tau_i1: expect T_u/1.2 to 2.2*T_u → 8-22s
# Kp2 (I→q): K_u = 0.0281 slm/a.u., expect 0.3-0.45 K_u → 0.008-0.013
# tau_i2: same range 8-22s
# Widen bounds for BO exploration
PARAM_BOUNDS = np.array([
    [1e-3,  0.5],      # Kp1 (T→V)
    [1.0,   100.0],    # tau_i1 (s)
    [1e-4,  0.1],      # Kp2 (I→q)
    [1.0,   100.0],    # tau_i2 (s)
])


def evaluate(params, seed=42):
    kp1, tau_i1, kp2, tau_i2 = params
    if kp1 <= 0 or kp2 <= 0 or tau_i1 <= 0 or tau_i2 <= 0:
        return 1e4
    try:
        result = simulate(kp1, tau_i1, kp2, tau_i2, seed=seed)
        obj = result["objective"]
        return obj if np.isfinite(obj) else 1e4
    except Exception:
        return 1e4
