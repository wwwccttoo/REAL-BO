"""Characteristics of the plasma-jet model used in the controller tuning problem.

Loop 1 pairs the temperature with the applied voltage, loop 2 the intensity with the gas flow.

    python analysis/appj_plant_characteristics.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'control'))
from appj_oracle_v2 import A, B, C, DT

G0 = C @ np.linalg.solve(np.eye(A.shape[0]) - A, B)           # steady-state gains
loops = [('temperature - voltage', 0, 0), ('intensity - gas flow', 1, 2)]
for name, i, j in loops:
    print(f'{name}: {100 * (C @ B)[i, j] / G0[i, j]:.0f}% of the final value one sample after a step in the paired input')

def ultimate(i, j):
    """Smallest proportional gain (other loop open) at which the closed loop reaches the stability limit."""
    rho = lambda k: np.abs(np.linalg.eigvals(A - k * np.outer(B[:, j], C[i]))).max()
    sign = np.sign(G0[i, j]); lo, hi = 0.0, 1e-4
    while rho(sign * hi) < 1: hi *= 2
    for _ in range(80):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if rho(sign * mid) < 1 else (lo, mid)
    ev = np.linalg.eigvals(A - sign * hi * np.outer(B[:, j], C[i])); z = ev[np.abs(ev).argmax()]
    return hi, 2 * np.pi / abs(np.angle(z)) * DT

for name, i, j in loops:
    ku, tu = ultimate(i, j)
    print(f'{name}: ultimate gain {ku:.3g}, ultimate period {tu:.0f} s')
G = G0[:, [0, 2]]
print(f'relative gain array, diagonal element: {(G * np.linalg.inv(G).T)[0, 0]:.2f}')
