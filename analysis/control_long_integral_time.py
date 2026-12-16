"""Controller tuning: how often a long integral time is selected (table of long-integral-time selections).

Row 1: among the iterations in which a candidate with 5 <= tau_i1 <= 25 s was offered, the fraction in
which the selected candidate has tau_i1 >= 70 s. Row 2: number of seeds whose best point has tau_i1 >= 70 s.

    python analysis/control_long_integral_time.py
"""
import os, json
import numpy as np
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'control', 'results')
for cond in ['PureBO', 'NoRAG_K10', 'NoRAG_K20', 'HNSW_K10', 'HNSW_K20', 'HRRRF_K10', 'HRRRF_K20']:
    num = den = seeds = 0
    for s in range(1, 21):
        r = json.load(open(os.path.join(RES, cond, f'seed{s:02d}.json')))
        X = np.array(r['X']); y = np.array(r['y'])
        for it in r['iterations']:
            C = np.array(it['candidates'])
            if ((C[:, 1] >= 5) & (C[:, 1] <= 25)).any():
                den += 1; num += C[it['chosen_index'], 1] >= 70
        seeds += X[np.argmin(y), 1] >= 70
    print(f'{cond:10s} long tau_i1 selected in {num}/{den} = {100 * num / den:.0f}% of the iterations; seeds with long tau_i1 at the best point: {seeds}')
