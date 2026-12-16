"""Re-evaluate every stored design point with the released plasma surrogate and controller simulation
and compare with the stored objective values (the cavity flow needs the flow solver; see README.md).

    python analysis/check_objectives.py
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
CONDS = ['PureBO', 'NoRAG_K10', 'HNSW_K10', 'HRRRF_K10', 'NoRAG_K20', 'HNSW_K20', 'HRRRF_K20']

def runs(problem):
    for c in CONDS:
        for s in range(1, 21):
            yield c, s, json.load(open(os.path.join(ROOT, problem, 'results', c, f'seed{s:02d}.json')))

sys.path.insert(0, os.path.join(ROOT, 'plasma'))
from grep_bo_infra import evaluate_condition
worst = 0.0; n = 0
for c, s, r in runs('plasma'):
    for x, y in zip(r['X'], r['y']):
        worst = max(worst, abs(evaluate_condition(np.array([x])) - y) / abs(y)); n += 1
print(f'plasma : {n} evaluations, largest relative difference {worst:.2e}')

sys.path.insert(0, os.path.join(ROOT, 'control'))
from appj_oracle_v2 import evaluate
worst = 0.0; n = 0
for c, s, r in runs('control'):
    n0 = r['n_init']
    for i, (x, y) in enumerate(zip(r['X'], r['y'])):
        seed = s + i if i < n0 else 42 + (i - n0)        # noise seeds used by control_bo_infra_v2.py
        worst = max(worst, abs(evaluate(np.array(x), seed=seed) - y) / abs(y)); n += 1
print(f'control: {n} evaluations, largest relative difference {worst:.2e}')
