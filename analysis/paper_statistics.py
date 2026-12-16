"""Statistics reported in the paper, recomputed from <problem>/results/.

For each problem and each of two quantities (final best objective; best objective averaged over the
iterations), a retrieval condition is compared with No-RAG at the same K by a two-sided paired t-test
over the 20 seeds, with Holm adjustment over the four comparisons and a 95% BCa bootstrap interval of
the paired mean difference (10,000 resamples). Secondary comparisons (No-RAG against Pure BO, HR-RRF
against HNSW) are Holm-adjusted over the two candidate counts.

    python analysis/paper_statistics.py      # prints the tables and writes analysis/paper_statistics.json
"""
import os, json
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
CONDS = ['PureBO', 'NoRAG_K10', 'HNSW_K10', 'HRRRF_K10', 'NoRAG_K20', 'HNSW_K20', 'HRRRF_K20']
MAIN = [('HNSW_K10', 'NoRAG_K10'), ('HRRRF_K10', 'NoRAG_K10'), ('HNSW_K20', 'NoRAG_K20'), ('HRRRF_K20', 'NoRAG_K20')]
SECONDARY = {'NoRAG - PureBO': [('NoRAG_K10', 'PureBO'), ('NoRAG_K20', 'PureBO')],
             'HRRRF - HNSW': [('HRRRF_K10', 'HNSW_K10'), ('HRRRF_K20', 'HNSW_K20')]}
SINGLE = [('NoRAG_K20', 'NoRAG_K10')]
SHOWN = {'plasma': [1, 2, 3, 5, 10, 15, 20], 'control': [1, 2, 3, 5, 10, 15, 20], 'cavity': [5, 10, 15, 20, 25, 30, 40, 50]}   # printed; all are stored


def load(problem):
    """Best-so-far curves: {condition: array (20 seeds, n0 + T)}, plus n0 and the goal."""
    curves = {}
    for c in CONDS:
        rows = []
        for s in range(1, 21):
            r = json.load(open(os.path.join(ROOT, problem, 'results', c, f'seed{s:02d}.json')))
            y = np.array(r['y'])
            rows.append(np.minimum.accumulate(y) if r['goal'] == 'min' else np.maximum.accumulate(y))
        curves[c] = np.array(rows)
    return curves, r['n_init'], r['goal']


def bca(d):
    r = stats.bootstrap((d,), np.mean, n_resamples=10000, confidence_level=0.95, method='BCa',
                        random_state=np.random.default_rng(0))
    return [float(r.confidence_interval.low), float(r.confidence_interval.high)]


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i])); adj[i] = running
    return adj


def family(metric, pairs, ci=True):
    ps = [stats.ttest_rel(metric[a], metric[b]).pvalue for a, b in pairs]
    out = {}
    for (a, b), p, ph in zip(pairs, ps, holm(ps)):
        d = metric[a] - metric[b]
        out[f'{a} - {b}'] = dict(diff=float(d.mean()), p=float(p), p_holm=float(ph), **({'ci95': bca(d)} if ci else {}))
    return out


def analyse(problem):
    C, n0, goal = load(problem)
    quantities = {'final': {k: c[:, -1] for k, c in C.items()},
                  'iteration_averaged': {k: c[:, n0:].mean(1) for k, c in C.items()}}
    res = dict(n_init=n0, n_iterations=C['PureBO'].shape[1] - n0, goal=goal)
    for q, m in quantities.items():
        res[q] = dict(mean_sd={k: [float(v.mean()), float(v.std(ddof=1))] for k, v in m.items()},
                      retrieval_vs_norag=family(m, MAIN),
                      secondary={name: family(m, pairs, ci=False) for name, pairs in SECONDARY.items()},
                      single={f'{a} - {b}': dict(diff=float((m[a] - m[b]).mean()),
                                                 p=float(stats.ttest_rel(m[a], m[b]).pvalue)) for a, b in SINGLE})
    res['at_iteration'] = {}
    for t in range(1, res['n_iterations'] + 1):
        m = {k: c[:, n0 + t - 1] for k, c in C.items()}
        res['at_iteration'][t] = dict(mean={k: float(v.mean()) for k, v in m.items()}, retrieval_vs_norag=family(m, MAIN))
    return res


if __name__ == '__main__':
    out = {}
    for problem in ['plasma', 'cavity', 'control']:
        r = out[problem] = analyse(problem)
        print(f"\n=== {problem}: {r['n_init']} initial points, {r['n_iterations']} iterations, goal {r['goal']} ===")
        for q in ['final', 'iteration_averaged']:
            print(f'  [{q}]')
            for k, (m, s) in r[q]['mean_sd'].items():
                print(f'    {k:10s} {m:9.3f} +- {s:.3f}')
            for k, v in r[q]['retrieval_vs_norag'].items():
                print(f"    {k:24s} diff {v['diff']:+.3f}  CI95 [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  p {v['p']:.4f}  p_Holm {v['p_holm']:.4f}")
            for name, fam in r[q]['secondary'].items():
                for k, v in fam.items():
                    print(f"    {k:24s} diff {v['diff']:+.3f}  p {v['p']:.4g}  p_Holm {v['p_holm']:.4g}")
            for k, v in r[q]['single'].items():
                print(f"    {k:24s} diff {v['diff']:+.3f}  p {v['p']:.4f}")
        print('  [best objective after iteration t; retrieval - No-RAG with p_Holm]')
        for t, v in r['at_iteration'].items():
            if t not in SHOWN[problem]: continue
            print(f'    t={t:2d} ' + ' | '.join(f"{k.split(' - ')[0]} {x['diff']:+.2f} ({x['p_holm']:.3f})" for k, x in v['retrieval_vs_norag'].items()))
    json.dump(out, open(os.path.join(HERE, 'paper_statistics.json'), 'w'), indent=1)
