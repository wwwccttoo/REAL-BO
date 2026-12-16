"""Convergence curves and final-value box plots for the three problems (one PDF per problem).

    python analysis/figures.py      # writes analysis/fig_plasma.pdf, fig_cavity.pdf, fig_control.pdf
"""
import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_statistics import load, HERE

COL = {'PureBO': '#8c8c8c', 'NoRAG': '#3b6fb0', 'HNSW': '#f0646e', 'HRRRF': '#1e8c3c'}
LAB = {'PureBO': 'Pure BO', 'NoRAG': 'No-RAG', 'HNSW': 'HNSW', 'HRRRF': 'HR-RRF'}
YLAB = {'plasma': 'Best $E_c$ (GJ/tN)', 'cavity': 'Best $J$', 'control': 'Best $J$'}

for problem in ['plasma', 'cavity', 'control']:
    C, n0, goal = load(problem); n = C['PureBO'].shape[1]; x = np.arange(1, n + 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for a, K, ls in [(ax[0], '10', '-'), (ax[1], '20', '--')]:
        for key in ['PureBO', 'NoRAG', 'HNSW', 'HRRRF']:
            c = C['PureBO'] if key == 'PureBO' else C[f'{key}_K{K}']
            m, se = c.mean(0), c.std(0, ddof=1) / np.sqrt(c.shape[0])
            a.plot(x, m, '-' if key == 'PureBO' else ls, color=COL[key], lw=2, label=f'{LAB[key]} ({m[-1]:.3g})')
            a.fill_between(x, m - se, m + se, color=COL[key], alpha=0.18, lw=0)
        a.axvline(n0 + 0.5, color='0.7', ls=':'); a.set_xlim(n0 - 0.5, n + 0.5); a.set_xlabel('Evaluation')
        a.set_title(f'Convergence ($K = {K}$)'); a.grid(alpha=0.2); a.legend(fontsize=8)
        lo = min(C[k][:, n0:].mean(0).min() for k in C); hi = max(C[k][:, n0:].mean(0).max() for k in C)
        a.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    ax[0].set_ylabel(YLAB[problem])
    order = ['PureBO', 'NoRAG_K10', 'HNSW_K10', 'HRRRF_K10', 'NoRAG_K20', 'HNSW_K20', 'HRRRF_K20']
    data = [C[k][:, -1] for k in order]
    bp = ax[2].boxplot(data, patch_artist=True, widths=0.6, medianprops=dict(color='k', lw=2))
    for patch, k in zip(bp['boxes'], order):
        patch.set_facecolor(COL[k.split('_')[0]]); patch.set_alpha(0.6)
    ax[2].scatter(range(1, 8), [d.mean() for d in data], marker='D', color='k', zorder=3, s=28)
    ax[2].set_xticklabels([LAB[k.split('_')[0]] + ('\n$K$=' + k.split('_K')[1] if '_K' in k else '') for k in order])
    ax[2].set_ylabel(YLAB[problem]); ax[2].set_title('Final values'); ax[2].grid(axis='y', alpha=0.2)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, f'fig_{problem}.pdf')); plt.close(fig)
    print('saved', f'fig_{problem}.pdf')
