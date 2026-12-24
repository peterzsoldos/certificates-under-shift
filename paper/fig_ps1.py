"""Paper A, Figure 2: certificate retention against the fraction of above-chance accuracy retained, for CIFAR-10-C (15 corruptions x 5 severities, PS-3), synthetic
corruptions of the pathology data (PS-1) and the real pathology hospital shift. Run from repo root: python -P conferences/AAAI_2027_MultiRobust/A_certificates__trust_fades_under_shift/fig_ps1.py"""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..'))
P1 = json.load(open(os.path.join(ROOT, 'results', 'ps1.json'))); P3 = json.load(open(os.path.join(ROOT, 'results', 'ps3.json')))
fig, ax = plt.subplots(figsize=(3.4, 2.7))
c = [p for p in P3['points'] if not p['noise']]; cn = [p for p in P3['points'] if p['noise']]
ax.scatter([p['r'] for p in c], [p['rho'] for p in c], s=9, color='#999999', label='CIFAR-10-C', zorder=2)
ax.scatter([p['r'] for p in cn], [p['rho'] for p in cn], s=9, color='#e41a1c', marker='x', label='CIFAR-10-C, additive noise', zorder=2)
pa = [p for p in P1['points'] if p['attained']]; f = lambda p: (p['acc'] - .5) / (.91 - .5)
ax.scatter([f(p) for p in pa if p['kind'] != 'noise'], [p['rho'] for p in pa if p['kind'] != 'noise'], s=22, color='#377eb8', marker='D', label='pathology, synthetic', zorder=3)
ax.scatter([f(p) for p in pa if p['kind'] == 'noise'], [p['rho'] for p in pa if p['kind'] == 'noise'], s=22, color='#e41a1c', marker='D', label='pathology, additive noise', zorder=3)
ax.scatter([(P1['a_real'] - .5) / (.91 - .5)], [P1['rho_real']], s=90, color='k', marker='*', label='pathology, real hospital shift', zorder=4)
ax.axhline(0, color='k', lw=.4); ax.axhline(1, color='k', lw=.4, ls=':')
ax.set_xlabel('fraction of above-chance accuracy retained', fontsize=7); ax.set_ylabel('certificate retention $\\rho$', fontsize=7); ax.tick_params(labelsize=6)
ax.legend(fontsize=5.3, loc='lower right', framealpha=.9); ax.set_xlim(-.12, 1.1)
fig.savefig(os.path.join(HERE, 'fig_ps1.pdf'), bbox_inches='tight'); print('ok')
