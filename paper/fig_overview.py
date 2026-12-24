"""Paper A figures. fig_overview.pdf: (a) the question, (b) the headline result (certificate retention vs retained accuracy, six settings + the real hospital shift).
fig_effect.pdf: change in accuracy under shift from certified training, seven settings.
Run from repo root: python -P conferences/AAAI_2027_MultiRobust/A_certificates__trust_fades_under_shift/fig_overview.py"""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..')); L = lambda f: json.load(open(os.path.join(ROOT, 'results', f)))
M1, M3, M2, P1, P3 = L('mo1.json'), L('mo3.json'), L('mo2b.json'), L('ps1.json'), L('ps3.json'); AB = L('ab1_stats.json'); AB1 = L('ab1.json')
S = range(3); m = lambda v: float(np.mean(v))
def shift(M, key, f): return m([f(M[f'{key}_s{s}']) for s in S])
fx = lambda r: (r['nih_pneu']['auc'] + r['nih_cons']['auc']) / 2; fp = lambda r: r['te_auc']; fc = lambda r: r['mCA_nn']
BLUE, GREEN, ORANGE, RED, GREY, TEAL = '#a6cee3', '#b2df8a', '#fdbf6f', '#e41a1c', '#666666', '#1b9e77'

# ---------------- overview: median retention with quartile band, and the two real hospital shifts
fig, c = plt.subplots(figsize=(4.6, 2.5)); AB5 = L('ab5.json')
pc = [p for p in P3['points'] if not p['noise']]; pa = [p for p in P1['points'] if p['attained'] and p['kind'] != 'noise']; rr = lambda p: (p['acc'] - .5) / (.91 - .5)
NEW = [p for k in ('blood_cnn', 'organ_cnn', 'cifar_mlp', 'cifar_deep') for p in AB1[k]['points'] if not p['noise'] and not np.isnan(p['rho'])]
X = np.array([p['r'] for p in pc] + [p['r'] for p in NEW] + [rr(p) for p in pa]); Y = np.array([p['rho'] for p in pc] + [p['rho'] for p in NEW] + [p['rho'] for p in pa])
edges = [-.15, .2, .4, .6, .8, 1.2]; xm, q1s, mds, q3s = [], [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    mk = (X > lo) & (X <= hi); q1, md, q3 = np.percentile(Y[mk], [25, 50, 75]); xm.append(float(np.median(X[mk]))); q1s.append(q1); mds.append(md); q3s.append(q3)
c.axhspan(-.25, 0, color='#f3f3f3', lw=0, zorder=0); c.axhline(1, color='#999999', lw=.8, ls=':', zorder=1)
c.fill_between(xm, q1s, q3s, color='#1b6ca8', alpha=.18, lw=0, zorder=2); c.plot(xm, mds, '-o', color='#1b6ca8', ms=4.5, lw=2, zorder=3)
rx, rp = AB5['real']['xray'], AB5['real']['pathology']
c.scatter([rx['r'], rp['r']], [rx['rho'], rp['rho']], s=110, color='#d62728', marker='*', zorder=5, edgecolor='white', linewidth=.6)
c.annotate('pathology\nhospital', (rp['r'], rp['rho']), xytext=(-.1, .62), fontsize=8.2, color='#d62728', ha='left', va='center', arrowprops=dict(arrowstyle='-', color='#d62728', lw=.7))
c.annotate('chest X-ray\nhospital', (rx['r'], rx['rho']), xytext=(.3, .06), fontsize=8.2, color='#d62728', ha='left', va='center', arrowprops=dict(arrowstyle='-', color='#d62728', lw=.7))
c.text(1.06, 1.04, 'as informative as at home', fontsize=8, color='#555555', ha='right'); c.text(1.06, -.13, 'no information', fontsize=8, color='#555555', ha='right', va='center')
c.text(.52, .24, 'median and quartiles of 264\nshifted test sets', fontsize=8, color='#1b6ca8', ha='left', va='center')
c.set_xlim(-.12, 1.08); c.set_ylim(-.25, 1.15); c.set_yticks([0, .5, 1]); c.tick_params(labelsize=8.5); [c.spines[t].set_visible(False) for t in ('top', 'right')]
c.set_xlabel('accuracy left after the shift (share of above-chance accuracy)', fontsize=8.8); c.set_ylabel('certificate retention', fontsize=8.8)
fig.savefig(os.path.join(HERE, 'fig_overview.pdf'), bbox_inches='tight'); plt.close(fig)

# ---------------- fig_effect: IBP minus standard, seven settings
bars = [('Chest X-ray', shift(M1, 'ibp_2', fx) - shift(M1, 'ibp_0', fx)), ('Pathology', shift(M3, 'ibp_2', fp) - shift(M3, 'ibp_0', fp)), ('CIFAR-10 CNN', shift(M2, 'ibp_2', fc) - shift(M2, 'ibp_0', fc)),
        ('BloodMNIST', AB['blood_cnn']['A3_ibp2_minus_std']), ('OrganAMNIST', AB['organ_cnn']['A3_ibp2_minus_std']), ('CIFAR-10 MLP', AB['cifar_mlp']['A3_ibp2_minus_std']), ('CIFAR-10 deep CNN', AB['cifar_deep']['A3_ibp2_minus_std'])]
bars.sort(key=lambda t: -t[1]); fig, b = plt.subplots(figsize=(3.4, 2.5)); yy = np.arange(len(bars))[::-1]
b.barh(yy, [v for _, v in bars], .62, color=['#4daf4a' if v > .005 else '#b8b8b8' for _, v in bars]); b.axvline(0, color='k', lw=.6)
b.set_yticks(yy); b.set_yticklabels([n for n, _ in bars], fontsize=8.5); b.tick_params(axis='x', labelsize=8.5); b.set_xlabel('accuracy under shift: IBP minus standard', fontsize=8.5)
for y, (_, v) in zip(yy, bars): b.text(v + (.006 if v >= 0 else -.006), y, f'{v:+.2f}', va='center', ha='left' if v >= 0 else 'right', fontsize=8)
b.set_xlim(-.27, .11); [b.spines[s].set_visible(False) for s in ('top', 'right')]
fig.savefig(os.path.join(HERE, 'fig_effect.pdf'), bbox_inches='tight'); print('ok')
