"""Paper A figure 2 (bottom row only since 2026-11-21): error of certified vs uncertified predictions. Old docstring: three settings. Top: in-distribution vs shift metric per training setting (mean of 3 seeds; colour = certified acc).
Bottom: error among certified vs uncertified predictions (IBP eps 2/255), in-distribution vs shift. Run from repo root."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..')); L = lambda f: json.load(open(os.path.join(ROOT, 'results', f)))
M1, V1, M2, M3 = L('mo1.json'), L('vo1.json'), L('mo2b.json'), L('mo3.json')
cm = plt.cm.viridis
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=.38))
def front(a, pts, title, xl, yl):
    for kind, v, xi, xe, ce in pts:
        col = 'k' if (kind == 'ibp' and v == 0) else (cm(min(ce / .8, 1)) if kind == 'ibp' else '#d95f02')
        a.plot(xi, xe, 'o' if kind == 'ibp' else 's', color=col, mfc=col if kind == 'ibp' else 'none', ms=5)
        if kind == 'ibp' and v > 0: a.annotate(f'{v:g}', (xi, xe), fontsize=7.6, xytext=(2, 2), textcoords='offset points')
    a.set_title(title, fontsize=8.9); a.set_xlabel(xl, fontsize=8.4); a.set_ylabel(yl, fontsize=8.4); a.tick_params(labelsize=7.6)
m = lambda R, k, f: float(np.mean([f(R[f'{k}_s{s}']) for s in range(3)]))
p1 = [(kd, v, m(M1, f'{kd}_{v}', lambda r: r['internal']['auc']), m(M1, f'{kd}_{v}', lambda r: (r['nih_pneu']['auc'] + r['nih_cons']['auc']) / 2), m(M1, f'{kd}_{v}', lambda r: r['cert2_internal']))
      for kd, vs in (('ibp', (0, .5, 1, 2, 4, 8)), ('noise', (2, 4, 8, 16, 32))) for v in vs]
p3 = [(kd, v, m(M3, f'{kd}_{v}', lambda r: r['id_auc']), m(M3, f'{kd}_{v}', lambda r: r['te_auc']), m(M3, f'{kd}_{v}', lambda r: r['cert2'])) for kd, vs in (('ibp', (0, 1, 2, 4, 8)), ('noise', (8, 16))) for v in vs]
p2 = [(kd, v, m(M2, f'{kd}_{v}', lambda r: r['clean']), m(M2, f'{kd}_{v}', lambda r: r['mCA_nn']), m(M2, f'{kd}_{v}', lambda r: r['cert2'])) for kd, vs in (('ibp', (0, 1, 2, 4, 8)), ('noise', (8, 16))) for v in vs]
def bars(a, pairs, title):
    x = np.arange(2); w = .36
    a.bar(x - w / 2, [p[0] for p in pairs], w, color=cm(.6), label='certified'); a.bar(x + w / 2, [p[1] for p in pairs], w, color='#bbbbbb', label='not certified')
    a.set_xticks(x); a.set_xticklabels(['in-dist.', 'shift'], fontsize=8.4); a.set_ylim(0, .8); a.set_ylabel('error rate', fontsize=8.4); a.tick_params(labelsize=7.6); a.set_title(title, fontsize=8.9)
def vo1(site):
    a = []
    for s in range(3):
        e = V1[f'ibp2_s{s}'][site]['2']; err = 1 - e['acc']; cr = e['cert_rate']; w = e['wrong_among_cert']; a.append((w, (err - cr * w) / (1 - cr)))
    return np.mean(a, 0)
bars(ax[0], [vo1('internal'), (vo1('nih_pneu') + vo1('nih_cons')) / 2], '(a) Chest X-ray')
r3 = [M3[f'ibp_2_s{s}'] for s in range(3)]; bars(ax[1], [(np.mean([r['rel_id']['err_cert'] for r in r3]), np.mean([r['rel_id']['err_uncert'] for r in r3])), (np.mean([r['rel_te']['err_cert'] for r in r3]), np.mean([r['rel_te']['err_uncert'] for r in r3]))], '(b) Pathology')
r2 = [M2[f'ibp_2_s{s}'] for s in range(3)]; bars(ax[2], [(np.mean([r['rel_clean']['err_cert'] for r in r2]), np.mean([r['rel_clean']['err_uncert'] for r in r2])), (np.mean([r['rel_corr']['err_cert'] for r in r2]), np.mean([r['rel_corr']['err_uncert'] for r in r2]))], '(c) CIFAR-10 (corruptions)')
ax[0].legend(fontsize=7.6, loc='upper left')
fig.savefig(os.path.join(HERE, 'fig_three.pdf'), bbox_inches='tight'); print('ok')
