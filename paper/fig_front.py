"""Figure: three-objective front of standard / IBP / noise training (MO-1) and certificate reliability under shift (VO-1/VO-2).
Run from repo root: python -P conferences/AAAI_2027_MultiRobust/A_certificates__trust_fades_under_shift/fig_front.py"""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..'))
R = json.load(open(os.path.join(ROOT, 'results', 'mo1.json'))); V1 = json.load(open(os.path.join(ROOT, 'results', 'vo1.json'))); V2 = json.load(open(os.path.join(ROOT, 'results', 'vo2.json')))
ext = lambda r: (r['nih_pneu']['auc'] + r['nih_cons']['auc']) / 2
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=.45))
cm = plt.cm.viridis
for kind, vals, mk in (('ibp', (0, .5, 1, 2, 4, 8), 'o'), ('noise', (2, 4, 8, 16, 32), 's')):
    for j, v in enumerate(vals):
        rr = [R[f'{kind}_{v}_s{s}'] for s in range(3)]; xi = np.mean([r['internal']['auc'] for r in rr]); xe = np.mean([ext(r) for r in rr]); ce = np.mean([r['cert2_internal'] for r in rr])
        col = 'k' if (kind == 'ibp' and v == 0) else (cm(ce / .8) if kind == 'ibp' else '#d95f02')
        ax[0].plot(xi, xe, mk, color=col, mfc=col if kind == 'ibp' else 'none', ms=6)
        if kind == 'ibp' and v > 0: ax[0].annotate(f'{v:g}', (xi, xe), fontsize=6, xytext=(3, 2), textcoords='offset points')
ax[0].plot([], [], 'ko', label='standard'); ax[0].plot([], [], 'o', color=cm(.8), label='IBP ($\\epsilon$/255)'); ax[0].plot([], [], 's', color='#d95f02', mfc='none', label='noise aug.')
ax[0].legend(fontsize=6, loc='upper left'); ax[0].set_xlabel('internal AUROC', fontsize=7); ax[0].set_ylabel('external (NIH) AUROC', fontsize=7); ax[0].tick_params(labelsize=6)
ax[0].set_title('(a) 3 objectives (colour: certified acc.)', fontsize=7)
# (b) wrong among certified vs uncertified, internal vs external (VO-1, eps 2/255)
labs, wc, wu = [], [], []
for site, nm in (('internal', 'internal'), ('nih_pneu', 'NIH pneu.'), ('nih_cons', 'NIH cons.')):
    a = []
    for m in ('ibp2', 'ibp4'):
        for s in range(3):
            e = V1[f'{m}_s{s}'][site]['2']; err = 1 - e['acc']; cr = e['cert_rate']; w = e['wrong_among_cert']; a.append((w, (err - cr * w) / (1 - cr)))
    a = np.mean(a, 0); labs.append(nm); wc.append(a[0]); wu.append(a[1])
x = np.arange(3); ax[1].bar(x - .18, wc, .36, label='certified', color=cm(.6)); ax[1].bar(x + .18, wu, .36, label='not certified', color='#bbbbbb')
ax[1].set_xticks(x); ax[1].set_xticklabels(labs, fontsize=6); ax[1].set_ylabel('error rate', fontsize=7); ax[1].tick_params(labelsize=6); ax[1].legend(fontsize=6)
ax[1].set_title('(b) error given certified? ($\\epsilon$=2/255)', fontsize=7)
# (c) correctness AUROC of radius vs confidence (VO-2)
ib = [f'{n}_s{s}' for n in ('ibp2', 'ibp4') for s in range(3)]
for j, (site, nm) in enumerate((('internal', 'internal'), ('nih_pneu', 'NIH pneu.'), ('nih_cons', 'NIH cons.'))):
    r = np.mean([V2[m][site]['auc_radius'] for m in ib]); c = np.mean([V2[m][site]['auc_conf'] for m in ib])
    ax[2].bar(j - .18, r, .36, color=cm(.6), label='certified radius' if j == 0 else None); ax[2].bar(j + .18, c, .36, color='#7570b3', label='softmax conf.' if j == 0 else None)
ax[2].axhline(.5, color='k', lw=.5, ls='--'); ax[2].set_ylim(.4, .85); ax[2].set_xticks(range(3)); ax[2].set_xticklabels(labs, fontsize=6); ax[2].tick_params(labelsize=6)
ax[2].set_ylabel('AUROC for "prediction correct"', fontsize=7); ax[2].legend(fontsize=6); ax[2].set_title('(c) reliability signal', fontsize=7)
fig.savefig(os.path.join(HERE, 'fig_front.pdf'), bbox_inches='tight'); print('ok')
