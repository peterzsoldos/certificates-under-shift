"""Generates tab_main.tex, tab_rel.tex and numbers.txt for paper A directly from results/*.json (no hand-copied numbers).
Run from repo root: python -P conferences/AAAI_2027_MultiRobust/A_certificates__trust_fades_under_shift/gen_tables.py"""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..')); L = lambda f: json.load(open(os.path.join(ROOT, 'results', f)))
M1, V1, V2, M3 = L('mo1.json'), L('vo1.json'), L('vo2.json'), L('mo3.json')
M2 = L('mo2b.json') if os.path.exists(os.path.join(ROOT, 'results', 'mo2b.json')) else {}
S = range(3); mean = lambda a: float(np.nanmean(a))
BS = chr(92)                                                           # backslash, to keep LaTeX strings readable
f3 = lambda x: '--' if x is None or (isinstance(x, float) and np.isnan(x)) else (f'{x:.3f}'.lstrip('0') if x < 1 else f'{x:.3f}')
f2 = lambda x: '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{100 * x:.0f}{BS}%'


def have(R, keys): return all(k in R for k in keys)


# ---- objectives (id, shift, cert@2/255) per recipe ----
def xray(key):
    R = [M1[f'{key}_s{s}'] for s in S]; return (mean([r['internal']['auc'] for r in R]), mean([(r['nih_pneu']['auc'] + r['nih_cons']['auc']) / 2 for r in R]), mean([r['cert2_internal'] for r in R]))
def path(key):
    R = [M3[f'{key}_s{s}'] for s in S]; return (mean([r['id_auc'] for r in R]), mean([r['te_auc'] for r in R]), mean([r['cert2'] for r in R]))
def cifar(key):
    if not have(M2, [f'{key}_s{s}' for s in S]): return (None, None, None)
    R = [M2[f'{key}_s{s}'] for s in S]; return (mean([r['clean'] for r in R]), mean([r['mCA_nn'] for r in R]), mean([r['cert2'] for r in R]))
def best_noise(fn, keys, i=1):
    c = [(fn(k), k) for k in keys]; c = [x for x in c if x[0][1] is not None]; return max(c, key=lambda x: x[0][i]) if c else ((None, None, None), None)
def sd3(kind, key):                                                    # seed-to-seed standard deviation of (in-dist., shift, certified)
    try:
        if kind == 'x': R = [M1[f'{key}_s{s}'] for s in S]; v = ([r['internal']['auc'] for r in R], [(r['nih_pneu']['auc'] + r['nih_cons']['auc']) / 2 for r in R], [r['cert2_internal'] for r in R])
        elif kind == 'p': R = [M3[f'{key}_s{s}'] for s in S]; v = ([r['id_auc'] for r in R], [r['te_auc'] for r in R], [r['cert2'] for r in R])
        else: R = [M2[f'{key}_s{s}'] for s in S]; v = ([r['clean'] for r in R], [r['mCA_nn'] for r in R], [r['cert2'] for r in R])
        return [float(np.std(x, ddof=1)) for x in v]
    except KeyError: return [None, None, None]


TO = '$' + BS + 'to$'
SET = [('Chest X-ray ' + TO + ' NIH', xray, 'x', 'ibp_0', 'ibp_2', ['noise_2', 'noise_4', 'noise_8', 'noise_16', 'noise_32'], 'AUROC'),
       ('Pathology, hospital 2', path, 'p', 'ibp_0', 'ibp_2', ['noise_8', 'noise_16'], 'AUROC'),
       ('CIFAR-10 ' + TO + ' -10-C', cifar, 'c', 'ibp_0', 'ibp_2', ['noise_8', 'noise_16'], 'accuracy')]
rows = []; N = {}
for name, fn, kind, std, ibp, noises, met in SET:
    bn, bk = best_noise(fn, noises); keys = [std, ibp, bk]
    rows.append((name, met, [('standard', fn(std)), ('IBP 2/255', fn(ibp)), (f'noise ({bk.split("_")[1]}/255)' if bk else 'noise', bn)], [sd3(kind, k) if k else [None] * 3 for k in keys]))
    N[name] = {lab: v for lab, v in rows[-1][2]}
cell = lambda m, sd: f3(m) if (sd is None or m is None) else f3(m) + '{' + BS + 'scriptsize$' + BS + 'pm$' + f3(sd) + '}'
with open(os.path.join(HERE, 'tab_main.tex'), 'w') as f:
    f.write(BS + 'begin{tabular}{llccc}' + BS + 'toprule\n setting & training & in-dist. & shift & certified' + BS + BS + '\n' + BS + 'midrule\n')
    for i, (name, met, rr, sds) in enumerate(rows):
        for j, (lab, v) in enumerate(rr):
            f.write((BS + 'multirow{3}{*}{' + name + '}' if j == 0 else '') + f' & {lab} & {cell(v[0], sds[j][0])} & {cell(v[1], sds[j][1])} & {cell(v[2], sds[j][2])}' + BS + BS + '\n')
        f.write(BS + 'midrule\n' if i < len(rows) - 1 else '')
    f.write(BS + 'bottomrule' + BS + 'end{tabular}\n')

# ---- reliability of IBP 2/255 models ----
def gap(e_c, e_u): return e_u - e_c
rel = {}
R = [V1[f'ibp2_s{s}'] for s in S]; vo2 = [V2[f'ibp2_s{s}'] for s in S]
def xr(site):
    a = []
    for r in R:
        e = r[site]['2']; err = 1 - e['acc']; cr = e['cert_rate']; w = e['wrong_among_cert']; a.append((w, (err - cr * w) / (1 - cr) if cr < 1 else np.nan, cr))
    return np.nanmean(a, 0)
sh = (xr('nih_pneu') + xr('nih_cons')) / 2; idd = xr('internal')
XR, PA, CI = SET[0][0], SET[1][0], SET[2][0]
rel[XR] = dict(id=(idd[0], idd[1]), sh=(sh[0], sh[1]), cr_sh=sh[2], auc_id=(mean([v['internal']['auc_radius'] for v in vo2]), mean([v['internal']['auc_conf'] for v in vo2])),
               auc_sh=(mean([(v['nih_pneu']['auc_radius'] + v['nih_cons']['auc_radius']) / 2 for v in vo2]), mean([(v['nih_pneu']['auc_conf'] + v['nih_cons']['auc_conf']) / 2 for v in vo2])))
r3 = [M3[f'ibp_2_s{s}'] for s in S]
rel[PA] = dict(id=(mean([r['rel_id']['err_cert'] for r in r3]), mean([r['rel_id']['err_uncert'] for r in r3])), sh=(mean([r['rel_te']['err_cert'] for r in r3]), mean([r['rel_te']['err_uncert'] for r in r3])),
               cr_sh=mean([r['rel_te']['cert_rate'] for r in r3]), auc_id=(mean([r['rel_id']['auc_radius'] for r in r3]), mean([r['rel_id']['auc_conf'] for r in r3])),
               auc_sh=(mean([r['rel_te']['auc_radius'] for r in r3]), mean([r['rel_te']['auc_conf'] for r in r3])))
if have(M2, [f'ibp_2_s{s}' for s in S]):
    r2 = [M2[f'ibp_2_s{s}'] for s in S]
    rel[CI] = dict(id=(mean([r['rel_clean']['err_cert'] for r in r2]), mean([r['rel_clean']['err_uncert'] for r in r2])), sh=(mean([r['rel_corr']['err_cert'] for r in r2]), mean([r['rel_corr']['err_uncert'] for r in r2])),
                   cr_sh=mean([r['rel_corr']['cert_rate'] for r in r2]), auc_id=(mean([r['rel_clean']['auc_radius'] for r in r2]), mean([r['rel_clean']['auc_conf'] for r in r2])),
                   auc_sh=(mean([r['rel_corr']['auc_radius'] for r in r2]), mean([r['rel_corr']['auc_conf'] for r in r2])))
ARROW = '$' + BS + 'to$'
with open(os.path.join(HERE, 'tab_rel.tex'), 'w') as f:
    f.write(BS + 'begin{tabular}{lcccccc}' + BS + 'toprule\n & ' + BS + 'multicolumn{2}{c}{in-distribution} & ' + BS + 'multicolumn{2}{c}{under shift} & & ' + BS + BS + '\n' + BS + 'cmidrule(lr){2-3}' + BS + 'cmidrule(lr){4-5}\n setting & cert. & uncert. & cert. & uncert. & $' + BS + 'rho$ & radius AUROC' + BS + BS + '\n' + BS + 'midrule\n')
    for name in (XR, PA, CI):
        d = rel.get(name)
        if d is None: f.write(f'{name} & -- & -- & -- & -- & -- & --' + BS + BS + '\n'); continue
        g_id, g_sh = gap(*d['id']), gap(*d['sh']); d['rho'] = g_sh / g_id
        f.write(f"{name} & {f2(d['id'][0])} & {f2(d['id'][1])} & {f2(d['sh'][0])} & {f2(d['sh'][1])} & {d['rho']:.2f} & {d['auc_id'][0]:.2f}{ARROW}{d['auc_sh'][0]:.2f}" + BS + BS + '\n')
    f.write(BS + 'bottomrule' + BS + 'end{tabular}\n')
with open(os.path.join(HERE, 'numbers.txt'), 'w') as f:
    for name, v in N.items(): f.write(f'{name}: ' + '; '.join(f'{k}: ' + ' / '.join(f3(x) for x in t) for k, t in v.items()) + '\n')
    for name, d in rel.items():
        f.write(f"{name}: err cert/uncert ID {d['id'][0]:.3f}/{d['id'][1]:.3f}, shift {d['sh'][0]:.3f}/{d['sh'][1]:.3f}, cert-rate shift {d['cr_sh']:.3f}, rho {d.get('rho', float('nan')):.3f}, "
                f"radius AUROC {d['auc_id'][0]:.3f}->{d['auc_sh'][0]:.3f}, conf AUROC {d['auc_id'][1]:.3f}->{d['auc_sh'][1]:.3f}\n")
print(open(os.path.join(HERE, 'numbers.txt')).read())
