"""Paper A: tab_gen.tex (retention law across architectures and data) from results/ab1_stats.json, ps1.json, ps3.json, mo*.json. No hand-copied numbers.
Run from repo root: python -P conferences/AAAI_2027_MultiRobust/A_certificates__trust_fades_under_shift/gen_gen.py"""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..')); L = lambda f: json.load(open(os.path.join(ROOT, 'results', f)))
AB, P1, P3, M1, M2, M3 = L('ab1_stats.json'), L('ps1.json'), L('ps3.json'), L('mo1.json'), L('mo2b.json'), L('mo3.json')
S = range(3); m = lambda v: float(np.mean(v)); BS = chr(92)
d3 = lambda M, a, b, f: m([f(M[f'{a}_s{s}']) for s in S]) - m([f(M[f'{b}_s{s}']) for s in S])
sg = lambda x: ('+' if x > 0 else '$-$') + f'{abs(x):.2f}'
fx = lambda r: (r['nih_pneu']['auc'] + r['nih_cons']['auc']) / 2
rows = [('CIFAR-10-C', 'CNN (4 conv)', 10, P3['R1_spearman'], P3['R3_median_rho_r_le_half'], d3(M2, 'ibp_2', 'ibp_0', lambda r: r['mCA_nn']), 'main'),
        ('Pathology, synthetic', 'CNN (4 conv)', 2, P1['spearman_rho_acc'], None, d3(M3, 'ibp_2', 'ibp_0', lambda r: r['te_auc']), 'main'),
        ('Chest X-ray', 'CNN (4 conv)', 2, None, None, d3(M1, 'ibp_2', 'ibp_0', fx), 'main'),
        ('CIFAR-10-C', 'deep CNN (6 conv)', 10, AB['cifar_deep']['A1_spearman'], AB['cifar_deep']['A2_median_rho_r_le_half'], AB['cifar_deep']['A3_ibp2_minus_std'], 'new'),
        ('CIFAR-10-C', 'MLP (3 dense)', 10, AB['cifar_mlp']['A1_spearman'], AB['cifar_mlp']['A2_median_rho_r_le_half'], AB['cifar_mlp']['A3_ibp2_minus_std'], 'new'),
        ('BloodMNIST, synthetic', 'CNN (4 conv)', 8, AB['blood_cnn']['A1_spearman'], AB['blood_cnn']['A2_median_rho_r_le_half'], AB['blood_cnn']['A3_ibp2_minus_std'], 'new'),
        ('OrganAMNIST, synthetic', 'CNN (4 conv)', 11, AB['organ_cnn']['A1_spearman'], AB['organ_cnn']['A2_median_rho_r_le_half'], AB['organ_cnn']['A3_ibp2_minus_std'], 'new')]
f = lambda x: '--' if x is None else f'{x:.2f}'
with open(os.path.join(HERE, 'tab_gen.tex'), 'w') as o:
    o.write('\\begin{tabular}{llcccc}\\toprule\n shift series & network & classes & rank corr. & median $\\rho$ & IBP $-$ std.\\\\\n & & & ($\\rho$, retained acc.) & (acc. $\\le$ half) & (shift metric)\\\\\n\\midrule\n')
    for i, (a, b, k, sp, md, d, tag) in enumerate(rows):
        if i == 3: o.write('\\midrule\n')
        o.write(f'{a} & {b} & {k} & {f(sp)} & {f(md)} & {sg(d)}\\\\\n')
    o.write('\\bottomrule\\end{tabular}\n')
print(open(os.path.join(HERE, 'tab_gen.tex')).read())
