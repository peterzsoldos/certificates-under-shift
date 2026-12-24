"""PS-3 (PREREGISTRATION.md): certificate retention vs retained accuracy over all CIFAR-10-C corruptions and severities (MO-2b IBP 2/255 models). GPU inference.
python -P ps3_cifar_sweep.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo2_cifar as M2
from scipy.stats import spearmanr
OUT = os.path.join(ROOT, 'results', 'ps3.json'); NOISE = ['gaussian_noise', 'shot_noise', 'impulse_noise']; NIMG = 2000


if __name__ == '__main__':
    import torch
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda()
    yc = np.load(os.path.join(M2.CD, 'labels.npy')).astype(int); mo2b = json.load(open(os.path.join(ROOT, 'results', 'mo2b.json'))); nets = []
    for s in range(3):
        net = M2.make(); net.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo2b_models', f'ibp_2_s{s}.pt'))); net.eval(); nets.append(net)
    delta = [mo2b[f'ibp_2_s{s}']['rel_clean']['err_uncert'] - mo2b[f'ibp_2_s{s}']['rel_clean']['err_cert'] for s in range(3)]; acc_clean = float(np.mean([mo2b[f'ibp_2_s{s}']['rel_clean']['acc'] for s in range(3)]))
    res = dict(acc_clean=acc_clean, delta_id=delta, points=[])
    for c in M2.CORR:
        A = np.load(os.path.join(M2.CD, c + '.npy'))
        for sev in range(1, 6):
            lo = (sev - 1) * 10000; X = T(A[lo:lo + NIMG]); y = yc[lo:lo + NIMG]; rel = [M2.reliab(n, X, y) for n in nets]
            acc = float(np.mean([r['acc'] for r in rel])); rho = float(np.nanmean([(r['err_uncert'] - r['err_cert']) / d for r, d in zip(rel, delta)]))
            pt = dict(corruption=c, severity=sev, acc=acc, r=(acc - .1) / (acc_clean - .1), rho=rho, cert_rate=float(np.mean([r['cert_rate'] for r in rel])), noise=bool(c in NOISE)); res['points'].append(pt)
        print(c, [(p['severity'], round(p['acc'], 2), round(p['rho'], 2)) for p in res['points'] if p['corruption'] == c], flush=True)
    P = [p for p in res['points'] if not p['noise']]; res['R1_spearman'] = float(spearmanr([p['r'] for p in P], [p['rho'] for p in P])[0]); res['R1'] = bool(res['R1_spearman'] >= .7)
    ps1 = json.load(open(os.path.join(ROOT, 'results', 'ps1.json'))); Q = [dict(r=(p['acc'] - .5) / (.91 - .5), rho=p['rho']) for p in ps1['points'] if p['attained'] and p['kind'] != 'noise']
    res['R2_spearman'] = float(spearmanr([p['r'] for p in P] + [q['r'] for q in Q], [p['rho'] for p in P] + [q['rho'] for q in Q])[0]); res['R2'] = bool(res['R2_spearman'] >= .7)
    low = [p['rho'] for p in res['points'] if p['r'] <= .5]; res['R3_median_rho_r_le_half'] = float(np.median(low)) if low else None; res['n_low'] = len(low); res['R3'] = bool(low and np.median(low) <= .6)
    json.dump(res, open(OUT, 'w'), indent=1); print('R1 %.2f %s | R2 %.2f %s | R3 median rho %s (n=%d) %s' % (res['R1_spearman'], res['R1'], res['R2_spearman'], res['R2'], res['R3_median_rho_r_le_half'], len(low), res['R3']))
