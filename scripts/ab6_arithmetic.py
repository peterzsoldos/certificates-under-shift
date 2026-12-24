"""AB-6 (PREREGISTRATION.md WEAK-1): how much of the retention loss is arithmetic (Proposition 1)? CPU, existing results. python -P ab6_arithmetic.py -> results/ab6.json"""
import os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L = lambda f: json.load(open(os.path.join(ROOT, 'results', f)))
AB, P3, P1, M2, M3 = L('ab1.json'), L('ps3.json'), L('ps1.json'), L('mo2b.json'), L('mo3.json')
def rmax(e, q, did):
    d = e / (1 - q) if e <= 1 - q else (1 - e) / q
    return d / did
pts = []                                                              # (setting, r, rho, rho_max, q, e)
did = float(np.mean(P3['delta_id']))
for p in P3['points']:
    if p['noise']: continue
    pts.append(('cifar_cnn', p['r'], p['rho'], rmax(1 - p['acc'], p['cert_rate'], did), p['cert_rate'], 1 - p['acc']))
for k in ('cifar_deep', 'cifar_mlp', 'blood_cnn', 'organ_cnn'):
    did = float(np.mean(list(AB[k]['delta_id'].values())))
    for p in AB[k]['points']:
        if p['noise'] or np.isnan(p['rho']): continue
        pts.append((k, p['r'], p['rho'], rmax(1 - p['acc_ibp2'], p['cert_rate'], did), p['cert_rate'], 1 - p['acc_ibp2']))
did = float(np.mean(P1['delta_id']))
for p in P1['points']:
    if p['attained'] and p['kind'] != 'noise': pts.append(('path_synth', (p['acc'] - .5) / (.91 - .5), p['rho'], rmax(1 - p['acc'], p['cert_rate'], did), p['cert_rate'], 1 - p['acc']))
r3 = [M3[f'ibp_2_s{s}'] for s in range(3)]; q = float(np.mean([x['rel_te']['cert_rate'] for x in r3])); e = 1 - float(np.mean([x['rel_te']['acc'] for x in r3])); did = float(np.mean(P1['delta_id']))
real = dict(r=(1 - e - .5) / (.91 - .5), rho=P1['rho_real'], rho_max=rmax(e, q, did), q=q, e=e); print('real pathology shift', {k: round(v, 3) for k, v in real.items()})
rho = np.array([p[2] for p in pts]); rm = np.array([p[3] for p in pts]); r = np.array([p[1] for p in pts]); low = r <= .5
out = dict(n=len(pts), n_low=int(low.sum()), median_rho_low=float(np.median(rho[low])), median_rhomax_low=float(np.median(rm[low])), ratio_low=float(np.median(rho[low]) / np.median(rm[low])),
           median_rho_all=float(np.median(rho)), median_rhomax_all=float(np.median(rm)), median_q_low=float(np.median([p[4] for p, l in zip(pts, low) if l])), real=real)
out['G1'] = bool(out['ratio_low'] >= .8); out['per_setting'] = {s: dict(n=sum(1 for p in pts if p[0] == s and p[1] <= .5), rho=float(np.median([p[2] for p in pts if p[0] == s and p[1] <= .5])) if any(p[0] == s and p[1] <= .5 for p in pts) else None,
                                                        rho_max=float(np.median([p[3] for p in pts if p[0] == s and p[1] <= .5])) if any(p[0] == s and p[1] <= .5 for p in pts) else None) for s in {p[0] for p in pts}}
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k not in ('real', 'per_setting')}); print(out['per_setting'])
json.dump(out, open(os.path.join(ROOT, 'results', 'ab6.json'), 'w'), indent=1)
