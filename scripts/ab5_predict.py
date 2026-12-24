"""AB-5 (PREREGISTRATION.md): leave-one-setting-out forecast of certificate retention from retained accuracy (isotonic curve); real hospital shifts as out-of-sample tests. CPU.
python -P ab5_predict.py -> results/ab5.json"""
import os, json, numpy as np
from sklearn.isotonic import IsotonicRegression
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L = lambda f: json.load(open(os.path.join(ROOT, 'results', f)))
AB, P3, P1, V1, M3 = L('ab1.json'), L('ps3.json'), L('ps1.json'), L('vo1.json'), L('mo3.json')
S = {'cifar_cnn': [(p['r'], p['rho']) for p in P3['points'] if not p['noise']],
     'path_synth': [((p['acc'] - .5) / (.91 - .5), p['rho']) for p in P1['points'] if p['attained'] and p['kind'] != 'noise']}
for k in ('cifar_deep', 'cifar_mlp', 'blood_cnn', 'organ_cnn'): S[k] = [(p['r'], p['rho']) for p in AB[k]['points'] if not p['noise'] and not np.isnan(p['rho'])]
fit = lambda pts: IsotonicRegression(out_of_bounds='clip').fit(np.array([a for a, _ in pts]), np.array([b for _, b in pts]))
out = dict(loso={});
for k in S:
    tr = [p for j in S if j != k for p in S[j]]; iso = fit(tr); c = float(np.mean([b for _, b in tr])); te = np.array(S[k])
    mae = float(np.mean(np.abs(iso.predict(te[:, 0]) - te[:, 1]))); mae0 = float(np.mean(np.abs(c - te[:, 1]))); out['loso'][k] = dict(n=len(te), mae_iso=mae, mae_const=mae0, beats=bool(mae < mae0))
    print(k, len(te), 'MAE isotonic %.3f constant %.3f' % (mae, mae0))
mae_med = float(np.median([v['mae_iso'] for v in out['loso'].values()])); out['E1'] = bool(mae_med <= .12 and sum(v['beats'] for v in out['loso'].values()) >= 5); out['median_mae'] = mae_med
iso_all = fit([p for k in S for p in S[k]]); real = {}
# pathology hospital shift
a_real, rho_real = P1['a_real'], P1['rho_real']; real['pathology'] = dict(r=(a_real - .5) / (.91 - .5), rho=rho_real)
# chest X-ray hospital shift (IBP 2/255 models, certificates at 2/255): accuracy in dist and under shift, chance .5
rs, rr = [], []
for s in range(3):
    v = V1[f'ibp2_s{s}']; di = v['internal']['2']; ac_i = di['acc']; q_i = di['cert_rate']; wi = di['wrong_among_cert']; ei = 1 - ac_i; euc_i = (ei - q_i * wi) / (1 - q_i); d_id = euc_i - wi
    acc_s = np.mean([v[t]['2']['acc'] for t in ('nih_pneu', 'nih_cons')]); q_s = np.mean([v[t]['2']['cert_rate'] for t in ('nih_pneu', 'nih_cons')]); w_s = np.mean([v[t]['2']['wrong_among_cert'] for t in ('nih_pneu', 'nih_cons')])
    e_s = 1 - acc_s; euc_s = (e_s - q_s * w_s) / (1 - q_s); rs.append((acc_s - .5) / (ac_i - .5)); rr.append((euc_s - w_s) / d_id)
real['xray'] = dict(r=float(np.mean(rs)), rho=float(np.mean(rr)))
for k, v in real.items(): v['pred'] = float(iso_all.predict([v['r']])[0]); v['abs_err'] = abs(v['pred'] - v['rho']); print(k, {a: round(b, 3) for a, b in v.items()})
out['real'] = real; out['E2'] = bool(all(v['abs_err'] <= .15 for v in real.values())); print('E1', out['E1'], 'median MAE %.3f' % mae_med, '| E2', out['E2'])
json.dump(out, open(os.path.join(ROOT, 'results', 'ab5.json'), 'w'), indent=1)
