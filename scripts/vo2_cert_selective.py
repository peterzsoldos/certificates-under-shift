"""VO-2 (PREREGISTRATION.md): certified radius vs softmax confidence as correctness signals, internal vs NIH. GPU (small). python -P vo2_cert_selective.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
from sklearn.metrics import roc_auc_score
OUT = os.path.join(ROOT, 'results', 'vo2.json'); GRID = [0, .5, 1, 2, 3, 4, 6, 8, 12, 16]

def scores(net, X):
    import torch
    with torch.no_grad():
        lg = torch.cat([net(X[s:s + 200].cuda()).float().cpu() for s in range(0, len(X), 200)]); P = lg.argmax(1); pr = torch.softmax(lg, 1).max(1).values
        srt = lg.sort(1, descending=True).values; margin = srt[:, 0] - srt[:, 1]; rad = torch.zeros(len(X))
        for e in GRID[1:]:
            ok = []
            for s in range(0, len(X), 200):
                xb = X[s:s + 200].cuda(); p = P[s:s + 200].cuda(); lo, hi = CNN.ibp(net, (xb - e / 255).clamp(0, 1), (xb + e / 255).clamp(0, 1))
                lp = lo[torch.arange(len(p)), p]; h2 = hi.clone(); h2[torch.arange(len(p)), p] = -1e9; ok.append((lp > h2.max(1).values).cpu())
            ok = torch.cat(ok); rad = torch.where(ok & (rad == GRID[GRID.index(e) - 1]), torch.tensor(float(e)), rad)
    return P.numpy(), pr.numpy(), margin.numpy(), rad.numpy()

if __name__ == '__main__':
    import torch, torch.nn.functional as F
    D = np.load(os.path.join(ROOT, 'data', 'cxr', 'mer1_inputs.npz'))
    p = lambda a: F.interpolate(torch.from_numpy(np.repeat(a[:, None], 3, 1) / 255.0).float(), size=(64, 64), mode='area')
    Xtr, ytr = p(D['xtr']), D['ytr']; sets = dict(internal=(p(D['xin']), D['yin']), nih_pneu=(p(D['xe1']), D['ye1'].astype(int)), nih_cons=(p(D['xe2']), D['ye2'].astype(int)))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name, et in (('std', 0.0), ('ibp2', 2 / 255), ('ibp4', 4 / 255)):
        for seed in (0, 1, 2):
            key = f'{name}_s{seed}'
            if key in res: continue
            net = CNN.train(Xtr, ytr, 2, et, seed=seed); net.eval(); r = {}
            for k, (X, y) in sets.items():
                P, pr, mg, rad = scores(net, X); ok = (P == y).astype(int)
                au = lambda s: float(roc_auc_score(ok, s)) if 0 < ok.mean() < 1 else float('nan')
                r[k] = dict(acc=float(ok.mean()), auc_conf=au(pr), auc_margin=au(mg), auc_radius=au(rad + 1e-6 * mg), mean_radius=float(rad.mean()))
            res[key] = r; json.dump(res, open(OUT, 'w'), indent=1); print(key, {k: {a: round(b, 3) for a, b in v.items()} for k, v in r.items()}, flush=True)
            del net; torch.cuda.empty_cache()
    ib = [f'{n}_s{s}' for n in ('ibp2', 'ibp4') for s in range(3)]; dd = []
    for m in ib:
        for ext in ('nih_pneu', 'nih_cons'):
            dr = res[m]['internal']['auc_radius'] - res[m][ext]['auc_radius']; dc = res[m]['internal']['auc_conf'] - res[m][ext]['auc_conf']; dd.append(dr - dc)
    ext_rad = float(np.mean([res[m][e]['auc_radius'] for m in ib for e in ('nih_pneu', 'nih_cons')]))
    res['summary'] = dict(mean_extra_drop=float(np.mean(dd)), ext_radius_auc=ext_rad, V1=bool(np.mean(dd) >= 0.10), V2=bool(ext_rad <= 0.60)); json.dump(res, open(OUT, 'w'), indent=1); print(res['summary'])
