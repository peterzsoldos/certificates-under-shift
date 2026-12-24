"""MO-1 (PREREGISTRATION.md): IBP-certified training vs noise augmentation vs standard, internal / external / certified objectives.
GPU (small). python -P mo1_pareto.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
from sklearn.metrics import roc_auc_score
OUT = os.path.join(ROOT, 'results', 'mo1.json')
SETTINGS = [('ibp', e) for e in (0, .5, 1, 2, 4, 8)] + [('noise', s) for s in (2, 4, 8, 16, 32)]


def train_noise(X, y, K, sigma, seed=0, ep=40):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = CNN.make(K); opt = torch.optim.Adam(net.parameters(), 1e-3); Y = torch.from_numpy(y).cuda(); n = len(X)
    for e in range(ep):
        p = rng.permutation(n)
        for i in range(0, n - 63, 64):
            j = p[i:i + 64]; xb = X[j].cuda(); xb = (xb + sigma * torch.randn_like(xb)).clamp(0, 1)
            loss = F.cross_entropy(net(xb), Y[j]); opt.zero_grad(); loss.backward(); opt.step()
    return net


def evaluate(net, X, y):
    import torch
    with torch.no_grad(): p = torch.cat([torch.softmax(net(X[s:s + 200].cuda()), 1)[:, 1].cpu() for s in range(0, len(X), 200)]).numpy()
    return dict(acc=float(((p > .5).astype(int) == y).mean()), auc=float(roc_auc_score(y, p)), pos_rate=float((p > .5).mean()))


if __name__ == '__main__':
    import torch, torch.nn.functional as F
    D = np.load(os.path.join(ROOT, 'data', 'cxr', 'mer1_inputs.npz'))
    p = lambda a: F.interpolate(torch.from_numpy(np.repeat(a[:, None], 3, 1) / 255.0).float(), size=(64, 64), mode='area')
    Xtr, ytr = p(D['xtr']), D['ytr']; sets = dict(internal=(p(D['xin']), D['yin']), nih_pneu=(p(D['xe1']), D['ye1'].astype(int)), nih_cons=(p(D['xe2']), D['ye2'].astype(int)))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for kind, v in SETTINGS:
        for seed in (0, 1, 2):
            key = f'{kind}_{v}_s{seed}'
            if key in res: continue
            net = CNN.train(Xtr, ytr, 2, v / 255, seed=seed) if kind == 'ibp' else train_noise(Xtr, ytr, 2, v / 255, seed=seed); net.eval()
            r = {k: evaluate(net, X, y) for k, (X, y) in sets.items()}; r['cert2_internal'] = CNN.cert(net, sets['internal'][0], sets['internal'][1], 2 / 255)
            res[key] = r; json.dump(res, open(OUT, 'w'), indent=1); print(key, {k: (v_ if isinstance(v_, float) else {a: round(b, 3) for a, b in v_.items()}) for k, v_ in r.items()}, flush=True)
            del net; torch.cuda.empty_cache()
    agg = {}
    for kind, v in SETTINGS:
        rr = [res[f'{kind}_{v}_s{s}'] for s in range(3)]; m = lambda f: float(np.mean([f(r) for r in rr]))
        agg[f'{kind}_{v}'] = dict(int_auc=m(lambda r: r['internal']['auc']), int_acc=m(lambda r: r['internal']['acc']), ext_auc=m(lambda r: (r['nih_pneu']['auc'] + r['nih_cons']['auc']) / 2),
                                  ext_acc=m(lambda r: (r['nih_pneu']['acc'] + r['nih_cons']['acc']) / 2), cert2=m(lambda r: r['cert2_internal']))
    std = agg['ibp_0']; best_ibp = max((agg[k] for k in agg if k.startswith('ibp_') and k != 'ibp_0'), key=lambda a: a['ext_auc']); best_noise = max((agg[k] for k in agg if k.startswith('noise')), key=lambda a: a['ext_auc'])
    res['agg'] = agg; res['C1'] = bool(best_ibp['ext_auc'] >= std['ext_auc'] + .03 and best_ibp['ext_auc'] >= best_noise['ext_auc'] + .02); res['C2'] = bool(agg['ibp_2']['ext_acc'] >= std['ext_acc'] + .05)
    json.dump(res, open(OUT, 'w'), indent=1)
    for k, a in agg.items(): print(k.ljust(10), {x: round(y, 3) for x, y in a.items()})
    print('C1', res['C1'], 'C2', res['C2'])
