"""MO-3 (PREREGISTRATION.md): standard / IBP / noise CNNs on Camelyon17-WILDS (32 px), test hospital 2. GPU. python -P mo3_camelyon.py"""
import os, sys, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
from sklearn.metrics import roc_auc_score
OUT = os.path.join(ROOT, 'results', 'mo3.json'); MD = os.path.join(ROOT, 'results', 'mo3_models'); CD = os.path.join(ROOT, 'data', 'cifar10c', 'CIFAR-10-C')
NCLS = 2
SETTINGS = [('ibp', e) for e in (0, 1, 2, 4, 8)] + [('noise', s) for s in (8, 16)]
CORR = ['gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
        'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression']; NOISE = CORR[:3]; GRID = [0, .5, 1, 2, 3, 4, 6, 8]


def make():
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                         nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, NCLS)).cuda()


def train(X, Y, kind, v, seed, ep=30, bs=128):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make(); opt = torch.optim.Adam(net.parameters(), 1e-3); n = len(X)
    steps = ep * (n // bs); k = 0
    for e in range(ep):
        p = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            j = torch.from_numpy(p[i:i + bs]).cuda(); xb = X[j]; yb = Y[j]
            if kind == 'noise': xb = (xb + v / 255 * torch.randn_like(xb)).clamp(0, 1)
            loss = F.cross_entropy(net(xb), yb)
            if kind == 'ibp' and v > 0:
                frac = min(1.0, max(0.0, (k / steps - 0.1) / 0.5)); eps = v / 255 * frac; kap = 1 - 0.5 * frac
                if eps > 0:
                    lo, hi = CNN.ibp(net, (xb - eps).clamp(0, 1), (xb + eps).clamp(0, 1)); oh = F.one_hot(yb, NCLS).bool()
                    loss = kap * loss + (1 - kap) * F.cross_entropy(torch.where(oh, lo, hi), yb)
            opt.zero_grad(); loss.backward(); opt.step(); k += 1
    return net


def predict(net, X):
    import torch
    with torch.no_grad(): return torch.cat([torch.softmax(net(X[s:s + 1000]), 1) for s in range(0, len(X), 1000)]).cpu().numpy()


def radius(net, X, P):
    import torch
    rad = torch.zeros(len(X), device='cuda'); pr = torch.from_numpy(P.argmax(1)).cuda()
    with torch.no_grad():
        for gi, e in enumerate(GRID[1:], 1):
            ok = []
            for s in range(0, len(X), 1000):
                xb = X[s:s + 1000]; p = pr[s:s + 1000]; lo, hi = CNN.ibp(net, (xb - e / 255).clamp(0, 1), (xb + e / 255).clamp(0, 1))
                lp = lo[torch.arange(len(p)), p]; h2 = hi.clone(); h2[torch.arange(len(p)), p] = -1e9; ok.append(lp > h2.max(1).values)
            ok = torch.cat(ok); rad = torch.where(ok & (rad == GRID[gi - 1]), torch.tensor(float(e), device='cuda'), rad)
    return rad.cpu().numpy()


def reliab(net, X, y):
    P = predict(net, X); ok = P.argmax(1) == y; r = radius(net, X, P); c = r >= 2
    au = lambda s: float(roc_auc_score(ok, s)) if 0 < ok.mean() < 1 else float('nan')
    return dict(acc=float(ok.mean()), cert_rate=float(c.mean()), err_cert=float((~ok[c]).mean()) if c.any() else float('nan'),
                err_uncert=float((~ok[~c]).mean()) if (~c).any() else float('nan'), auc_radius=au(r + 1e-6 * P.max(1)), auc_conf=au(P.max(1)))


def load_cam():
    import pandas as pd, torch, torch.nn.functional as Fn
    from PIL import Image
    cache = os.path.join(ROOT, 'results', 'mo3_data.npz')
    if os.path.exists(cache): Z = np.load(cache); return {k: Z[k] for k in Z.files}
    DD = os.path.join(ROOT, 'data', 'camelyon17'); M = pd.read_csv(os.path.join(DD, 'metadata.csv'), index_col=0); rng = np.random.default_rng(0)
    path = lambda r: os.path.join(DD, 'patches', f'patient_{r.patient:03d}_node_{r.node}', f'patch_patient_{r.patient:03d}_node_{r.node}_x_{r.x_coord}_y_{r.y_coord}.png')
    tr, idt = [], []
    for c in (0, 3, 4):
        d = M[M.center == c]; parts = [g.sample(min(len(g), 6000), random_state=int(rng.integers(1 << 30))) for _, g in d.groupby('tumor')]; d = pd.concat(parts).sample(frac=1, random_state=0)
        tr.append(d.iloc[:10000]); idt.append(d.iloc[10000:10000 + 667])
    te = M[M.center == 2].sample(20000, random_state=1)
    def imgs(D):
        X = np.stack([np.asarray(Image.open(path(r)).convert('RGB')) for r in D.itertuples()]).astype(np.float32) / 255
        X = Fn.interpolate(torch.from_numpy(X).permute(0, 3, 1, 2), size=32, mode='area').numpy(); return X.astype(np.float16), D.tumor.values.astype(np.int64)
    out = {}
    for k, D in (('tr', pd.concat(tr)), ('id', pd.concat(idt)), ('te', te)): out['x' + k], out['y' + k] = imgs(D)
    np.savez(cache, **out); return out


if __name__ == '__main__':
    import torch
    from sklearn.metrics import roc_auc_score as AUC
    os.makedirs(MD, exist_ok=True); res = json.load(open(OUT)) if os.path.exists(OUT) else {}; C = load_cam()
    T = lambda a: torch.from_numpy(a.astype(np.float32)).cuda()
    Xtr, Ytr = T(C['xtr']), torch.from_numpy(C['ytr']).cuda(); Xid, yid = T(C['xid']), C['yid']; Xte, yte = T(C['xte']), C['yte']
    for kind, v in SETTINGS:
        for seed in (0, 1, 2):
            key = f'{kind}_{v}_s{seed}'
            if key in res: continue
            t0 = time.time(); net = train(Xtr, Ytr, kind, v, seed); net.eval(); torch.save(net.state_dict(), os.path.join(MD, key + '.pt'))
            r = dict(id_auc=float(AUC(yid, predict(net, Xid)[:, 1])), te_auc=float(AUC(yte, predict(net, Xte)[:, 1])), cert2=float(CNN.cert(net, Xid, yid, 2 / 255)))
            r['rel_id'] = reliab(net, Xid, yid); r['rel_te'] = reliab(net, Xte[:4000], yte[:4000]); r['secs'] = time.time() - t0
            res[key] = r; json.dump(res, open(OUT, 'w'), indent=1); print(key, {a: (round(b, 3) if isinstance(b, float) else {c: round(d, 3) for c, d in b.items()}) for a, b in r.items()}, flush=True)
            del net; torch.cuda.empty_cache()
    agg = {f'{k}_{v}': {m: float(np.mean([res[f'{k}_{v}_s{s}'][m] for s in range(3)])) for m in ('id_auc', 'te_auc', 'cert2')} for k, v in SETTINGS}
    std = agg['ibp_0']; ibps = [k for k in agg if k.startswith('ibp_') and k != 'ibp_0']; noises = [k for k in agg if k.startswith('noise')]
    C1 = any(agg[k]['id_auc'] >= std['id_auc'] - .01 and agg[k]['te_auc'] >= std['te_auc'] + .02 for k in ibps)
    C2 = max(agg[k]['te_auc'] for k in ibps) >= max(agg[k]['te_auc'] for k in noises) + .01
    rel = [res[f'ibp_{e}_s{s}'] for e in (2, 4, 8) for s in range(3)]; gap = lambda d: d['err_uncert'] - d['err_cert']
    gi = np.nanmean([gap(r['rel_id']) for r in rel]); gt = np.nanmean([gap(r['rel_te']) for r in rel])
    dr = np.nanmean([r['rel_id']['auc_radius'] - r['rel_te']['auc_radius'] for r in rel]); dc = np.nanmean([r['rel_id']['auc_conf'] - r['rel_te']['auc_conf'] for r in rel])
    res['agg'] = agg; res['summary'] = dict(C1=bool(C1), C2=bool(C2), C3=bool(gt <= .5 * gi and abs(dr - dc) <= .05), gap_id=float(gi), gap_te=float(gt), drop_radius=float(dr), drop_conf=float(dc))
    json.dump(res, open(OUT, 'w'), indent=1)
    for k, a in agg.items(): print(k.ljust(9), {x: round(y, 3) for x, y in a.items()})
    print(res['summary'])
