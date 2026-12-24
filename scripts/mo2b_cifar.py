"""MO-2b (PREREGISTRATION.md; MO-2 + crop/flip augmentation, 40 epochs): standard / IBP / noise-augmented CNNs on CIFAR-10, evaluated on CIFAR-10-C with certificate reliability.
GPU (small). python -P mo2_cifar.py   (resumes; results/mo2.json, models in results/mo2_models/)"""
import os, sys, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
from sklearn.metrics import roc_auc_score
OUT = os.path.join(ROOT, 'results', 'mo2b.json'); MD = os.path.join(ROOT, 'results', 'mo2b_models'); CD = os.path.join(ROOT, 'data', 'cifar10c', 'CIFAR-10-C')
SETTINGS = [('ibp', e) for e in (0, 1, 2, 4, 8)] + [('noise', s) for s in (8, 16)]
CORR = ['gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
        'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression']; NOISE = CORR[:3]; GRID = [0, .5, 1, 2, 3, 4, 6, 8]


def make():
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                         nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, 10)).cuda()


def augment(xb, g):
    import torch, torch.nn.functional as F
    B = xb.shape[0]; p = F.pad(xb, (4, 4, 4, 4), mode='reflect'); i = torch.randint(0, 9, (B,), generator=g, device=xb.device); j = torch.randint(0, 9, (B,), generator=g, device=xb.device)
    ar = torch.arange(32, device=xb.device); rows = (i[:, None] + ar[None])[:, None, :, None].expand(B, 3, 32, 40); out = p.gather(2, rows)
    cols = (j[:, None] + ar[None])[:, None, None, :].expand(B, 3, 32, 32); out = out.gather(3, cols)
    flip = torch.rand(B, generator=g, device=xb.device) < .5; return torch.where(flip[:, None, None, None], out.flip(3), out)


def train(X, Y, kind, v, seed, ep=40, bs=128):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make(); opt = torch.optim.Adam(net.parameters(), 1e-3); n = len(X)
    steps = ep * (n // bs); k = 0; g = torch.Generator(device='cuda').manual_seed(seed)
    for e in range(ep):
        p = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            j = torch.from_numpy(p[i:i + bs]).cuda(); xb = augment(X[j], g); yb = Y[j]
            if kind == 'noise': xb = (xb + v / 255 * torch.randn_like(xb)).clamp(0, 1)
            loss = F.cross_entropy(net(xb), yb)
            if kind == 'ibp' and v > 0:
                frac = min(1.0, max(0.0, (k / steps - 0.1) / 0.5)); eps = v / 255 * frac; kap = 1 - 0.5 * frac
                if eps > 0:
                    lo, hi = CNN.ibp(net, (xb - eps).clamp(0, 1), (xb + eps).clamp(0, 1)); oh = F.one_hot(yb, 10).bool()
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


if __name__ == '__main__':
    import torch
    os.makedirs(MD, exist_ok=True); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    tr = np.load(os.path.join(ROOT, 'data', 'cifar', 'c10_np.npz')); te = np.load(os.path.join(ROOT, 'data', 'cifar', 'test.npz'))
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda()
    Xtr, Ytr = T(tr['x']), torch.from_numpy(tr['y'].astype(np.int64)).cuda(); Xte, yte = T(te['x']), te['y'].astype(int)
    yc = np.load(os.path.join(CD, 'labels.npy')).astype(int)
    for kind, v in SETTINGS:
        for seed in (0, 1, 2):
            key = f'{kind}_{v}_s{seed}'
            if key in res: continue
            t0 = time.time(); net = train(Xtr, Ytr, kind, v, seed); net.eval(); torch.save(net.state_dict(), os.path.join(MD, key + '.pt'))
            r = dict(clean=float((predict(net, Xte).argmax(1) == yte).mean()), cert2=float(CNN.cert(net, Xte, yte, 2 / 255)), corr={})
            for c in CORR:
                A = np.load(os.path.join(CD, c + '.npy'))
                for sev in range(5):
                    r['corr'][f'{c}_{sev + 1}'] = float((predict(net, T(A[sev * 10000:(sev + 1) * 10000])).argmax(1) == yc[sev * 10000:(sev + 1) * 10000]).mean())
            r['mCA'] = float(np.mean(list(r['corr'].values()))); r['mCA_nn'] = float(np.mean([a for k_, a in r['corr'].items() if not any(k_.startswith(n) for n in NOISE)]))
            r['rel_clean'] = reliab(net, Xte[:2000], yte[:2000]); rc = []
            for c in CORR:
                A = np.load(os.path.join(CD, c + '.npy')); rc.append(reliab(net, T(A[20000:22000]), yc[20000:22000]))
            r['rel_corr'] = {k_: float(np.nanmean([d[k_] for d in rc])) for k_ in rc[0]}
            r['secs'] = time.time() - t0; res[key] = r; json.dump(res, open(OUT, 'w'), indent=1)
            print(key, 'clean %.3f mCA %.3f mCA-nn %.3f cert2 %.3f | clean rel %s | corr rel %s %.0fs' % (r['clean'], r['mCA'], r['mCA_nn'], r['cert2'],
                  {a: round(b, 3) for a, b in r['rel_clean'].items()}, {a: round(b, 3) for a, b in r['rel_corr'].items()}, r['secs']), flush=True)
            del net; torch.cuda.empty_cache()
    agg = {}
    for kind, v in SETTINGS:
        rr = [res[f'{kind}_{v}_s{s}'] for s in range(3)]
        agg[f'{kind}_{v}'] = {m: float(np.mean([r[m] for r in rr])) for m in ('clean', 'mCA', 'mCA_nn', 'cert2')}
    std = agg['ibp_0']; ibps = [k for k in agg if k.startswith('ibp_') and k != 'ibp_0']; noises = [k for k in agg if k.startswith('noise')]
    ratio = lambda k: agg[k]['mCA_nn'] / agg[k]['clean']
    Q1 = any(agg[k]['clean'] >= std['clean'] - .01 and agg[k]['mCA_nn'] >= std['mCA_nn'] + .01 for k in ibps)
    Q2 = max(ratio(k) for k in ibps) >= max(ratio(k) for k in noises) + .02
    rel = [res[f'ibp_{e}_s{s}'] for e in (2, 4, 8) for s in range(3)]
    gap = lambda d: d['err_uncert'] - d['err_cert']
    g_clean = np.nanmean([gap(r['rel_clean']) for r in rel]); g_corr = np.nanmean([gap(r['rel_corr']) for r in rel])
    d_rad = np.nanmean([r['rel_clean']['auc_radius'] - r['rel_corr']['auc_radius'] for r in rel]); d_conf = np.nanmean([r['rel_clean']['auc_conf'] - r['rel_corr']['auc_conf'] for r in rel])
    Q3 = bool(g_corr <= 0.5 * g_clean and abs(d_rad - d_conf) <= 0.05)
    res['agg'] = agg; res['summary'] = dict(Q1=bool(Q1), Q2=bool(Q2), Q3=Q3, gap_clean=float(g_clean), gap_corr=float(g_corr), drop_radius=float(d_rad), drop_conf=float(d_conf),
                                            ratio={k: ratio(k) for k in agg})
    json.dump(res, open(OUT, 'w'), indent=1)
    for k, a in agg.items(): print(k.ljust(9), {x: round(y, 3) for x, y in a.items()}, 'ratio %.3f' % ratio(k))
    print(res['summary'])
