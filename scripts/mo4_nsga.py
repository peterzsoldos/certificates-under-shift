"""MO-4 (PREREGISTRATION.md): NSGA-II vs random search vs hand sweep over certified-training recipes, Camelyon17-WILDS, selection on hospital 1, test on hospital 2.
GPU (small). python -P mo4_nsga.py   (resumes; results/mo4.json)"""
import os, sys, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
import mo3_camelyon as M3
from sklearn.metrics import roc_auc_score
OUT = os.path.join(ROOT, 'results', 'mo4.json'); VAL = os.path.join(ROOT, 'results', 'mo4_val.npz')
LO = np.array([np.log(0.25), 0.0, 0.0, np.log(3e-4)]); HI = np.array([np.log(12.0), 1.0, 32.0, np.log(3e-3)])        # genome: log eps (/255), kappa_end, sigma (/255), log lr
POP, GEN = 10, 5; HAND = [(0, .5, 0, 1e-3), (1, .5, 0, 1e-3), (2, .5, 0, 1e-3), (4, .5, 0, 1e-3), (8, .5, 0, 1e-3), (0, .5, 8, 1e-3), (0, .5, 16, 1e-3)]   # (eps/255, kappa_end, sigma/255, lr)


def val_set():
    if os.path.exists(VAL): Z = np.load(VAL); return Z['x'], Z['y']
    import pandas as pd, torch, torch.nn.functional as Fn
    from PIL import Image
    DD = os.path.join(ROOT, 'data', 'camelyon17'); Md = pd.read_csv(os.path.join(DD, 'metadata.csv'), index_col=0); d = Md[Md.center == 1]
    d = pd.concat([g.sample(2500, random_state=7) for _, g in d.groupby('tumor')]).sample(frac=1, random_state=0)
    path = lambda r: os.path.join(DD, 'patches', f'patient_{r.patient:03d}_node_{r.node}', f'patch_patient_{r.patient:03d}_node_{r.node}_x_{r.x_coord}_y_{r.y_coord}.png')
    X = np.stack([np.asarray(Image.open(path(r)).convert('RGB')) for r in d.itertuples()]).astype(np.float32) / 255
    X = Fn.interpolate(torch.from_numpy(X).permute(0, 3, 1, 2), size=32, mode='area').numpy().astype(np.float16); y = d.tumor.values.astype(np.int64); np.savez(VAL, x=X, y=y); return X, y


def train4(X, Y, eps, kap_end, sigma, lr, seed, ep=20, bs=128):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = M3.make(); opt = torch.optim.Adam(net.parameters(), lr); n = len(X); steps = ep * (n // bs); k = 0
    for e in range(ep):
        p = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            j = torch.from_numpy(p[i:i + bs]).cuda(); xb = X[j]; yb = Y[j]
            if sigma > 0: xb = (xb + sigma / 255 * torch.randn_like(xb)).clamp(0, 1)
            loss = F.cross_entropy(net(xb), yb)
            if eps >= 0.5:
                frac = min(1.0, max(0.0, (k / steps - 0.1) / 0.5)); e_ = eps / 255 * frac; kap = 1 - (1 - kap_end) * frac
                if e_ > 0:
                    lo, hi = CNN.ibp(net, (xb - e_).clamp(0, 1), (xb + e_).clamp(0, 1)); oh = F.one_hot(yb, 2).bool()
                    loss = kap * loss + (1 - kap) * F.cross_entropy(torch.where(oh, lo, hi), yb)
            opt.zero_grad(); loss.backward(); opt.step(); k += 1
    return net


def evaluate(D, rec, seed):
    import torch
    eps, kap, sig, lr = rec; net = train4(D['Xtr'], D['Ytr'], eps, kap, sig, lr, seed); net.eval()
    auc = lambda X, y: float(roc_auc_score(y, M3.predict(net, X)[:, 1]))
    r = dict(rec=[float(a) for a in rec], val=auc(D['Xva'], D['yva']), id=auc(D['Xid'], D['yid']), cert=float(CNN.cert(net, D['Xid'], D['yid'], 2 / 255)), test=auc(D['Xte'], D['yte']))
    del net; torch.cuda.empty_cache(); return r


def genome_to_rec(g):
    e = float(np.exp(g[0])); return (e if e >= 0.5 else 0.0, float(g[1]), float(g[2]), float(np.exp(g[3])))


def hv(F):
    from pymoo.indicators.hv import HV
    F = np.asarray(F); return float(HV(ref_point=np.ones(3))(F)) if len(F) else 0.0


def front_hv(models):
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    S = np.array([[m['val'], m['id'], m['cert']] for m in models]); idx = NonDominatedSorting().do(-S, only_non_dominated_front=True)
    return hv(1 - np.array([[models[i]['test'], models[i]['id'], models[i]['cert']] for i in idx])), [int(i) for i in idx]


if __name__ == '__main__':
    import torch
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize
    C = M3.load_cam(); Xva, yva = val_set(); T = lambda a: torch.from_numpy(a.astype(np.float32)).cuda()
    D = dict(Xtr=T(C['xtr']), Ytr=torch.from_numpy(C['ytr']).cuda(), Xid=T(C['xid']), yid=C['yid'], Xte=T(C['xte']), yte=C['yte'], Xva=T(Xva), yva=yva)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for seed in (0, 1):
        # hand sweep
        key = f'hand_s{seed}'
        if key not in res:
            res[key] = [evaluate(D, rec, seed) for rec in HAND]; json.dump(res, open(OUT, 'w'), indent=1); print(key, [round(m['test'], 3) for m in res[key]], flush=True)
        # random search
        key = f'random_s{seed}'
        if key not in res:
            rg = np.random.default_rng(100 + seed); out = []
            for i in range(POP * GEN):
                out.append(evaluate(D, genome_to_rec(LO + rg.random(4) * (HI - LO)), seed))
                if i % 10 == 9: print(key, i + 1, flush=True)
            res[key] = out; json.dump(res, open(OUT, 'w'), indent=1)
        # NSGA-II
        key = f'nsga_s{seed}'
        if key not in res:
            log = []

            class P(ElementwiseProblem):
                def __init__(s): super().__init__(n_var=4, n_obj=3, xl=LO, xu=HI)
                def _evaluate(s, x, out, *a, **k):
                    r = evaluate(D, genome_to_rec(x), seed); log.append(r); out['F'] = [1 - r['val'], 1 - r['id'], 1 - r['cert']]; print(key, len(log), flush=True)
            minimize(P(), NSGA2(pop_size=POP, eliminate_duplicates=True), ('n_gen', GEN), seed=seed, verbose=False)
            res[key] = log; json.dump(res, open(OUT, 'w'), indent=1)
    summ = {}
    for meth in ('hand', 'random', 'nsga'):
        hvs, best = [], []
        for seed in (0, 1):
            ms = res[f'{meth}_s{seed}']; h, idx = front_hv(ms); hvs.append(h)
            cand = [ms[i]['test'] for i in idx if ms[i]['cert'] >= 0.5]; best.append(max(cand) if cand else float('nan'))
        summ[meth] = dict(test_hv=float(np.mean(hvs)), test_hv_seeds=hvs, best_test_auc_cert50=best, n_models=len(res[f'{meth}_s0']))
    allm = [m for k in res if k != 'summary' for m in res[k]]; from scipy.stats import spearmanr
    rho = float(spearmanr([m['val'] for m in allm], [m['test'] for m in allm])[0])
    summ['H1'] = bool(summ['nsga']['test_hv'] >= summ['random']['test_hv'] + .01 and summ['nsga']['test_hv'] >= summ['hand']['test_hv'] + .01); summ['H2'] = bool(rho >= .3); summ['spearman_val_test'] = rho
    res['summary'] = summ; json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(summ, indent=1))
