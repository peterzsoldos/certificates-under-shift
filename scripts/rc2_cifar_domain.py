"""AB-3 (PREREGISTRATION.md, AAAI-BROAD): MO-4 on a second domain. NSGA-II vs random search vs hand sweep over certified-training recipes, CIFAR-10 (20k train images, 15 epochs),
'hospitals' = corruption domains of CIFAR-10-C at severity 3: validation {defocus_blur, motion_blur, gaussian_noise, jpeg_compression}, test {fog, contrast, pixelate, elastic_transform}.
GPU (small). python -P rc2_cifar_domain.py   (resumes; results/rc2.json)"""
import os, sys, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
import mo4_nsga as M4
import mo2b_cifar as M2
OUT = os.path.join(ROOT, 'results', 'rc2.json'); CD = M2.CD
VALC = ['defocus_blur', 'motion_blur', 'gaussian_noise', 'jpeg_compression']; TESTC = ['fog', 'contrast', 'pixelate', 'elastic_transform']; POP, GEN = 10, 5; NC = 1000; SEEDS = (0, 1, 2)


def train5(X, Y, eps, kap_end, sigma, lr, seed, ep=15, bs=128):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = M2.make(); opt = torch.optim.Adam(net.parameters(), lr); n = len(X); steps = ep * (n // bs); k = 0; g = torch.Generator(device='cuda').manual_seed(seed)
    for e in range(ep):
        p = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            j = torch.from_numpy(p[i:i + bs]).cuda(); xb = M2.augment(X[j], g); yb = Y[j]
            if sigma > 0: xb = (xb + sigma / 255 * torch.randn_like(xb)).clamp(0, 1)
            loss = F.cross_entropy(net(xb), yb)
            if eps >= 0.5:
                frac = min(1.0, max(0.0, (k / steps - 0.1) / 0.5)); e_ = eps / 255 * frac; kap = 1 - (1 - kap_end) * frac
                if e_ > 0:
                    lo, hi = CNN.ibp(net, (xb - e_).clamp(0, 1), (xb + e_).clamp(0, 1)); oh = F.one_hot(yb, 10).bool()
                    loss = kap * loss + (1 - kap) * F.cross_entropy(torch.where(oh, lo, hi), yb)
            opt.zero_grad(); loss.backward(); opt.step(); k += 1
    net.eval(); return net


def evaluate(D, rec, seed):
    import torch
    eps, kap, sig, lr = rec; net = train5(D['Xtr'], D['Ytr'], eps, kap, sig, lr, seed); acc = lambda X, y: float((M2.predict(net, X).argmax(1) == y).mean())
    r = dict(rec=[float(a) for a in rec], val=acc(D['Xva'], D['yva']), id=acc(D['Xid'], D['yid']), cert=float(CNN.cert(net, D['Xid'], D['yid'], 2 / 255)), test=acc(D['Xte'], D['yte']))
    del net; torch.cuda.empty_cache(); return r


def data():
    import torch
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda()
    tr = np.load(os.path.join(ROOT, 'data', 'cifar', 'c10_np.npz')); te = np.load(os.path.join(ROOT, 'data', 'cifar', 'test.npz')); yc = np.load(os.path.join(CD, 'labels.npy')).astype(int)
    idx = np.random.default_rng(0).permutation(len(tr['x']))[:20000]
    def grp(names): return T(np.concatenate([np.load(os.path.join(CD, c + '.npy'))[20000:20000 + NC] for c in names])), np.concatenate([yc[20000:20000 + NC] for _ in names])
    Xva, yva = grp(VALC); Xte, yte = grp(TESTC)
    return dict(Xtr=T(tr['x'][idx]), Ytr=torch.from_numpy(tr['y'][idx].astype(np.int64)).cuda(), Xid=T(te['x'][:2000]), yid=te['y'][:2000].astype(int), Xva=Xva, yva=yva, Xte=Xte, yte=yte)


if __name__ == '__main__':
    import torch
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize
    D = data(); res = json.load(open(OUT)) if os.path.exists(OUT) else {}; LO, HI = M4.LO, M4.HI
    for seed in SEEDS:
        key = f'hand_s{seed}'
        if key not in res:
            res[key] = [evaluate(D, rec, seed) for rec in M4.HAND]; json.dump(res, open(OUT, 'w'), indent=1); print(key, [round(m['test'], 3) for m in res[key]], flush=True)
        key = f'random_s{seed}'
        if key not in res:
            rg = np.random.default_rng(100 + seed); out = []
            for i in range(POP * GEN):
                out.append(evaluate(D, M4.genome_to_rec(LO + rg.random(4) * (HI - LO)), seed))
                if i % 10 == 9: print(key, i + 1, flush=True)
            res[key] = out; json.dump(res, open(OUT, 'w'), indent=1)
        key = f'nsga_s{seed}'
        if key not in res:
            log = []

            class P(ElementwiseProblem):
                def __init__(s): super().__init__(n_var=4, n_obj=3, xl=LO, xu=HI)
                def _evaluate(s, x, out, *a, **k):
                    r = evaluate(D, M4.genome_to_rec(x), seed); log.append(r); out['F'] = [1 - r['val'], 1 - r['id'], 1 - r['cert']]
                    if len(log) % 10 == 0: print(key, len(log), flush=True)
            minimize(P(), NSGA2(pop_size=POP, eliminate_duplicates=True), ('n_gen', GEN), seed=seed, verbose=False)
            res[key] = log; json.dump(res, open(OUT, 'w'), indent=1)
    summ = {}
    for meth in ('hand', 'random', 'nsga'):
        hvs, best = [], []
        for seed in SEEDS:
            ms = res[f'{meth}_s{seed}']; h, idx = M4.front_hv(ms); hvs.append(h)
            cand = [ms[i]['test'] for i in idx if ms[i]['cert'] >= 0.3]; best.append(max(cand) if cand else float('nan'))
        summ[meth] = dict(test_hv=float(np.mean(hvs)), test_hv_seeds=hvs, best_test_acc_cert30=best, n_models=len(res[f'{meth}_s0']))
    srch = [m for k in res if k.startswith(('random', 'nsga')) for m in res[k]]; from scipy.stats import spearmanr
    rho = float(spearmanr([m['val'] for m in srch], [m['test'] for m in srch])[0])
    summ['C1'] = bool(all(summ[m]['test_hv_seeds'][i] >= summ['hand']['test_hv_seeds'][i] + .05 for m in ('random', 'nsga') for i in range(len(SEEDS))))
    summ['C2'] = bool(summ['nsga']['test_hv'] >= summ['random']['test_hv'] + .01); summ['C3'] = bool(rho >= .3); summ['spearman_val_test'] = rho
    res['summary'] = summ; json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(summ, indent=1))
