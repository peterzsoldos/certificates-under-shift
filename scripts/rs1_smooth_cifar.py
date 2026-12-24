"""RS-1 (PREREGISTRATION.md): randomized-smoothing certificates of noise-augmented CIFAR CNNs under CIFAR-10-C. GPU.
python -P rs1_smooth_cifar.py"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo2_cifar as M2
OUT = os.path.join(ROOT, 'results', 'rs1.json'); N = 100; ALPHA = 1e-3; NID = 2000; NSET = 1000


def main():
    import torch
    from scipy.stats import beta, norm, spearmanr
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda()
    te = np.load(os.path.join(ROOT, 'data', 'cifar', 'test.npz')); Xte, yte = T(te['x'][:NID]), te['y'][:NID].astype(int); yc = np.load(os.path.join(M2.CD, 'labels.npy')).astype(int)
    thr = norm.cdf(.5); res = {}
    for sig in (8, 16):
        for seed in range(3):
            key = f'noise_{sig}_s{seed}'; net = M2.make(); net.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo2b_models', key + '.pt'))); net.eval(); g = torch.Generator(device='cuda').manual_seed(seed)

            def evaluate(X, y):
                counts = np.zeros((len(X), 10), int)
                with torch.no_grad():
                    for s in range(0, len(X), 100):
                        xb = X[s:s + 100]
                        for _ in range(N // 10):
                            xr = xb.repeat_interleave(10, 0); xr = (xr + sig / 255 * torch.randn(xr.shape, device='cuda', generator=g)).clamp(0, 1)
                            p = net(xr).argmax(1).view(len(xb), 10)
                            for c in range(10): counts[s:s + len(xb), c] += (p == c).sum(1).cpu().numpy()
                pred = counts.argmax(1); nA = counts.max(1); pAlb = np.array([beta.ppf(ALPHA, k, N - k + 1) if k > 0 else 0. for k in nA]); cert = pAlb >= thr; wrong = pred != y
                e = float(wrong.mean()); q = float(cert.mean()); ec = float(wrong[cert].mean()) if cert.any() else float('nan'); eu = float(wrong[~cert].mean()) if (~cert).any() else float('nan')
                return dict(acc=1 - e, q=q, err_c=ec, err_u=eu, delta=eu - ec, err=e)
            r = dict(ID=evaluate(Xte, yte))
            for c in M2.CORR:
                A = np.load(os.path.join(M2.CD, c + '.npy'))
                for sev in range(1, 6): lo = (sev - 1) * 10000; r[f'{c}_{sev}'] = evaluate(T(A[lo:lo + NSET]), yc[lo:lo + NSET])
            d0, a0 = r['ID']['delta'], r['ID']['acc']
            for k, v in r.items():
                v['rho'] = v['delta'] / d0; v['r'] = (v['acc'] - .1) / (a0 - .1); q, e = v['q'], v['err']; v['floor_ok'] = bool(q == 0 or v['err_c'] >= (e - (1 - q)) / q - 1e-9) if q > 0 else True
            r['valid'] = bool(d0 >= .10 and .10 <= r['ID']['q'] <= .90); res[key] = r; json.dump(res, open(OUT, 'w'), indent=1)
            print(key, 'ID acc %.3f q %.3f delta %.3f valid %s' % (a0, r['ID']['q'], d0, r['valid']), flush=True); del net; torch.cuda.empty_cache()
    valid = [k for k, v in res.items() if v['valid']]; keys = [f'{c}_{s}' for c in M2.CORR if c not in M2.NOISE for s in range(1, 6)]
    if valid:
        rho = [np.nanmean([res[m][k]['rho'] for m in valid]) for k in keys]; rr = [np.mean([res[m][k]['r'] for m in valid]) for k in keys]
        low = [x for x, y in zip(rho, rr) if y <= .5]; sp = float(spearmanr(rr, rho)[0])
        summ = dict(valid=valid, S2_n_low=len(low), S2_median_rho_low=float(np.median(low)) if low else None, S2=bool(low and np.median(low) >= .8), S3_spearman=sp, S3=bool(sp < .7),
                    S4=bool(all(v[k]['floor_ok'] for v in res.values() for k in v if k not in ('valid',))))
    else: summ = dict(valid=[])
    res['summary'] = summ; json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
