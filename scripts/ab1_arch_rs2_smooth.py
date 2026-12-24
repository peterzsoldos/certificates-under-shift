"""RS-2 (PREREGISTRATION.md WEAK-1): randomized-smoothing certificates on the REAL pathology hospital shift (noise-augmented Camelyon17 CNNs). GPU inference.
(File name starts with ab1_arch so that results/throttle_all.ps1 throttles it.)  python -P ab1_arch_rs2_smooth.py -> results/rs2.json"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo3_camelyon as M3
OUT = os.path.join(ROOT, 'results', 'rs2.json'); N = 100; ALPHA = 1e-3; NID = 2001; NSH = 4000


def main():
    import torch
    from scipy.stats import beta, norm
    C = M3.load_cam(); T = lambda a: torch.from_numpy(a.astype(np.float32)).cuda(); Xid, yid = T(C['xid'][:NID]), C['yid'][:NID]; idx = np.random.default_rng(0).permutation(len(C['yte']))[:NSH]; Xsh, ysh = T(C['xte'][idx]), C['yte'][idx]
    thr = norm.cdf(.5); res = {}
    for sig in (8, 16):
        for seed in range(3):
            key = f'noise_{sig}_s{seed}'; net = M3.make(); net.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo3_models', key + '.pt'))); net.eval(); g = torch.Generator(device='cuda').manual_seed(seed)

            def evaluate(X, y):
                counts = np.zeros((len(X), 2), int)
                with torch.no_grad():
                    for s in range(0, len(X), 100):
                        xb = X[s:s + 100]
                        for _ in range(N // 10):
                            xr = xb.repeat_interleave(10, 0); xr = (xr + sig / 255 * torch.randn(xr.shape, device='cuda', generator=g)).clamp(0, 1)
                            p = net(xr).argmax(1).view(len(xb), 10)
                            for c in range(2): counts[s:s + len(xb), c] += (p == c).sum(1).cpu().numpy()
                pred = counts.argmax(1); nA = counts.max(1); pAlb = np.array([beta.ppf(ALPHA, k, N - k + 1) if k > 0 else 0. for k in nA]); cert = pAlb >= thr; wrong = pred != y
                e = float(wrong.mean()); q = float(cert.mean()); ec = float(wrong[cert].mean()) if cert.any() else float('nan'); eu = float(wrong[~cert].mean()) if (~cert).any() else float('nan')
                return dict(acc=1 - e, q=q, err_c=ec, err_u=eu, delta=eu - ec, err=e)
            r = dict(ID=evaluate(Xid, yid), shift=evaluate(Xsh, ysh)); d0 = r['ID']['delta']; r['shift']['rho'] = r['shift']['delta'] / d0
            r['valid'] = bool(d0 >= .10 and .10 <= r['ID']['q'] <= .90); res[key] = r; json.dump(res, open(OUT, 'w'), indent=1)
            print(key, 'ID acc %.3f q %.3f delta %.3f | shift acc %.3f q %.3f delta %.3f rho %.2f valid %s' % (r['ID']['acc'], r['ID']['q'], d0, r['shift']['acc'], r['shift']['q'], r['shift']['delta'], r['shift']['rho'], r['valid']), flush=True)
            del net; torch.cuda.empty_cache()
    valid = [k for k, v in res.items() if v['valid']]; low = [k for k in valid if res[k]['shift']['rho'] <= .5]
    res['summary'] = dict(valid=valid, n_valid=len(valid), n_rho_le_half=len(low), S5=bool(len(valid) >= 4 and len(low) >= 5 * len(valid) / 6), rho={k: res[k]['shift']['rho'] for k in valid})
    json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res['summary'], indent=1))


if __name__ == '__main__':
    main()
