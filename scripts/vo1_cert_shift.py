"""VO-1 (PREREGISTRATION.md): do robustness certificates survive a hospital shift? IBP-trained CNNs (VER-1 architecture, 64 px) trained on Kermany
pediatric pneumonia (1000), evaluated on Kermany internal test (300) and NIH adult external (242 pneumonia + 800 no finding).
Per eps: clean accuracy, certification rate (prediction certified, regardless of correctness), certified-correct, certified-WRONG.
GPU. python -P vo1_cert_shift.py"""
import os, sys, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
OUT = os.path.join(ROOT, 'results', 'vo1.json'); EPS = [1 / 255, 2 / 255, 4 / 255]


def cert_stats(net, X, y, eps):
    import torch
    P, C = [], []
    with torch.no_grad():
        for s in range(0, len(X), 200):
            xb = X[s:s + 200].cuda(); p = net(xb).argmax(1); lo, hi = CNN.ibp(net, (xb - eps).clamp(0, 1), (xb + eps).clamp(0, 1))
            lp = lo[torch.arange(len(p)), p]; h2 = hi.clone(); h2[torch.arange(len(p)), p] = -1e9; C.append((lp > h2.max(1).values).cpu()); P.append(p.cpu())
    P, C = torch.cat(P).numpy(), torch.cat(C).numpy(); ok = P == y
    return dict(acc=float(ok.mean()), cert_rate=float(C.mean()), cert_correct=float((C & ok).mean()), cert_wrong=float((C & ~ok).mean()),
                wrong_among_cert=float((C & ~ok).sum() / max(C.sum(), 1)))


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
            net = CNN.train(Xtr, ytr, 2, et, seed=seed); net.eval()
            res[key] = {k: {f'{e * 255:.0f}': cert_stats(net, X, y, e) for e in EPS} for k, (X, y) in sets.items()}
            json.dump(res, open(OUT, 'w'), indent=1); print(key, {k: {e: (round(v['acc'], 3), round(v['cert_rate'], 3), round(v['wrong_among_cert'], 3)) for e, v in d.items()} for k, d in res[key].items()}, flush=True)
            del net; torch.cuda.empty_cache()
    g = lambda name, st, e, k: float(np.mean([res[f'{name}_s{s}'][st][e][k] for s in range(3)]))
    S = {}
    for name in ('ibp2', 'ibp4'):
        for e in ('2',):
            wi, we = g(name, 'internal', e, 'wrong_among_cert'), g(name, 'nih_pneu', e, 'wrong_among_cert'); ri, re_ = g(name, 'internal', e, 'cert_rate'), g(name, 'nih_pneu', e, 'cert_rate')
            S[name] = dict(wrong_among_cert_int=wi, wrong_among_cert_ext=we, cert_rate_int=ri, cert_rate_ext=re_, CW1=bool(we >= 3 * wi and we >= 0.15), CW2=bool(re_ >= 0.8 * ri))
    res['summary'] = S; json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(S, indent=1))
