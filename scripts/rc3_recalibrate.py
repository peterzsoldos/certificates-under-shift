"""RC-1 (PREREGISTRATION.md): recalibrating certificate reliability with n labelled target samples. GPU (inference, small). python -P rc3_recalibrate.py -> results/rc3.json"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo2b_cifar as M2
import ab1_arch_data as A
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
OUT = os.path.join(ROOT, 'results', 'rc3.json'); NS = (25, 50, 100, 200); REP = 20


def feats(net, X):
    P = M2.predict(net, X); r = M2.radius(net, X, P); s = np.sort(P, 1); return np.c_[r, s[:, -1], s[:, -1] - s[:, -2]], P


def evaluate(F, P, y, rng):
    ok = (P.argmax(1) == y).astype(int); out = dict(acc=float(ok.mean()), n=len(y))
    if ok.mean() < .03 or ok.mean() > .97: return None
    au = lambda s, m: float(roc_auc_score(ok[m], s[m])) if 0 < ok[m].mean() < 1 else np.nan
    allm = np.ones(len(y), bool); out['raw_radius'] = au(F[:, 0] + 1e-6 * F[:, 1], allm); out['raw_conf'] = au(F[:, 1], allm)
    for n in NS:
        a = []
        for _ in range(REP):
            tr = rng.choice(len(y), n, replace=False); te = np.setdiff1d(np.arange(len(y)), tr)
            if ok[tr].min() == ok[tr].max() or ok[te].min() == ok[te].max(): continue
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6; clf = LogisticRegression(C=1.0, max_iter=500).fit((F[tr] - mu) / sd, ok[tr]); a.append(roc_auc_score(ok[te], clf.decision_function((F[te] - mu) / sd)))
        out[f'recal{n}'] = float(np.mean(a)) if a else np.nan
    return out


if __name__ == '__main__':
    import torch
    import mo3_camelyon as M3
    rng = np.random.default_rng(0); res = {}
    # pathology real shift
    C = M3.load_cam(); T = lambda a: torch.from_numpy(a.astype(np.float32)).cuda(); Xte, yte = T(C['xte']), C['yte']; recs = []
    for s in range(3):
        net = M3.make(); net.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo3_models', f'ibp_2_s{s}.pt'))); net.eval()
        idx = np.random.default_rng(s).permutation(len(yte))[:4000]; P = M3.predict(net, Xte[idx]); r = M3.radius(net, Xte[idx], P); pr = np.sort(P, 1)
        F = np.c_[r, pr[:, -1], pr[:, -1] - pr[:, -2]]; recs.append(evaluate(F, P, yte[idx], rng))
    res['pathology_real'] = [x for x in recs if x]; print('pathology', {k: round(float(np.nanmean([x[k] for x in res['pathology_real']])), 3) for k in res['pathology_real'][0]}, flush=True)
    # CIFAR-10-C severe + MedMNIST severe
    for setting in ('cifar_cnn', 'cifar_deep', 'blood_cnn', 'organ_cnn'):
        recs = []
        if setting == 'cifar_cnn':
            Xtr = None; arch = 'cnn'; K = 10; path = lambda s: os.path.join(ROOT, 'results', 'mo2b_models', f'ibp_2_s{s}.pt'); mk = lambda: M2.make()
            yc = np.load(os.path.join(M2.CD, 'labels.npy')).astype(int); sets = []
            for c in M2.CORR:
                if c in A.NOISEC: continue
                Ac = np.load(os.path.join(M2.CD, c + '.npy'))
                for sev in (4, 5): lo = (sev - 1) * 10000; sets.append((torch.from_numpy(Ac[lo:lo + 2000].astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda(), yc[lo:lo + 2000]))
        else:
            arch = setting.split('_')[1]; _, _, Xte2, yte2, K = A.load_data(setting); path = lambda s: os.path.join(A.MD, f'{setting}_ibp_2_s{s}.pt'); mk = lambda: A.make(arch, K)
            sets = [(X, y) for name, noise, X, y in A.shift_sets(setting, Xte2, yte2) if not noise and (setting.startswith('cifar') and name.endswith(('_4', '_5')) or not setting.startswith('cifar'))]
        for s in range(3):
            net = mk(); net.load_state_dict(torch.load(path(s))); net.eval()
            for X, y in sets:
                F, P = feats(net, X); r = evaluate(F, P, y, rng)
                if r: recs.append(r)
        res[setting] = recs; print(setting, len(recs), 'sets', flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)
    # summary: collapsed sets = accuracy so low that retained accuracy <= .5 ; chance level by family
    chance = {'pathology_real': .5, 'cifar_cnn': .1, 'cifar_deep': .1, 'blood_cnn': 1 / 8, 'organ_cnn': 1 / 11}; ref = {'pathology_real': .91, 'cifar_cnn': .81, 'cifar_deep': .85, 'blood_cnn': .9, 'organ_cnn': .85}
    summ = {}
    for k, recs in res.items():
        coll = [x for x in recs if (x['acc'] - chance[k]) / (ref[k] - chance[k]) <= .5]
        for name, sub in (('collapsed', coll), ('all', recs)):
            if not sub: summ[f'{k}_{name}'] = None; continue
            m = lambda key: float(np.nanmean([x[key] for x in sub])); d = dict(n_sets=len(sub), raw_radius=m('raw_radius'), raw_conf=m('raw_conf'), **{f'recal{n}': m(f'recal{n}') for n in NS})
            d['gain100'] = d['recal100'] - max(d['raw_radius'], d['raw_conf']); summ[f'{k}_{name}'] = d; print(k, name, {a: round(b, 3) for a, b in d.items()})
    fam = {'pathology_real': ['pathology_real_collapsed'], 'cifar': ['cifar_cnn_collapsed', 'cifar_deep_collapsed'], 'blood_cnn': ['blood_cnn_collapsed'], 'organ_cnn': ['organ_cnn_collapsed']}
    g = {f: float(np.mean([summ[k]['gain100'] for k in ks if summ.get(k)])) if any(summ.get(k) for k in ks) else None for f, ks in fam.items()}
    res['summary'] = dict(per_set=summ, gain100_by_family=g, R1=bool(sum(1 for v in g.values() if v is not None and v >= .05) >= 3)); json.dump(res, open(OUT, 'w'), indent=1); print(g, 'R1', res['summary']['R1'])
