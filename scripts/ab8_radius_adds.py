"""AB-8 (PREREGISTRATION.md REV-1): does the certified radius add anything beyond softmax confidence (and margin)? Paper A. GPU inference, small.
python -P ab8_radius_adds.py -> results/ab8.json (resumable by family)"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo2b_cifar as M2
import ab1_arch_data as A
import rc3_recalibrate as RC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
OUT = os.path.join(ROOT, 'results', 'ab8.json'); N = 100; REP = 20
CHANCE = {'pathology_real': .5, 'cifar_cnn': .1, 'cifar_deep': .1, 'blood_cnn': 1 / 8, 'organ_cnn': 1 / 11}; REF = {'pathology_real': .91, 'cifar_cnn': .81, 'cifar_deep': .85, 'blood_cnn': .9, 'organ_cnn': .85}


def increment(F, P, y, rng, fam):
    ok = (P.argmax(1) == y).astype(int); acc = float(ok.mean())
    if acc < .03 or acc > .97: return None
    a, b = [], []
    for _ in range(REP):
        tr = rng.choice(len(y), N, replace=False); te = np.setdiff1d(np.arange(len(y)), tr)
        if ok[tr].min() == ok[tr].max() or ok[te].min() == ok[te].max(): continue
        for cols, store in ((slice(1, 3), a), (slice(0, 3), b)):
            X = F[:, cols]; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; clf = LogisticRegression(C=1.0, max_iter=500).fit((X[tr] - mu) / sd, ok[tr]); store.append(roc_auc_score(ok[te], clf.decision_function((X[te] - mu) / sd)))
    if not a: return None
    return dict(acc=acc, ret=(acc - CHANCE[fam]) / (REF[fam] - CHANCE[fam]), A=float(np.mean(a)), B=float(np.mean(b)), inc=float(np.mean(b) - np.mean(a)))


def summarize(res):
    out = {}; fams = {'pathology_real': ['pathology_real'], 'cifar': ['cifar_cnn', 'cifar_deep'], 'blood_cnn': ['blood_cnn'], 'organ_cnn': ['organ_cnn']}
    for f, ks in fams.items():
        recs = [r for k in ks for r in res.get(k, [])]
        for name, cond in (('collapsed', lambda r: r['ret'] <= .5), ('mild', lambda r: r['ret'] >= .9)):
            sub = [r for r in recs if cond(r)]; out[f'{f}_{name}'] = dict(n=len(sub), inc=float(np.mean([r['inc'] for r in sub])), A=float(np.mean([r['A'] for r in sub])), B=float(np.mean([r['B'] for r in sub]))) if sub else None
    x1 = sum(1 for f in fams if out[f'{f}_collapsed'] and out[f'{f}_collapsed']['inc'] <= .02); mild = [f for f in fams if out[f'{f}_mild']]; x2 = sum(1 for f in mild if out[f'{f}_mild']['inc'] >= .03)
    out['X1_count'] = x1; out['X1_pass'] = x1 >= 3; out['X2_count'] = x2; out['X2_families'] = mild; out['X2_pass'] = x2 >= 2; return out


if __name__ == '__main__':
    import torch, mo3_camelyon as M3
    rng = np.random.default_rng(0); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    def save(): json.dump(res, open(OUT, 'w'), indent=1)
    if 'pathology_real' not in res:
        C = M3.load_cam(); T = lambda a: torch.from_numpy(a.astype(np.float32)).cuda(); Xte, yte = T(C['xte']), C['yte']; recs = []
        for s in range(3):
            net = M3.make(); net.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo3_models', f'ibp_2_s{s}.pt'))); net.eval()
            idx = np.random.default_rng(s).permutation(len(yte))[:4000]; P = M3.predict(net, Xte[idx]); r = M3.radius(net, Xte[idx], P); pr = np.sort(P, 1)
            x = increment(np.c_[r, pr[:, -1], pr[:, -1] - pr[:, -2]], P, yte[idx], rng, 'pathology_real'); recs.append(x) if x else None
        res['pathology_real'] = recs; save(); print('pathology', recs, flush=True)
    for setting in ('cifar_cnn', 'cifar_deep', 'blood_cnn', 'organ_cnn'):
        if setting in res: continue
        recs = []
        if setting == 'cifar_cnn':
            path = lambda s: os.path.join(ROOT, 'results', 'mo2b_models', f'ibp_2_s{s}.pt'); mk = lambda: M2.make(); yc = np.load(os.path.join(M2.CD, 'labels.npy')).astype(int); sets = []
            for c in M2.CORR:
                if c in A.NOISEC: continue
                Ac = np.load(os.path.join(M2.CD, c + '.npy'))
                for sev in (1, 2, 4, 5): lo = (sev - 1) * 10000; sets.append((torch.from_numpy(Ac[lo:lo + 2000].astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda(), yc[lo:lo + 2000]))
        else:
            arch = setting.split('_')[1]; _, _, Xte2, yte2, K = A.load_data(setting); path = lambda s: os.path.join(A.MD, f'{setting}_ibp_2_s{s}.pt'); mk = lambda: A.make(arch, K)
            sets = [(X, y) for name, noise, X, y in A.shift_sets(setting, Xte2, yte2) if not noise and (not setting.startswith('cifar') or name.endswith(('_1', '_2', '_4', '_5')))]
        for s in range(3):
            net = mk(); net.load_state_dict(torch.load(path(s))); net.eval()
            for X, y in sets:
                F, P = RC.feats(net, X); x = increment(F, P, y, rng, setting)
                if x: recs.append(x)
        res[setting] = recs; save(); print(setting, len(recs), 'sets', flush=True)
    res['summary'] = summarize(res); save(); print(json.dumps(res['summary'], indent=1))
