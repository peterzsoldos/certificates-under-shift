"""AB-7 (PREREGISTRATION.md): certificate vs softmax confidence as a label-free thermometer of shift damage. GPU inference (file name starts with ab1_arch for throttle_all.ps1).
python -P ab1_arch_ab7_thermo.py -> results/ab7.json"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo2b_cifar as M2
import ab1_arch_data as A
import mo3_camelyon as M3
from ps1_matched_corruption import corrupt, TS
from sklearn.isotonic import IsotonicRegression
OUT = os.path.join(ROOT, 'results', 'ab7.json'); NS = 1000


def feats(net, X, y, rad_fn, pred_fn):
    P = pred_fn(net, X); rad = rad_fn(net, X, P); return dict(acc=float((P.argmax(1) == y).mean()), AC=float(P.max(1).mean()), Q=float((rad >= 2).mean()), RAD=float(rad.mean()))


def main():
    import torch
    res = {}; chance = {'cifar_cnn': .1, 'cifar_deep': .1, 'cifar_mlp': .1, 'blood_cnn': 1 / 8, 'organ_cnn': 1 / 11, 'path_synth': .5, 'path_real': .5}
    for s in ('cifar_cnn', 'cifar_deep', 'cifar_mlp', 'blood_cnn', 'organ_cnn'):
        if s == 'cifar_cnn':
            nets = []
            for sd in range(3): n = M2.make(); n.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo2b_models', f'ibp_2_s{sd}.pt'))); n.eval(); nets.append(n)
            _, _, Xte, yte, K = A.load_data('cifar_deep'); sets = [(nm, X, y) for nm, noise, X, y in A.shift_sets('cifar_deep', Xte, yte) if not noise]
        else:
            arch = s.split('_')[1]; _, _, Xte, yte, K = A.load_data(s); nets = []
            for sd in range(3): n = A.make(arch, K); n.load_state_dict(torch.load(os.path.join(A.MD, f'{s}_ibp_2_s{sd}.pt'))); n.eval(); nets.append(n)
            sets = [(nm, X, y) for nm, noise, X, y in A.shift_sets(s, Xte, yte) if not noise]
        idset = [('ID', Xte[:NS], yte[:NS])] + [(nm, X[:NS], y[:NS]) for nm, X, y in sets]; R = []
        for nm, X, y in idset:
            f = [feats(n, X, y, M2.radius, M2.predict) for n in nets]; R.append(dict(name=nm, **{k: float(np.mean([a[k] for a in f])) for k in f[0]}))
        res[s] = R; print(s, len(R), flush=True)
    C = M3.load_cam(); T = lambda a: torch.from_numpy(a.astype(np.float32)).cuda(); Xid, yid = T(C['xid']), C['yid']; nets = []
    for sd in range(3): n = M3.make(); n.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo3_models', f'ibp_2_s{sd}.pt'))); n.eval(); nets.append(n)
    R = [dict(name='ID', **{k: float(np.mean([feats(n, Xid[:NS], yid[:NS], M3.radius, M3.predict)[k] for n in nets])) for k in ('acc', 'AC', 'Q', 'RAD')})]
    for kind in ('noise', 'blur', 'contrast', 'brightness', 'pixelate', 'jpeg'):
        if kind == 'noise': continue
        for t in TS[::2]:
            Xc = corrupt(kind, Xid[:NS], float(t)); f = [feats(n, Xc, yid[:NS], M3.radius, M3.predict) for n in nets]; R.append(dict(name=f'{kind}_{t:.2f}', **{k: float(np.mean([a[k] for a in f])) for k in f[0]}))
    res['path_synth'] = R; print('path_synth', len(R), flush=True)
    idx = np.random.default_rng(0).permutation(len(C['yte']))[:4000]; Xte3, yte3 = T(C['xte'][idx]), C['yte'][idx]
    f = [feats(n, Xte3[:NS], yte3[:NS], M3.radius, M3.predict) for n in nets]; res['path_real'] = [R[0], dict(name='hospital2', **{k: float(np.mean([a[k] for a in f])) for k in f[0]})]
    json.dump(res, open(OUT, 'w'), indent=1); analyze(res, chance)


def analyze(res, chance):
    out = {}; series = ['cifar_cnn', 'cifar_deep', 'cifar_mlp', 'blood_cnn', 'organ_cnn', 'path_synth']
    def table(s):
        R = res[s]; i0 = R[0]; ch = chance[s]; return [((p['acc'] - ch) / (i0['acc'] - ch), {f: p[f] / max(i0[f], 1e-9) for f in ('AC', 'Q', 'RAD')}) for p in R[1:]]
    D = {s: table(s) for s in series}; mae = {f: {} for f in ('AC', 'Q', 'RAD')}
    for f in mae:
        for s in series:
            tr = [(r, ft[f]) for t in series if t != s for r, ft in D[t]]; iso = IsotonicRegression(out_of_bounds='clip').fit([x for _, x in tr], [r for r, _ in tr]); te = D[s]
            mae[f][s] = float(np.mean([abs(iso.predict([ft[f]])[0] - r) for r, ft in te]))
    best = {s: min(mae['Q'][s], mae['RAD'][s]) for s in series}; wins = sum(best[s] < mae['AC'][s] for s in series)
    allp = [(r, ft) for s in series for r, ft in D[s]]; real = table('path_real'); pred = {}
    for f in mae:
        iso = IsotonicRegression(out_of_bounds='clip').fit([ft[f] for _, ft in allp], [r for r, _ in allp]); pred[f] = float(iso.predict([real[0][1][f]])[0])
    r_obs = real[0][0]; fstar = min(('Q', 'RAD'), key=lambda f: np.mean(list(mae[f].values())))
    out = dict(mae=mae, wins_cert_vs_AC=int(wins), T1=bool(wins >= 4), r_obs=float(r_obs), pred=pred, fstar=fstar, T2=bool(abs(pred[fstar] - r_obs) <= .15))
    print(json.dumps(out, indent=1)); res['analysis'] = out; json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
