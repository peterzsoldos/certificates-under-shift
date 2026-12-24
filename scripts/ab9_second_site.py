"""AB-9 (PREREGISTRATION.md REV-2): the existing pathology networks on a SECOND unseen hospital (Camelyon17 hospital 1). GPU inference, small.
python -P ab9_second_site.py -> results/ab9.json"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo3_camelyon as M3
OUT = os.path.join(ROOT, 'results', 'ab9.json'); CACHE = os.path.join(ROOT, 'results', 'ab9_h1.npz'); N = 6000


def load_h1():
    if os.path.exists(CACHE): Z = np.load(CACHE); return Z['x'], Z['y']
    import pandas as pd, torch, torch.nn.functional as Fn
    from PIL import Image
    DD = os.path.join(ROOT, 'data', 'camelyon17'); M = pd.read_csv(os.path.join(DD, 'metadata.csv'), index_col=0); d = M[M.center == 1]
    d = pd.concat([g.sample(N // 2, random_state=2) for _, g in d.groupby('tumor')]).sample(frac=1, random_state=0)
    path = lambda r: os.path.join(DD, 'patches', f'patient_{r.patient:03d}_node_{r.node}', f'patch_patient_{r.patient:03d}_node_{r.node}_x_{r.x_coord}_y_{r.y_coord}.png')
    X = np.stack([np.asarray(Image.open(path(r)).convert('RGB')) for r in d.itertuples()]).astype(np.float32) / 255
    X = Fn.interpolate(torch.from_numpy(X).permute(0, 3, 1, 2), size=32, mode='area').numpy().astype(np.float16); y = d.tumor.values.astype(np.int64); np.savez(CACHE, x=X, y=y); return X, y


if __name__ == '__main__':
    import torch
    from sklearn.metrics import roc_auc_score as AUC
    X, y = load_h1(); Xt = torch.from_numpy(X.astype(np.float32)).cuda(); base = json.load(open(os.path.join(ROOT, 'results', 'mo3.json'))); res = {}
    for kind, v in M3.SETTINGS:
        for s in range(3):
            key = f'{kind}_{v}_s{s}'; net = M3.make(); net.load_state_dict(torch.load(os.path.join(M3.MD, key + '.pt'))); net.eval()
            r = dict(auc_h1=float(AUC(y, M3.predict(net, Xt)[:, 1])), auc_h2=base[key]['te_auc'])
            if key.startswith('ibp_2'):
                rel = M3.reliab(net, Xt[:4000], y[:4000]); b = base[key]['rel_id']; r['rel_h1'] = rel; r['rho_h1'] = (rel['err_uncert'] - rel['err_cert']) / (b['err_uncert'] - b['err_cert'])
                bt = base[key]['rel_te']; r['rho_h2'] = (bt['err_uncert'] - bt['err_cert']) / (b['err_uncert'] - b['err_cert']); r['acc_h2'] = bt['acc']
            res[key] = r; print(key, {a: (round(b2, 3) if isinstance(b2, float) else '...') for a, b2 in r.items()}, flush=True); del net; torch.cuda.empty_cache()
    rho1 = float(np.mean([res[f'ibp_2_s{s}']['rho_h1'] for s in range(3)])); rho2 = float(np.mean([res[f'ibp_2_s{s}']['rho_h2'] for s in range(3)]))
    r1 = (float(np.mean([res[f'ibp_2_s{s}']['rel_h1']['acc'] for s in range(3)])) - .5) / (.91 - .5); r2 = (float(np.mean([res[f'ibp_2_s{s}']['acc_h2'] for s in range(3)])) - .5) / (.91 - .5)
    best = lambda kind: max(np.mean([res[f'{k}_{v}_s{s}']['auc_h1'] for s in range(3)]) for k, v in M3.SETTINGS if k == kind and v != 0)
    std = float(np.mean([res[f'ibp_0_s{s}']['auc_h1'] for s in range(3)]))
    res['summary'] = dict(rho_h1=rho1, rho_h2=rho2, r_h1=r1, r_h2=r2, S1_pass=bool(rho1 <= .5), S2_pass=bool((r1 > r2) == (rho1 > rho2)), S3=dict(standard=std, best_ibp=float(best('ibp')), best_noise=float(best('noise'))))
    json.dump(res, open(OUT, 'w'), indent=1); print('SUMMARY', json.dumps(res['summary']))
