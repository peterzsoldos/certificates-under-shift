"""PS-1 (PREREGISTRATION.md): certificate retention under accuracy-matched synthetic corruption (pathology IBP 2/255 models). GPU (inference).
python -P ps1_matched_corruption.py"""
import os, sys, io, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import mo3_camelyon as M3
from scipy.stats import spearmanr
OUT = os.path.join(ROOT, 'results', 'ps1.json'); TS = np.linspace(0, 1, 21)


def corrupt(kind, x, t, seed=0):
    import torch, torch.nn.functional as F
    g = torch.Generator(device=x.device).manual_seed(seed)
    if kind == 'noise': return (x + .5 * t * torch.randn(x.shape, generator=g, device=x.device)).clamp(0, 1)
    if kind == 'blur':
        s = max(3 * t, 1e-3); k = 9; ax = torch.arange(k, device=x.device) - k // 2; w = torch.exp(-ax.float() ** 2 / (2 * s * s)); w = w / w.sum(); w2 = (w[:, None] * w[None]).expand(3, 1, k, k).contiguous()
        return F.conv2d(F.pad(x, (4, 4, 4, 4), mode='reflect'), w2, groups=3)
    if kind == 'contrast': m = x.mean((1, 2, 3), keepdim=True); return ((x - m) * (1 - .95 * t) + m).clamp(0, 1)
    if kind == 'brightness': return (x + .6 * t).clamp(0, 1)
    if kind == 'pixelate':
        s = max(4, int(round(32 * (1 - .875 * t)))); return F.interpolate(F.interpolate(x, size=s, mode='area'), size=32, mode='nearest')
    if kind == 'jpeg':
        from PIL import Image
        q = int(round(95 - 93 * t)); out = []
        for im in (x.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8):
            b = io.BytesIO(); Image.fromarray(im).save(b, 'JPEG', quality=q); out.append(np.asarray(Image.open(b)))
        return torch.from_numpy(np.stack(out).astype(np.float32) / 255).permute(0, 3, 1, 2).to(x.device)


if __name__ == '__main__':
    import torch
    C = M3.load_cam(); T = lambda a: torch.from_numpy(a.astype(np.float32)).cuda(); Xid, yid = T(C['xid']), C['yid']
    r3 = json.load(open(os.path.join(ROOT, 'results', 'mo3.json'))); nets = []
    for s in range(3):
        net = M3.make(); net.load_state_dict(torch.load(os.path.join(ROOT, 'results', 'mo3_models', f'ibp_2_s{s}.pt'))); net.eval(); nets.append(net)
    delta_id = [r3[f'ibp_2_s{s}']['rel_id']['err_uncert'] - r3[f'ibp_2_s{s}']['rel_id']['err_cert'] for s in range(3)]
    a_real = float(np.mean([r3[f'ibp_2_s{s}']['rel_te']['acc'] for s in range(3)]))
    rho_real = float(np.mean([(r3[f'ibp_2_s{s}']['rel_te']['err_uncert'] - r3[f'ibp_2_s{s}']['rel_te']['err_cert']) / delta_id[s] for s in range(3)]))
    print('A_real %.3f rho_real %.3f delta_id %s' % (a_real, rho_real, np.round(delta_id, 3)), flush=True)
    res = dict(a_real=a_real, rho_real=rho_real, delta_id=delta_id, curves={}, points=[])
    for kind in ('noise', 'blur', 'contrast', 'brightness', 'pixelate', 'jpeg'):
        acc = []
        for t in TS:
            Xc = corrupt(kind, Xid, float(t)); acc.append(float(np.mean([(M3.predict(n, Xc).argmax(1) == yid).mean() for n in nets])))
        res['curves'][kind] = acc; print(kind, 'accuracy vs severity', np.round(acc, 2).tolist(), flush=True)
        for level in (.8, .7, .6, a_real):
            i = int(np.argmin(np.abs(np.array(acc) - level))); ok = abs(acc[i] - level) <= .03
            if not ok: res['points'].append(dict(kind=kind, level=float(level), attained=False)); continue
            Xc = corrupt(kind, Xid, float(TS[i])); rel = [M3.reliab(n, Xc, yid) for n in nets]
            rho = float(np.mean([(r['err_uncert'] - r['err_cert']) / d for r, d in zip(rel, delta_id)]))
            pt = dict(kind=kind, level=float(level), attained=True, t=float(TS[i]), acc=acc[i], rho=rho, cert_rate=float(np.mean([r['cert_rate'] for r in rel])),
                      err_cert=float(np.mean([r['err_cert'] for r in rel])), err_uncert=float(np.nanmean([r['err_uncert'] for r in rel])), auc_radius=float(np.mean([r['auc_radius'] for r in rel])))
            res['points'].append(pt); print(kind, 'level %.2f -> acc %.3f rho %.2f cert_rate %.2f err_cert %.2f' % (level, acc[i], rho, pt['cert_rate'], pt['err_cert']), flush=True)
    A = [p for p in res['points'] if p['attained'] and abs(p['level'] - a_real) < 1e-9]
    res['P1'] = bool(len(A) >= 4 and sum(p['rho'] >= .6 for p in A) >= 4); res['n_attained_at_real_acc'] = len(A)
    pts = [p for p in res['points'] if p['attained']]; res['spearman_rho_acc'] = float(spearmanr([p['acc'] for p in pts], [p['rho'] for p in pts])[0]); res['P2'] = bool(res['spearman_rho_acc'] >= .7)
    json.dump(res, open(OUT, 'w'), indent=1); print('P1', res['P1'], 'attained at real acc', len(A), 'P2', res['P2'], 'spearman %.2f' % res['spearman_rho_acc'])
