"""AB-1 (PREREGISTRATION.md, AAAI-BROAD): does the certificate retention law hold for other architectures and data? Paper A.
Settings: cifar_deep, cifar_mlp (CIFAR-10-C sweep), blood_cnn, organ_cnn (MedMNIST 32 px, 6 graded synthetic corruptions).
Per setting: standard / IBP 2/255 / noise 16/255 nets, 3 seeds, 40 epochs. Resumable. GPU (small).
python -P ab1_arch_data.py [setting ...]    -> results/ab1.json, models in results/ab1_models/"""
import os, sys, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from certnet import CNN
import mo2b_cifar as M2
from scipy.stats import spearmanr
OUT = os.path.join(ROOT, 'results', 'ab1.json'); MD = os.path.join(ROOT, 'results', 'ab1_models'); CD = M2.CD
KINDS = [('ibp', 0), ('ibp', 2), ('noise', 16)]; SETTINGS = ['cifar_deep', 'cifar_mlp', 'blood_cnn', 'organ_cnn']
NOISEC = ['gaussian_noise', 'shot_noise', 'impulse_noise']; NIMG = 2000
MEDK = ['noise', 'blur', 'contrast', 'brightness', 'pixelate', 'jpeg']; LEVELS = [i / 8 for i in range(1, 9)]


def make(arch, K):
    import torch.nn as nn
    if arch == 'cnn':
        return nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                             nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Linear(512, K)).cuda()
    if arch == 'deep':
        return nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(),
                             nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * 8 * 8, 256), nn.ReLU(), nn.Linear(256, K)).cuda()
    if arch == 'mlp':
        return nn.Sequential(nn.Flatten(), nn.Linear(3072, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, K)).cuda()


def load_data(setting):
    import torch, torch.nn.functional as F
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda()
    if setting.startswith('cifar'):
        tr = np.load(os.path.join(ROOT, 'data', 'cifar', 'c10_np.npz')); te = np.load(os.path.join(ROOT, 'data', 'cifar', 'test.npz'))
        return T(tr['x']), torch.from_numpy(tr['y'].astype(np.int64)).cuda(), T(te['x']), te['y'].astype(int), 10
    name = {'blood_cnn': 'bloodmnist', 'organ_cnn': 'organamnist'}[setting]; d = np.load(os.path.join(ROOT, 'data', 'medmnist', name + '_224.npz'))
    def prep(a):
        if a.ndim == 3: a = np.repeat(a[..., None], 3, 3)
        out = []
        for i in range(0, len(a), 2000): out.append(F.avg_pool2d(torch.from_numpy(a[i:i + 2000]).permute(0, 3, 1, 2).float().cuda() / 255, 7))
        return torch.cat(out).contiguous()
    ytr, yte = d['train_labels'].ravel().astype(np.int64), d['test_labels'].ravel().astype(int)
    return prep(d['train_images']), torch.from_numpy(ytr).cuda(), prep(d['test_images']), yte, int(ytr.max() + 1)


def train(X, Y, K, arch, kind, v, seed, ep=40, bs=128):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = make(arch, K); opt = torch.optim.Adam(net.parameters(), 1e-3); n = len(X)
    steps = ep * (n // bs); k = 0; g = torch.Generator(device='cuda').manual_seed(seed)
    for e in range(ep):
        p = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            j = torch.from_numpy(p[i:i + bs]).cuda(); xb = M2.augment(X[j], g); yb = Y[j]
            if kind == 'noise': xb = (xb + v / 255 * torch.randn_like(xb)).clamp(0, 1)
            loss = F.cross_entropy(net(xb), yb)
            if kind == 'ibp' and v > 0:
                frac = min(1.0, max(0.0, (k / steps - 0.1) / 0.5)); eps = v / 255 * frac; kap = 1 - 0.5 * frac
                if eps > 0:
                    lo, hi = CNN.ibp(net, (xb - eps).clamp(0, 1), (xb + eps).clamp(0, 1)); oh = F.one_hot(yb, K).bool()
                    loss = kap * loss + (1 - kap) * F.cross_entropy(torch.where(oh, lo, hi), yb)
            opt.zero_grad(); loss.backward(); opt.step(); k += 1
    net.eval(); return net


def shift_sets(setting, Xte, yte):
    """yield (name, noise_flag, X (cuda), y) for the shift series"""
    import torch
    from ps1_matched_corruption import corrupt
    T = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous().cuda()
    if setting.startswith('cifar'):
        yc = np.load(os.path.join(CD, 'labels.npy')).astype(int)
        for c in M2.CORR:
            A = np.load(os.path.join(CD, c + '.npy'))
            for sev in range(1, 6):
                lo = (sev - 1) * 10000; yield f'{c}_{sev}', c in NOISEC, T(A[lo:lo + NIMG]), yc[lo:lo + NIMG]
    else:
        X = Xte[2000:2000 + NIMG]; y = yte[2000:2000 + NIMG]
        for c in MEDK:
            for t in LEVELS: yield f'{c}_{t:.3f}', c == 'noise', corrupt(c, X, t), y


def run_setting(setting, res):
    import torch
    arch = setting.split('_')[1]; Xtr, Ytr, Xte, yte, K = load_data(setting); nets = {}; os.makedirs(MD, exist_ok=True)
    R = res.setdefault(setting, dict(K=K, models={}))
    for kind, v in KINDS:
        for seed in (0, 1, 2):
            key = f'{kind}_{v}_s{seed}'; pth = os.path.join(MD, f'{setting}_{key}.pt'); net = make(arch, K)
            if os.path.exists(pth): net.load_state_dict(torch.load(pth)); net.eval()
            else:
                t0 = time.time(); net = train(Xtr, Ytr, K, arch, kind, v, seed); torch.save(net.state_dict(), pth); print(setting, key, 'trained %.0fs' % (time.time() - t0), flush=True)
            nets[key] = net
    ids = {}
    for key, net in nets.items():
        P = M2.predict(net, Xte); R['models'][key] = dict(clean=float((P.argmax(1) == yte).mean()), cert2=float(CNN.cert(net, Xte, yte, 2 / 255)))
        if key.startswith('ibp_2'): ids[key] = M2.reliab(net, Xte[:NIMG], yte[:NIMG]); R['models'][key]['rel_id'] = ids[key]
    acc_id = float(np.mean([ids[k]['acc'] for k in ids])); delta = {k: ids[k]['err_uncert'] - ids[k]['err_cert'] for k in ids}
    R['acc_id'] = acc_id; R['delta_id'] = delta; pts = []
    for name, noise, X, y in shift_sets(setting, Xte, yte):
        rec = dict(name=name, noise=bool(noise), acc={}); rhos = []
        for key, net in nets.items(): rec['acc'][key] = float((M2.predict(net, X).argmax(1) == y).mean())
        rel = [M2.reliab(nets[k], X, y) for k in ids]; accs = float(np.mean([r['acc'] for r in rel])); rho = float(np.nanmean([(r['err_uncert'] - r['err_cert']) / delta[k] for r, k in zip(rel, ids)]))
        e = [1 - r['acc'] for r in rel]; q = [r['cert_rate'] for r in rel]; ec = [r['err_cert'] for r in rel]
        rec.update(acc_ibp2=accs, rho=rho, r=(accs - 1 / K) / (acc_id - 1 / K), cert_rate=float(np.mean(q)), P1_ok=bool(all((np.isnan(c) or c >= (ee - (1 - qq)) / max(qq, 1e-9) - 1e-9) for c, ee, qq in zip(ec, e, q))))
        pts.append(rec)
    R['points'] = pts; P = [p for p in pts if not p['noise']]
    R['A1_spearman'] = float(spearmanr([p['r'] for p in P], [p['rho'] for p in P])[0]); R['A1'] = bool(R['A1_spearman'] >= .7)
    low = [p['rho'] for p in P if p['r'] <= .5]; R['A2_median_rho_r_le_half'] = float(np.median(low)) if low else None; R['n_low'] = len(low); R['A2'] = bool(low and np.median(low) <= .6) if low else None
    mean_acc = lambda kd: float(np.mean([p['acc'][f'{kd}_s{s}'] for p in P for s in range(3)]))
    R['A3'] = dict(std=mean_acc('ibp_0'), ibp2=mean_acc('ibp_2'), noise16=mean_acc('noise_16')); R['A3']['ibp2_minus_std'] = R['A3']['ibp2'] - R['A3']['std']
    R['A4'] = bool(all(p['P1_ok'] for p in pts)); R['delta_valid'] = bool(all(d >= .10 for d in delta.values()))
    print(setting, 'A1 %.2f %s | A2 median %s (n=%d) %s | A3 ibp2-std %.3f | A4 %s | delta valid %s' % (R['A1_spearman'], R['A1'], R['A2_median_rho_r_le_half'], R['n_low'], R['A2'], R['A3']['ibp2_minus_std'], R['A4'], R['delta_valid']), flush=True)


if __name__ == '__main__':
    todo = sys.argv[1:] or SETTINGS; res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for s in todo:
        if s in res and 'A1' in res[s]: continue
        run_setting(s, res); json.dump(res, open(OUT, 'w'), indent=1)
