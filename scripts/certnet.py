"""IBP-certified CNN used by all experiments: architecture, interval bound propagation, certified training, certified accuracy."""
import numpy as np


class CNN:
    @staticmethod
    def make(K):
        import torch.nn as nn
        return nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                             nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 16 * 16, 256), nn.ReLU(), nn.Linear(256, K)).cuda()

    @staticmethod
    def ibp(net, lo, hi):
        import torch.nn as nn
        for L in net:
            if isinstance(L, (nn.Conv2d, nn.Linear)):
                c, r = (hi + lo) / 2, (hi - lo) / 2
                c = L(c); r = (nn.functional.conv2d(r, L.weight.abs(), None, L.stride, L.padding) if isinstance(L, nn.Conv2d) else r @ L.weight.abs().T)
                lo, hi = c - r, c + r
            elif isinstance(L, nn.ReLU): lo, hi = lo.clamp(min=0), hi.clamp(min=0)
            else: lo, hi = L(lo), L(hi)
        return lo, hi

    @staticmethod
    def train(X, y, K, eps_train, seed=0, ep=40):
        import torch, torch.nn.functional as F
        torch.manual_seed(seed); rng = np.random.default_rng(seed); net = CNN.make(K); opt = torch.optim.Adam(net.parameters(), 1e-3); Y = torch.from_numpy(y).cuda(); n = len(X)
        steps = ep * (n // 64); k = 0
        for e in range(ep):
            p = rng.permutation(n)
            for i in range(0, n - 63, 64):
                j = p[i:i + 64]; xb = X[j].cuda(); yb = Y[j]; frac = min(1.0, max(0.0, (k / steps - 0.1) / 0.5)); eps = eps_train * frac; kap = 1 - 0.5 * frac
                loss = F.cross_entropy(net(xb), yb)
                if eps_train > 0 and eps > 0:
                    lo, hi = CNN.ibp(net, (xb - eps).clamp(0, 1), (xb + eps).clamp(0, 1)); oh = F.one_hot(yb, K).bool()
                    worst = torch.where(oh, lo, hi); loss = kap * loss + (1 - kap) * F.cross_entropy(worst, yb)
                opt.zero_grad(); loss.backward(); opt.step(); k += 1
        return net

    @staticmethod
    def cert(net, X, y, eps):
        import torch
        Y = torch.from_numpy(y).cuda(); ok = []
        with torch.no_grad():
            for s in range(0, len(X), 200):
                xb = X[s:s + 200].cuda(); lo, hi = CNN.ibp(net, (xb - eps).clamp(0, 1), (xb + eps).clamp(0, 1)); yb = Y[s:s + 200]
                lt = lo[torch.arange(len(yb)), yb]; hi2 = hi.clone(); hi2[torch.arange(len(yb)), yb] = -1e9; ok.append(((lt > hi2.max(1).values) & (net(xb).argmax(1) == yb)).cpu())
        return torch.cat(ok).float().mean().item()


