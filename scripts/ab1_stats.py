"""AB-1 statistics from results/ab1.json: points with undefined retention (every prediction certified, so no uncertified set) are dropped and counted.
python -P ab1_stats.py -> results/ab1_stats.json"""
import os, json, numpy as np
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = json.load(open(os.path.join(ROOT, 'results', 'ab1.json'))); out = {}
for s, d in R.items():
    P = [p for p in d['points'] if not p['noise']]; ok = [p for p in P if not np.isnan(p['rho'])]; low = [p['rho'] for p in ok if p['r'] <= .5]
    a1 = float(spearmanr([p['r'] for p in ok], [p['rho'] for p in ok])[0]); a2 = float(np.median(low)) if low else None
    a3 = {k: float(np.mean([p['acc'][f'{k}_s{i}'] for p in P for i in range(3)])) for k in ('ibp_0', 'ibp_2', 'noise_16')}
    out[s] = dict(n_points=len(P), n_dropped_undefined=len(P) - len(ok), A1_spearman=a1, A1=bool(a1 >= .7), A2_median_rho_r_le_half=a2, n_low=len(low), A2=bool(a2 <= .6) if low else None,
                  A3=a3, A3_ibp2_minus_std=a3['ibp_2'] - a3['ibp_0'], A3_noise_minus_std=a3['noise_16'] - a3['ibp_0'], acc_id=d['acc_id'], clean={k: v['clean'] for k, v in d['models'].items()},
                  delta_id=d['delta_id'], A4=d['A4'], delta_valid=d['delta_valid'])
    print(s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[s].items() if k in ('n_points', 'n_dropped_undefined', 'A1_spearman', 'A1', 'A2_median_rho_r_le_half', 'n_low', 'A2', 'A3_ibp2_minus_std', 'A4', 'delta_valid')})
json.dump(out, open(os.path.join(ROOT, 'results', 'ab1_stats.json'), 'w'), indent=1)
