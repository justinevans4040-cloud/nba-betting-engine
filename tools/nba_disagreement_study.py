#!/usr/bin/env python3
"""NBA evidence study + walk-forward weights (spread market), by season.

Model margin replicates odin_nba.ratings.project_game from the history
features (home/away rolling net, rest; pace 100, home court 2.8, no travel).
Market = closing spread, no-vig cover probability 0.5. Network = CoverNetwork
trained only on prior seasons. All metrics are out-of-sample.
"""
import json, math, random, sys
from statistics import NormalDist, fmean
import numpy as np
sys.path.insert(0, sys.argv[1])
from odin_nba.history import load_history_csv
from odin_nba.neural import CoverNetwork
from odin_nba.ratings import RatingConfig, rest_adjustment

random.seed(5)
d = load_history_csv(sys.argv[2])
OUT = sys.argv[3]
cfg = RatingConfig()
n = len(d['date'])
def season_of(s):
    y, m = int(s[:4]), int(s[5:7]); return y + 1 if m >= 8 else y
season = np.array([season_of(s) for s in d['date']])
rh = np.array([rest_adjustment(int(x), 0.0, cfg) for x in d['home_rest']])
ra = np.array([rest_adjustment(int(x), 0.0, cfg) for x in d['away_rest']])
model_m = (d['home_net'] - d['away_net']) / 2 + (rh - ra) / 2 + cfg.home_court_points - d['injury_net'] + d['news_net']
mkt_m = -d['closing_spread']
res = d['home_margin'] + d['closing_spread']
keep = res != 0
y = (res > 0).astype(float)

def ll(p, t): p = np.clip(p, 1e-6, 1 - 1e-6); return -(t * np.log(p) + (1 - t) * np.log(1 - p))
def boot(v, B=2000):
    v = list(v)
    if len(v) < 20: return None
    s = sorted(fmean(random.choices(v, k=len(v))) for _ in range(B)); return [round(s[int(.025 * B)], 5), round(s[int(.975 * B)], 5)]
def wilson(k, m, z=1.96):
    if m == 0: return None
    p = k / m; dd = 1 + z * z / m; c = p + z * z / (2 * m); h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)); return [round((c - h) / dd, 3), round((c + h) / dd, 3)]

seasons = sorted(set(season))
rows = []  # OOS predictions
folds = []
for s in seasons:
    tr = (season < s) & keep; te = (season == s) & keep
    if tr.sum() < 2000 or te.sum() == 0: continue
    sd = float(np.std(res[season < s]))
    p_model = np.array([1 - NormalDist(m, sd).cdf(-sp) for m, sp in zip(model_m, d['closing_spread'])])
    sub = {k: v[season < s] for k, v in d.items()}
    net = CoverNetwork(); rep = net.train(sub, holdout_fraction=0.2)
    X = np.column_stack([d[c] for c in ['home_net', 'away_net', 'home_rest', 'away_rest', 'injury_net', 'news_net', 'closing_spread']])
    p_net = net.predict(X) if net._params else np.full(n, .5)
    # fit blend weights on prior seasons (grid, log loss), then apply to season s
    best = None
    for wm in np.linspace(0, 1, 21):
        for wn in np.linspace(0, 1 - wm, int(round((1 - wm) * 20)) + 1):
            p = wm * p_model[tr] + wn * p_net[tr] + (1 - wm - wn) * 0.5
            L = float(np.mean(ll(p, y[tr])))
            if best is None or L < best[0]: best = (L, float(wm), float(wn))
    _, wm, wn = best
    folds.append({'season': int(s), 'train_games': int(tr.sum()), 'w_model': wm, 'w_network': wn, 'w_market': round(1 - wm - wn, 3),
                  'network_internal_holdout_loss': round(rep.holdout_log_loss, 4) if rep.holdout_log_loss == rep.holdout_log_loss else None,
                  'network_enabled_by_old_gate': bool(rep.enabled), 'sd': round(sd, 2)})
    for i in np.where(te)[0]:
        rows.append({'season': int(s), 'y': y[i], 'p_model': p_model[i], 'p_net': float(p_net[i]),
                     'p_blend': wm * p_model[i] + wn * p_net[i] + (1 - wm - wn) * .5,
                     'p_old': 0.5 * (0.5 * p_model[i] + 0.5 * p_net[i]) + 0.25,  # live config: net .5, market .5
                     'gap': abs(model_m[i] - mkt_m[i]), 'model_m': model_m[i], 'mkt_m': mkt_m[i]})

def summarize(rs):
    if not rs: return {'n': 0}
    t = np.array([r['y'] for r in rs]); out = {'n': len(rs)}
    base = ll(np.full(len(t), .5), t)
    for k in ('p_model', 'p_net', 'p_blend', 'p_old'):
        p = np.array([r[k] for r in rs]); L = ll(p, t)
        out[k] = {'logloss': round(float(L.mean()), 5), 'gain_vs_market_ci': boot(base - L), 'brier': round(float(np.mean((p - t) ** 2)), 5)}
    side = [(r['model_m'] > r['mkt_m']) == (r['y'] == 1) for r in rs if abs(r['model_m'] - r['mkt_m']) > 1e-9]
    w = sum(side); out['ats_model_side'] = {'W': w, 'L': len(side) - w, 'rate': round(w / len(side), 4) if side else None,
                                            'ci': wilson(w, len(side)), 'roi_at_-110': round((w * (100 / 110) - (len(side) - w)) / len(side), 4) if side else None}
    return out

res_out = {'notes': __doc__, 'folds': folds, 'oos_all': summarize(rows), 'by_season': {}, 'by_gap_quartile': {}}
for s in sorted({r['season'] for r in rows}):
    res_out['by_season'][str(s)] = summarize([r for r in rows if r['season'] == s])
g = sorted(r['gap'] for r in rows); qs = [g[int(len(g) * q)] for q in (.25, .5, .75)]
for i, name in enumerate([f'Q1<{qs[0]:.2f}', f'Q2 {qs[0]:.2f}-{qs[1]:.2f}', f'Q3 {qs[1]:.2f}-{qs[2]:.2f}', f'Q4>={qs[2]:.2f}']):
    res_out['by_gap_quartile'][name] = summarize([r for r in rows if sum(r['gap'] >= q for q in qs) == i])
recent = [r for r in rows if r['season'] >= 2026]
res_out['oos_current_seasons_2026_2027'] = summarize(recent)
json.dump(res_out, open(OUT, 'w'), indent=1, default=float)
print(json.dumps({'folds': folds[-3:], 'oos_all': res_out['oos_all'], 'recent': res_out['oos_current_seasons_2026_2027']}, default=float))
