#!/usr/bin/env python3
"""NBA walk-forward scorecard against real closing lines (spread, total, moneyline).

Sources (real only; a missing price excludes the game from that market, never imputed):
  * ESPN core API odds per game (nba_espn_odds.json from nba_espn_odds_fetch.py), 2017-18 onward, with prices.
  * sportsbookreviewsonline.com archives (nba_sbr_archive.json), 2007-08 .. 2022-23: closing spread/total
    (no spread/total prices -> hit-rate only) and closing moneylines (priced -> ROI). Also the cross-check source.
Model = the engine's history projection (odin_nba.learning.history_model_margin / ratings.project_game reduced to
rolling team form, rest and home court), recalibrated season-by-season on PRIOR seasons only (OLS a+b*x, sd of
residuals). Totals use the same projection with rolling points for/against. Moneyline = P(margin>0).

usage: nba_history_score.py SCHEDULE_JSON ESPN_ODDS_JSON SBR_JSON LEDGER_DB OUT_LINES_DB OUT_JSON
"""
from __future__ import annotations

import json
import math
import os
import random
import sqlite3
import statistics
import sys
import tempfile
from collections import defaultdict, deque, Counter
from datetime import date as Date, datetime, timezone

ND = statistics.NormalDist()
WINDOW = 20              # engine's update_nba_history.build_rows window
MIN_PRIOR = 10           # a team needs this many prior games for rolling form to be meaningful
FIRST_TRAIN_SEASONS = 2  # engine's min_train_games = two full seasons
HCA = 2.8                # odin_nba.ratings.RatingConfig.home_court_points (engine default, read below if available)
B2B, RESTED = -2.2, 0.8  # RatingConfig back_to_back_per100 / well_rested_per100
EDGES = (0, 1, 2, 3, 4, 6, None)
BOOT = 2000


def try_engine_config():
    global HCA, B2B, RESTED
    try:
        sys.path.insert(0, os.path.expanduser("~/.local/share/odin-lineforge-nba/app"))
        from odin_nba.ratings import RatingConfig
        c = RatingConfig()
        HCA, B2B, RESTED = c.home_court_points, c.back_to_back_per100, c.well_rested_per100
    except Exception as e:  # keep the documented engine defaults
        print("engine config not importable, using documented defaults:", e)


def dec(a):
    return 1 + (a / 100 if a > 0 else 100 / -a)


def imp(a):
    return 1 / dec(a)


def novig(a, b):
    pa, pb = imp(a), imp(b)
    return pa / (pa + pb)


def clamp(p):
    return min(max(p, 1e-6), 1 - 1e-6)


def logit(p):
    p = clamp(p)
    return math.log(p / (1 - p))


def sig(x):
    return 1 / (1 + math.exp(-x))


def season_of(d):
    y, m = int(d[:4]), int(d[5:7])
    return y + 1 if m >= 8 else y          # labelled by the year the season ends (engine convention)


def ols(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx if sxx else 0.0
    a = my - b * mx
    sd = math.sqrt(sum((c - a - b * xx) ** 2 for xx, c in zip(x, y)) / max(1, n - 2))
    return a, b, sd


def wilson(w, n):
    if n == 0:
        return None
    p, z = w / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def cluster_boot(bets, seed=7):
    """bets: list of (cluster, profit). Bootstrap over clusters (game dates) -> 95% CI of ROI."""
    if len(bets) < 2:
        return None
    by = defaultdict(list)
    for c, p in bets:
        by[c].append(p)
    keys = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(BOOT):
        s = n = 0
        for k in (rng.choice(keys) for _ in keys):
            s += sum(by[k])
            n += len(by[k])
        vals.append(s / n)
    vals.sort()
    return [round(vals[int(0.025 * BOOT)], 4), round(vals[int(0.975 * BOOT) - 1], 4)]


# ---------------------------------------------------------------- sources
BOUNDS = {"spread": 60.0, "total_lo": 100.0, "total_hi": 400.0}   # replaced by data-derived bounds in load_games


def half_point(v):
    return v is not None and abs(v * 2 - round(v * 2)) < 1e-9


def valid_spread(v):
    """Same data-derived test as tools/repair_history_spreads.py: a half-point multiple no larger than the largest
    final margin in the data. American prices such as -110 (seen in ESPN BET 2022-23 'close' fields) fail it."""
    return half_point(v) and abs(v) <= BOUNDS["spread"]


def valid_total(v):
    return half_point(v) and BOUNDS["total_lo"] <= v <= BOUNDS["total_hi"]


def valid_price(v):
    return v is not None and 100 <= abs(v) <= 100000


def espn_pick(rec):
    """One pregame line set per game from ESPN: prefer an item with valid explicit 'close' values; else the first
    non-live item's listed line. Each market keeps its line and prices from the same phase. Invalid -> None."""
    items = rec.get("items") or []
    if not items:
        return None
    def close_ok(it):
        return valid_spread(it["home"]["close"]["point_spread"]) or valid_total(it["totals"]["close"]["total"])
    items = sorted(items, key=lambda it: (0 if close_ok(it) else 1, it.get("priority") or 0))
    it = items[0]
    hc, ac, tc = it["home"]["close"], it["away"]["close"], it["totals"]["close"]
    out = {"provider": it.get("provider"), "has_close": close_ok(it)}
    if valid_spread(hc["point_spread"]):
        out["home_line"], out["home_spread_odds"], out["away_spread_odds"] = hc["point_spread"], hc["spread_price"], ac["spread_price"]
    elif valid_spread(it.get("spread")):
        out["home_line"], out["home_spread_odds"], out["away_spread_odds"] = it["spread"], it.get("home_spread_odds"), it.get("away_spread_odds")
    else:
        out["home_line"] = out["home_spread_odds"] = out["away_spread_odds"] = None
    if valid_total(tc["total"]):
        out["total"], out["over_odds"], out["under_odds"] = tc["total"], tc["over"], tc["under"]
    elif valid_total(it.get("over_under")):
        out["total"], out["over_odds"], out["under_odds"] = it["over_under"], it.get("over_odds"), it.get("under_odds")
    else:
        out["total"] = out["over_odds"] = out["under_odds"] = None
    if valid_price(hc["moneyline"]) and valid_price(ac["moneyline"]):
        out["home_ml"], out["away_ml"] = hc["moneyline"], ac["moneyline"]
    else:
        out["home_ml"], out["away_ml"] = it.get("home_ml"), it.get("away_ml")
    hf = it.get("home_favorite")
    out["sign_conflict"] = bool(out["home_line"] not in (None, 0) and hf is not None and ((out["home_line"] < 0) != bool(hf)))
    for a, b in (("home_spread_odds", "away_spread_odds"), ("over_odds", "under_odds"), ("home_ml", "away_ml")):
        if not (valid_price(out[a]) and valid_price(out[b])):
            out[a] = out[b] = None
    return out


def load_games(schedule_path, espn_path, sbr_path):
    sched = json.load(open(schedule_path))
    espn = json.load(open(espn_path))["games"]
    sbr = json.load(open(sbr_path))
    sbr_games = sbr["games"]
    finals = [(float(g["home_score"]), float(g["away_score"])) for g in sched
              if g.get("home_score") is not None and g.get("away_score") is not None and (g["home_score"] or g["away_score"])]
    finals += [(g["home_score"], g["away_score"]) for g in sbr_games]
    BOUNDS["spread"] = max(abs(h - a) for h, a in finals)
    BOUNDS["total_lo"] = min(h + a for h, a in finals)
    BOUNDS["total_hi"] = max(h + a for h, a in finals)
    for g in sbr_games:            # same validity tests for the second source
        if not valid_spread(g["close_home_spread"]):
            g["close_home_spread"] = None
        if not valid_total(g["close_total"]):
            g["close_total"] = None
        if not (valid_price(g["home_ml"]) and valid_price(g["away_ml"])):
            g["home_ml"] = g["away_ml"] = None
    # index SBR by (date, home_score, away_score) for matching; allow +-1 day (late tips / time zones)
    sidx = defaultdict(list)
    for g in sbr_games:
        sidx[(g["date"], g["home_score"], g["away_score"])].append(g)
    games, name_votes = [], defaultdict(Counter)
    match_stats = Counter()
    for g in sched:
        if g.get("home_score") is None or g.get("away_score") is None or not g.get("id"):
            continue
        hs, as_ = float(g["home_score"]), float(g["away_score"])
        if hs == 0 and as_ == 0:
            continue
        rec = {"gid": g["id"], "date": g["date"], "season": season_of(g["date"]), "home": g["home_abbr"], "away": g["away_abbr"],
               "hs": hs, "as": as_, "src": "espn"}
        e = espn.get(g["id"])
        rec["espn"] = espn_pick(e) if e and e.get("status") == "ok" else None
        m = None
        d0 = Date.fromisoformat(g["date"])
        for dd in (0, -1, 1):
            k = ((d0.fromordinal(d0.toordinal() + dd)).isoformat(), hs, as_)
            if sidx.get(k):
                m = sidx[k][0]
                break
        rec["sbr"] = m
        if m:
            name_votes[m["home_team"]][g["home_abbr"]] += 1
            name_votes[m["away_team"]][g["away_abbr"]] += 1
            match_stats["matched"] += 1
        elif g["date"] < "2023-07-01":
            match_stats["unmatched_in_sbr_era"] += 1
        games.append(rec)
    name_map = {n: c.most_common(1)[0][0] for n, c in name_votes.items()}
    first_espn = min(g["date"] for g in games)
    # older SBR-only seasons
    unmapped = Counter()
    for m in sbr_games:
        if m["date"] >= first_espn:
            continue
        h, a = name_map.get(m["home_team"]), name_map.get(m["away_team"])
        if h is None:
            unmapped[m["home_team"]] += 1
            h = "SBR:" + m["home_team"]
        if a is None:
            unmapped[m["away_team"]] += 1
            a = "SBR:" + m["away_team"]
        games.append({"gid": f"sbr-{m['date']}-{m['home_team']}-{m['away_team']}", "date": m["date"], "season": season_of(m["date"]),
                      "home": h, "away": a, "hs": m["home_score"], "as": m["away_score"], "src": "sbr", "espn": None, "sbr": m})
    games.sort(key=lambda r: (r["date"], r["gid"]))
    return games, {"validity_bounds": dict(BOUNDS), "sbr_match": dict(match_stats), "sbr_name_map": name_map, "sbr_unmapped_names": dict(unmapped),
                   "sbr_report": sbr["report"]}


def add_features(games):
    """Rolling pregame form per team (strictly prior games): net margin, points for/against; rest days."""
    hist = defaultdict(lambda: deque(maxlen=WINDOW))
    last = {}
    for g in games:
        h, a = hist[g["home"]], hist[g["away"]]
        g["ok_feat"] = len(h) >= MIN_PRIOR and len(a) >= MIN_PRIOR
        if g["ok_feat"]:
            g["h_net"] = sum(x[0] for x in h) / len(h)
            g["a_net"] = sum(x[0] for x in a) / len(a)
            g["h_pf"] = sum(x[1] for x in h) / len(h)
            g["h_pa"] = sum(x[2] for x in h) / len(h)
            g["a_pf"] = sum(x[1] for x in a) / len(a)
            g["a_pa"] = sum(x[2] for x in a) / len(a)
        d = Date.fromisoformat(g["date"])
        for side, team in (("h", g["home"]), ("a", g["away"])):
            r = (d - last[team]).days - 1 if team in last else 3
            g[f"{side}_rest"] = max(0, min(r, 5))
        if g["ok_feat"]:
            def radj(r):
                return B2B if r == 0 else (RESTED if r >= 3 else 0.0)
            # engine history projection (learning.history_model_margin): (net_h - net_a)/2 + rest/2 + HCA
            g["m"] = (g["h_net"] - g["a_net"]) / 2 + (radj(g["h_rest"]) - radj(g["a_rest"])) / 2 + HCA
            # ratings.project_game with rolling points as the offence/defence ratings (pace folded in)
            g["t"] = (g["h_pf"] + g["a_pa"]) / 2 + (g["a_pf"] + g["h_pa"]) / 2
        hist[g["home"]].append((g["hs"] - g["as"], g["hs"], g["as"]))
        hist[g["away"]].append((g["as"] - g["hs"], g["as"], g["hs"]))
        last[g["home"]] = last[g["away"]] = d
    return games


XCHECK_LINE_TOL = 0.5     # a half point: the smallest line step books use
XCHECK_PROB_TOL = 0.03    # moneyline no-vig probability tolerance between the two sources


def lines_for(g):
    """Scoring line set. ESPN (priced) is used for a market only when it is valid and, where the independent SBR
    closing line exists, agrees with it (line within a half point / ML no-vig within 3 points); otherwise the SBR
    close is used (spread/total unpriced -> hit-rate only; ML priced). Nothing is imputed."""
    e, s = g.get("espn"), g.get("sbr")
    L = {"src": None, "home_line": None, "hso": None, "aso": None, "total": None, "oo": None, "uo": None, "hml": None, "aml": None,
         "src_spread": None, "src_total": None, "src_ml": None}
    e_ok = bool(e and not e["sign_conflict"])
    if e_ok and e["home_line"] is not None and (not s or s["close_home_spread"] is None
                                                or abs(e["home_line"] - s["close_home_spread"]) <= XCHECK_LINE_TOL):
        L.update(home_line=e["home_line"], hso=e["home_spread_odds"], aso=e["away_spread_odds"], src_spread="espn")
    elif s and s["close_home_spread"] is not None:
        L.update(home_line=s["close_home_spread"], src_spread="sbr")
    if e_ok and e["total"] is not None and (not s or s["close_total"] is None or abs(e["total"] - s["close_total"]) <= XCHECK_LINE_TOL):
        L.update(total=e["total"], oo=e["over_odds"], uo=e["under_odds"], src_total="espn")
    elif s and s["close_total"] is not None:
        L.update(total=s["close_total"], src_total="sbr")
    e_ml = e_ok and e["home_ml"] is not None and e["away_ml"] is not None
    s_ml = bool(s and s["home_ml"] is not None and s["away_ml"] is not None)
    if e_ml and (not s_ml or abs(novig(e["home_ml"], e["away_ml"]) - novig(s["home_ml"], s["away_ml"])) <= XCHECK_PROB_TOL):
        L.update(hml=e["home_ml"], aml=e["away_ml"], src_ml="espn")
    elif s_ml:
        L.update(hml=s["home_ml"], aml=s["away_ml"], src_ml="sbr")
    return L


# ---------------------------------------------------------------- walk-forward
def walk_forward(games):
    usable = [g for g in games if g["ok_feat"]]
    seasons = sorted({g["season"] for g in usable})
    out, fits = [], []
    for S in seasons[FIRST_TRAIN_SEASONS:]:
        tr = [g for g in usable if g["season"] < S]
        te = [g for g in usable if g["season"] == S]
        am, bm, sdm = ols([g["m"] for g in tr], [g["hs"] - g["as"] for g in tr])
        at, bt, sdt = ols([g["t"] for g in tr], [g["hs"] + g["as"] for g in tr])
        fits.append({"season": S, "train_games": len(tr), "margin_a": round(am, 3), "margin_b": round(bm, 3), "margin_sd": round(sdm, 3),
                     "total_a": round(at, 3), "total_b": round(bt, 3), "total_sd": round(sdt, 3)})
        for g in te:
            g2 = dict(g, mu_m=am + bm * g["m"], sd_m=sdm, mu_t=at + bt * g["t"], sd_t=sdt)
            out.append(g2)
    return out, fits


def market_row(g, market, variant):
    """variant engine: side from the RAW engine number vs the line (what the live product shows);
    refit: side from walk-forward calibrated prob vs no-vig market prob (needs prices)."""
    L = lines_for(g)
    margin, total = g["hs"] - g["as"], g["hs"] + g["as"]
    if market == "spread":
        if L.get("home_line") is None:
            return None
        hl = L["home_line"]
        pm = 1 - ND.cdf((-hl - g["mu_m"]) / g["sd_m"])
        priced = L["hso"] is not None and L["aso"] is not None
        pk = novig(L["hso"], L["aso"]) if priced else None
        diff = margin + hl
        res = 1 if diff > 0 else (0 if diff < 0 else None)
        gap = abs(g["m"] + hl)
        if variant == "engine":
            side = g["m"] + hl > 0
        else:
            if not priced:
                return None
            side = pm > pk
        pa, pb = L["hso"], L["aso"]
    elif market == "total":
        if L.get("total") is None:
            return None
        tl = L["total"]
        pm = 1 - ND.cdf((tl - g["mu_t"]) / g["sd_t"])
        priced = L["oo"] is not None and L["uo"] is not None
        pk = novig(L["oo"], L["uo"]) if priced else None
        diff = total - tl
        res = 1 if diff > 0 else (0 if diff < 0 else None)
        gap = abs(g["t"] - tl)
        if variant == "engine":
            side = g["t"] > tl
        else:
            if not priced:
                return None
            side = pm > pk
        pa, pb = L["oo"], L["uo"]
    else:
        if L.get("hml") is None or L.get("aml") is None or abs(L["hml"]) < 100 or abs(L["aml"]) < 100:
            return None
        pm = 1 - ND.cdf((0 - g["mu_m"]) / g["sd_m"])
        pk = novig(L["hml"], L["aml"])
        priced = True
        res = 1 if margin > 0 else 0
        gap = abs(g["m"] + L["home_line"]) if L.get("home_line") is not None else None
        side = pm > pk
        pa, pb = L["hml"], L["aml"]
    src = {"spread": L["src_spread"], "total": L["src_total"], "moneyline": L["src_ml"]}[market]
    return {"pm": pm, "pk": pk, "res": res, "gap": gap, "side": side, "pa": pa, "pb": pb, "priced": priced, "src": src}


def summarize(items):
    W = Lc = P = 0
    bets, ll_m, ll_k, br_m, br_k, nprob = [], 0.0, 0.0, 0.0, 0.0, 0
    priced_n = 0
    for g, r in items:
        if r["res"] is None:
            P += 1
            o, pr = "P", 0.0
        else:
            won = (r["res"] == 1) == r["side"]
            o = "W" if won else "L"
            if r["priced"]:
                price = r["pa"] if r["side"] else r["pb"]
                pr = dec(price) - 1 if won else -1.0
        W += o == "W"
        Lc += o == "L"
        if r["priced"]:
            priced_n += 1
            bets.append((g["date"], pr if o != "P" else 0.0))
        if r["res"] is not None and r["pk"] is not None:
            y = r["res"]
            pm, pk = clamp(r["pm"]), clamp(r["pk"])
            ll_m += -(y * math.log(pm) + (1 - y) * math.log(1 - pm))
            ll_k += -(y * math.log(pk) + (1 - y) * math.log(1 - pk))
            br_m += (pm - y) ** 2
            br_k += (pk - y) ** 2
            nprob += 1
    n = W + Lc + P
    if n == 0:
        return {"n": 0}
    out = {"n": n, "W": W, "L": Lc, "P": P, "hit_rate": round(W / (W + Lc), 4) if W + Lc else None, "hit_ci": wilson(W, W + Lc),
           "priced_n": priced_n}
    if bets:
        out["roi"] = round(sum(p for _, p in bets) / len(bets), 4)
        out["roi_ci"] = cluster_boot(bets)
    if nprob:
        out.update(logloss_model=round(ll_m / nprob, 5), logloss_market=round(ll_k / nprob, 5),
                   brier_model=round(br_m / nprob, 5), brier_market=round(br_k / nprob, 5), prob_n=nprob)
    return out


def blend_eval(rows_by_season):
    seasons = sorted(rows_by_season)
    grid = [i / 20 for i in range(21)]
    ll_b = ll_k = 0.0
    n, ws = 0, {}
    for i, S in enumerate(seasons):
        prior = [r for s in seasons[:i] for r in rows_by_season[s]]
        if len(prior) < 500:
            continue
        def ll(w, rows):
            t = 0.0
            for r in rows:
                p = clamp(sig(w * logit(r["pm"]) + (1 - w) * logit(r["pk"])))
                t += -(r["res"] * math.log(p) + (1 - r["res"]) * math.log(1 - p))
            return t / len(rows)
        w = min(grid, key=lambda w: ll(w, prior))
        ws[str(S)] = w
        for r in rows_by_season[S]:
            p = clamp(sig(w * logit(r["pm"]) + (1 - w) * logit(r["pk"])))
            pk = clamp(r["pk"])
            ll_b += -(r["res"] * math.log(p) + (1 - r["res"]) * math.log(1 - p))
            ll_k += -(r["res"] * math.log(pk) + (1 - r["res"]) * math.log(1 - pk))
            n += 1
    return {"oos_games": n, "logloss_blend": round(ll_b / n, 5) if n else None, "logloss_market": round(ll_k / n, 5) if n else None,
            "weight_on_odin_by_season": ws}


def bucket_label(lo, hi):
    return f"{lo:g}-{hi:g} pts" if hi is not None else f">={lo:g} pts"


def evaluate(wf):
    out = {}
    for market in ("spread", "total", "moneyline"):
        M = {}
        for variant in (("engine", "refit") if market != "moneyline" else ("refit",)):
            items = [(g, r) for g in wf for r in [market_row(g, market, variant)] if r is not None]
            bys = defaultdict(list)
            for g, r in items:
                bys[g["season"]].append((g, r))
            V = {"all": summarize(items), "by_season": {str(s): summarize(v) for s, v in sorted(bys.items())},
                 "by_source": {src: summarize([(g, r) for g, r in items if r["src"] == src]) for src in ("espn", "sbr")},
                 "by_bucket": {}}
            for lo, hi in zip(EDGES[:-1], EDGES[1:]):
                sub = [(g, r) for g, r in items if r["gap"] is not None and r["gap"] >= lo and (hi is None or r["gap"] < hi)]
                V["by_bucket"][bucket_label(lo, hi)] = dict(summarize(sub), gap_min=lo, gap_max=hi)
            if variant == "refit":
                V["blend"] = blend_eval({s: [r for _, r in v if r["res"] is not None and r["pk"] is not None] for s, v in bys.items()})
            M[variant] = V
        M["gap_measure"] = "abs(engine projected total - closing total)" if market == "total" else "abs(engine projected home margin - closing home margin)"
        out[market] = M
    return out


# ---------------------------------------------------------------- cross-check ESPN vs SBR
def cross_check(games):
    rows = [(g["espn"], g["sbr"], g["season"]) for g in games if g.get("espn") and g.get("sbr")]
    res = {"games_with_both": len(rows)}
    for name, ek, sk in (("spread", "home_line", "close_home_spread"), ("total", "total", "close_total")):
        d = [abs(e[ek] - s[sk]) for e, s, _ in rows if e[ek] is not None and s[sk] is not None]
        res[name] = {"n": len(d), "exact": round(sum(x == 0 for x in d) / len(d), 4) if d else None,
                     "within_0.5": round(sum(x <= 0.5 for x in d) / len(d), 4) if d else None,
                     "within_1.5": round(sum(x <= 1.5 for x in d) / len(d), 4) if d else None,
                     "median_abs_diff": statistics.median(d) if d else None,
                     "sign_disagree": sum(1 for e, s, _ in rows if e[ek] is not None and s[sk] is not None and name == "spread"
                                          and e[ek] * s[sk] < 0 and abs(e[ek]) > 1 and abs(s[sk]) > 1)}
    d = [abs(novig(e["home_ml"], e["away_ml"]) - novig(s["home_ml"], s["away_ml"])) for e, s, _ in rows
         if None not in (e["home_ml"], e["away_ml"], s["home_ml"], s["away_ml"]) and abs(s["home_ml"]) >= 100 and abs(s["away_ml"]) >= 100]
    res["moneyline_novig_prob"] = {"n": len(d), "median_abs_diff": round(statistics.median(d), 4) if d else None,
                                   "within_0.03": round(sum(x <= 0.03 for x in d) / len(d), 4) if d else None}
    by_season = {}
    for season in sorted({x[2] for x in rows}):
        rs = [(e, s_) for e, s_, ss in rows if ss == season]
        dsp = [abs(e["home_line"] - s_["close_home_spread"]) for e, s_ in rs if e["home_line"] is not None and s_["close_home_spread"] is not None]
        dto = [abs(e["total"] - s_["close_total"]) for e, s_ in rs if e["total"] is not None and s_["close_total"] is not None]
        by_season[str(season)] = {"n": len(rs), "spread_within_0.5": round(sum(x <= 0.5 for x in dsp) / len(dsp), 4) if dsp else None,
                                  "total_within_0.5": round(sum(x <= 0.5 for x in dto) / len(dto), 4) if dto else None}
    res["by_season"] = by_season
    sp = Counter((e["home_spread_odds"], e["away_spread_odds"]) for e, _, _ in rows)
    res["espn_spread_price_pairs_top"] = [[str(k), v] for k, v in sp.most_common(5)]
    return res


# ---------------------------------------------------------------- live ledger (2026-27)
def live_ledger(db):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    out = {}
    origins = Counter(r[0] for r in con.execute("SELECT origin FROM observation_origin"))
    for market in ("spread", "total", "moneyline"):
        items = []
        for s in con.execute("SELECT * FROM settled WHERE market = ?", (market,)):
            o = con.execute("""SELECT o.* FROM observations o WHERE o.event_id = ? AND o.market = ? AND o.observed_at < ?
                               ORDER BY o.observed_at DESC LIMIT 1""", (s["event_id"], market, s["commence_time"].replace("Z", "+00:00"))).fetchone()
            if not o or o["odds_a"] is None or o["odds_b"] is None or o["model_a"] is None or s["outcome_a"] is None:
                continue
            pk = novig(o["odds_a"], o["odds_b"])
            side = o["model_a"] > pk
            res = None if s["outcome_a"] == 0.5 else int(s["outcome_a"] >= 1)
            items.append(({"date": s["commence_time"][:10]},
                          {"pm": o["model_a"], "pk": pk, "res": res, "side": side, "pa": o["odds_a"], "pb": o["odds_b"], "priced": True,
                           "gap": None, "src": "ledger"}))
        out[market] = summarize(items)
    con.close()
    out["observation_origins"] = dict(origins)
    out["note"] = "model side (model_a vs no-vig) at the last pregame observation, real quoted prices; engine shows PASS on all of these"
    return out


def write_lines_db(path, games):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".nba_hist_lines.", suffix=".sqlite3", dir=d)
    os.close(fd)
    con = sqlite3.connect(tmp)
    con.execute("""CREATE TABLE historical_closing_lines (game_key TEXT PRIMARY KEY, espn_event_id TEXT, date TEXT, season INTEGER,
                   home TEXT, away TEXT, home_score REAL, away_score REAL,
                   espn_provider TEXT, espn_has_close INTEGER, espn_home_line REAL, espn_home_spread_odds REAL, espn_away_spread_odds REAL,
                   espn_total REAL, espn_over_odds REAL, espn_under_odds REAL, espn_home_ml REAL, espn_away_ml REAL, espn_sign_conflict INTEGER,
                   sbr_home_line REAL, sbr_total REAL, sbr_home_ml REAL, sbr_away_ml REAL)""")
    rows = []
    for g in games:
        e, s = g.get("espn") or {}, g.get("sbr") or {}
        rows.append((g["gid"], g["gid"] if g["src"] == "espn" else None, g["date"], g["season"], g["home"], g["away"], g["hs"], g["as"],
                     e.get("provider"), int(bool(e.get("has_close"))) if e else None, e.get("home_line"), e.get("home_spread_odds"),
                     e.get("away_spread_odds"), e.get("total"), e.get("over_odds"), e.get("under_odds"), e.get("home_ml"), e.get("away_ml"),
                     int(bool(e.get("sign_conflict"))) if e else None,
                     s.get("close_home_spread"), s.get("close_total"), s.get("home_ml"), s.get("away_ml")))
    con.executemany(f"INSERT INTO historical_closing_lines VALUES ({','.join('?' * 23)})", rows)
    con.execute("CREATE TABLE provenance (key TEXT PRIMARY KEY, value TEXT)")
    con.executemany("INSERT INTO provenance VALUES (?,?)", [
        ("espn", "ESPN core API /events/{id}/competitions/{id}/odds, non-live providers; close values when present (2024+), else listed line"),
        ("sbr", "sportsbookreviewsonline.com NBA odds archives 2007-08..2022-23 (closing spread/total, closing moneyline)"),
        ("convention", "home_line = home handicap (negative = home favoured); prices American"),
        ("built_at", datetime.now(timezone.utc).isoformat()), ("rows", str(len(rows)))])
    con.commit()
    con.close()
    os.replace(tmp, path)
    return len(rows)


def main():
    sched, espn, sbr, ledger, lines_db, out_json = sys.argv[1:7]
    try_engine_config()
    games, meta = load_games(sched, espn, sbr)
    add_features(games)
    nrows = write_lines_db(lines_db, games)
    wf, fits = walk_forward(games)
    result = {"generated_at": datetime.now(timezone.utc).isoformat(), "lines_db": lines_db, "lines_rows": nrows,
              "engine_constants": {"home_court_points": HCA, "back_to_back_per100": B2B, "well_rested_per100": RESTED,
                                   "window": WINDOW, "min_prior_games": MIN_PRIOR},
              "games_total": len(games), "games_with_features": sum(g["ok_feat"] for g in games), "walk_forward_games": len(wf),
              "fits": fits, "sources": meta, "cross_check": cross_check(games), "history": evaluate(wf),
              "live_ledger": live_ledger(ledger)}
    d = os.path.dirname(os.path.abspath(out_json))
    fd, tmp = tempfile.mkstemp(prefix=".nba_hist.", suffix=".json", dir=d)
    with os.fdopen(fd, "w") as fh:
        json.dump(result, fh, indent=1)
    os.replace(tmp, out_json)
    for m, M in result["history"].items():
        for v, V in M.items():
            if isinstance(V, dict) and "all" in V:
                x = V["all"]
                print(m, v, {k: x.get(k) for k in ("n", "W", "L", "P", "hit_rate", "priced_n", "roi", "roi_ci", "logloss_model", "logloss_market")},
                      "blend", (V.get("blend") or {}).get("logloss_blend"))
    print("cross_check", json.dumps(result["cross_check"])[:1500])
    print("live", json.dumps(result["live_ledger"])[:1500])


if __name__ == "__main__":
    main()
