"""Walk-forward learning, calibration gates, and the NBA pick/bet ledger.

Everything here is out-of-sample: weights for season S are fitted only on
games before S, and a market becomes actionable only when the lower 95%
bootstrap bound of its log-loss gain over the de-vigged market is above zero.
"""

from __future__ import annotations

import json
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist, fmean

import numpy as np

from .history import cover_labels, feature_matrix
from .neural import CoverNetwork
from .ratings import RatingConfig, rest_adjustment

GRID = [i / 20 for i in range(21)]


def _ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_ci(values, seed: int = 11, draws: int = 2000):
    v = list(map(float, values))
    if len(v) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(v, k=len(v))) for _ in range(draws))
    return [means[int(0.025 * draws)], means[int(0.975 * draws) - 1]]


def _season(date: str) -> int:
    return int(date[:4]) + (1 if int(date[5:7]) >= 8 else 0)


def history_model_margin(data: dict, cfg: RatingConfig | None = None) -> np.ndarray:
    """odin_nba.ratings.project_game reduced to the history features
    (rolling net per team, rest; pace 100; no travel)."""
    cfg = cfg or RatingConfig()
    rh = np.array([rest_adjustment(int(x), 0.0, cfg) for x in data["home_rest"]])
    ra = np.array([rest_adjustment(int(x), 0.0, cfg) for x in data["away_rest"]])
    return ((data["home_net"] - data["away_net"]) / 2 + (rh - ra) / 2 + cfg.home_court_points
            - data["injury_net"] + data["news_net"])


def _fit_weights(pm, pn, y):
    best = None
    for wm in GRID:
        for wn in GRID:
            if wm + wn > 1 + 1e-9:
                continue
            L = float(np.mean(_ll(wm * pm + wn * pn + (1 - wm - wn) * 0.5, y)))
            if best is None or L < best[0]:
                best = (L, wm, wn)
    return best[1], best[2]


def spread_walk_forward(data: dict, min_train: int) -> dict:
    """Season-by-season walk-forward for the spread market (market = 0.5 no-vig)."""
    season = np.array([_season(d) for d in data["date"]])
    labels, keep = cover_labels(data)
    margin = history_model_margin(data)
    X = feature_matrix(data)
    oos = {"y": [], "final": [], "model": [], "network": [], "gap": [], "side_right": []}
    folds = []
    for s in sorted(set(season)):
        tr, te = (season < s) & keep, (season == s) & keep
        if tr.sum() < min_train or te.sum() == 0:
            continue
        resid = data["home_margin"][season < s] + data["closing_spread"][season < s]
        sd = float(np.std(resid))
        pm = np.array([1 - NormalDist(m, sd).cdf(-sp) for m, sp in zip(margin, data["closing_spread"])])
        net = CoverNetwork()
        net.train({k: v[season < s] for k, v in data.items()})
        pn = net.predict(X) if (net._params and net.enabled) else np.full(len(pm), 0.5)
        wm, wn = _fit_weights(pm[tr], pn[tr], labels[tr])
        final = wm * pm + wn * pn + (1 - wm - wn) * 0.5
        folds.append({"season": int(s), "train": int(tr.sum()), "test": int(te.sum()), "w_model": wm,
                      "w_network": wn, "network_enabled": bool(net.enabled), "sd": round(sd, 3)})
        for i in np.where(te)[0]:
            oos["y"].append(labels[i]); oos["final"].append(final[i]); oos["model"].append(pm[i])
            oos["network"].append(pn[i]); oos["gap"].append(abs(margin[i] + data["closing_spread"][i]))
            if abs(margin[i] + data["closing_spread"][i]) > 1e-9:
                oos["side_right"].append(int((margin[i] + data["closing_spread"][i] > 0) == (labels[i] == 1)))
    y = np.array(oos["y"])
    base = _ll(np.full(len(y), 0.5), y)
    gain = base - _ll(oos["final"], y)
    ci = boot_ci(gain)
    w = sum(oos["side_right"]); n_side = len(oos["side_right"])
    last = folds[-1] if folds else {"w_model": 0.0, "w_network": 0.0}
    return {
        "folds": folds, "n_oos": int(len(y)),
        "final_logloss": float(np.mean(_ll(oos["final"], y))) if len(y) else None,
        "market_logloss": float(np.mean(base)) if len(y) else None,
        "gain_vs_market_ci": ci,
        "model_side_ats": {"W": w, "L": n_side - w, "rate": (w / n_side) if n_side else None},
        "weights": {"model": last["w_model"], "network": last["w_network"],
                    "market": round(1 - last["w_model"] - last["w_network"], 6)},
    }


# ---------------------------------------------------------------- ledger

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
  event_id TEXT, matchup TEXT, commence_time TEXT, observed_at TEXT, market TEXT,
  line REAL, odds_a INTEGER, odds_b INTEGER, fair_a REAL, model_a REAL, final_a REAL,
  books INTEGER, pick TEXT, ev_pct REAL, stake REAL, actionable INTEGER, verified INTEGER,
  PRIMARY KEY (event_id, market, observed_at));
CREATE TABLE IF NOT EXISTS recommendations (
  event_id TEXT, market TEXT, matchup TEXT, commence_time TEXT, recommended_at TEXT, side TEXT,
  line REAL, odds INTEGER, win_prob REAL, stake REAL, bankroll REAL,
  close_line REAL, close_fair_side REAL, clv_ev REAL, result TEXT, profit REAL, settled_at TEXT,
  PRIMARY KEY (event_id, market));
CREATE TABLE IF NOT EXISTS settled (
  event_id TEXT, market TEXT, commence_time TEXT, line REAL, fair_a REAL, model_a REAL, final_a REAL,
  outcome_a REAL, home_margin REAL, total_points REAL, settled_at TEXT,
  PRIMARY KEY (event_id, market));
"""


def connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    return con


def _sections(report: dict):
    sp = report.get("spread") or {}
    if sp:
        pct = sp.get("home_cover_pct") or {}
        yield ("spread", sp.get("line"), (sp.get("odds") or {}).get("home"), (sp.get("odds") or {}).get("away"),
               pct.get("market_no_vig"), pct.get("ratings_model"), pct.get("final"), sp, ("HOME", "AWAY"))
    t = report.get("total") or {}
    if t:
        yield ("total", t.get("line"), (t.get("odds") or {}).get("over"), (t.get("odds") or {}).get("under"),
               t.get("market_over_pct"), t.get("model_over_pct"), t.get("over_pct"), t, ("OVER", "UNDER"))
    m = report.get("moneyline") or {}
    if m:
        yield ("moneyline", None, (m.get("odds") or {}).get("home"), (m.get("odds") or {}).get("away"),
               m.get("market_home_win_pct"), m.get("model_home_win_pct"), m.get("home_win_pct"), m, ("HOME", "AWAY"))


def record(con: sqlite3.Connection, picks: dict, bankroll: float) -> dict:
    now = picks.get("as_of") or datetime.now(timezone.utc).isoformat()
    obs = recs = 0
    for g in picks.get("games") or []:
        if not g.get("ok"):
            continue
        rep = g["report"]
        commence = g.get("commence_time") or ""
        if commence and commence <= now:
            continue  # only pregame prices count as observations / closing lines
        for market, line, oa, ob, fair, model, final, sec, sides in _sections(rep):
            if oa is None or ob is None or fair is None:
                continue
            ev = (sec.get("ev_pct") or {}).get(sec.get("pick"))
            con.execute("INSERT OR REPLACE INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (g["event_id"], g.get("matchup"), commence, now, market, line, int(oa), int(ob),
                         fair / 100, None if model is None else model / 100, final / 100, g.get("books"),
                         sec.get("pick"), ev, sec.get("stake") or 0.0, int(bool(sec.get("actionable"))),
                         int(bool(g.get("verified")))))
            obs += 1
            if sec.get("actionable") and (sec.get("stake") or 0) > 0 and sec.get("pick") in sides:
                odds = oa if sec["pick"] == sides[0] else ob
                p_side = final / 100 if sec["pick"] == sides[0] else 1 - final / 100
                cur = con.execute("INSERT OR IGNORE INTO recommendations (event_id, market, matchup, commence_time,"
                                  " recommended_at, side, line, odds, win_prob, stake, bankroll) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                  (g["event_id"], market, g.get("matchup"), commence, now, sec["pick"], line,
                                   int(odds), p_side, sec["stake"], bankroll))
                recs += cur.rowcount
    con.commit()
    return {"observations": obs, "new_recommendations": recs}


def _dec(o: float) -> float:
    return 1 + (o / 100.0 if o > 0 else 100.0 / abs(o))


def settle(con: sqlite3.Connection, finals: dict[str, dict]) -> dict:
    """finals: {event_id: {home_score, away_score}} for completed games."""
    now = datetime.now(timezone.utc).isoformat()
    done = new = 0
    pending = con.execute("SELECT DISTINCT event_id FROM observations WHERE event_id NOT IN "
                          "(SELECT event_id FROM settled)").fetchall()
    for (eid,) in pending:
        f = finals.get(str(eid))
        if not f:
            continue
        hm = float(f["home_score"]) - float(f["away_score"])
        tp = float(f["home_score"]) + float(f["away_score"])
        for market in ("spread", "total", "moneyline"):
            row = con.execute("SELECT commence_time, line, fair_a, model_a, final_a FROM observations WHERE event_id=? AND"
                              " market=? ORDER BY observed_at DESC LIMIT 1", (eid, market)).fetchone()
            if not row:
                continue
            commence, line, fair, model, final = row
            if market == "spread":
                r = hm + line
                outcome = None if r == 0 else float(r > 0)
            elif market == "total":
                outcome = None if tp == line else float(tp > line)
            else:
                outcome = float(hm > 0)
            con.execute("INSERT OR REPLACE INTO settled VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (eid, market, commence, line, fair, model, final, outcome, hm, tp, now))
            new += 1
            for rec in con.execute("SELECT side, line, odds, stake FROM recommendations WHERE event_id=? AND market=?"
                                   " AND result IS NULL", (eid, market)).fetchall():
                side, rline, odds, stake = rec
                first = side in ("HOME", "OVER")
                if market == "spread":
                    r = (hm + rline) if first else -(hm + rline)
                elif market == "total":
                    r = (tp - rline) if first else (rline - tp)
                else:
                    r = hm if first else -hm
                result = "P" if r == 0 else ("W" if r > 0 else "L")
                profit = 0.0 if result == "P" else (stake * (_dec(odds) - 1) if result == "W" else -stake)
                close_side = fair if first else 1 - fair
                clv = _dec(odds) * close_side - 1 if (market == "moneyline" or line == rline) else None
                con.execute("UPDATE recommendations SET close_line=?, close_fair_side=?, clv_ev=?, result=?, profit=?,"
                            " settled_at=? WHERE event_id=? AND market=?",
                            (line, close_side, clv, result, round(profit, 2), now, eid, market))
                done += 1
    con.commit()
    return {"settled_market_rows": new, "settled_recommendations": done}


def ledger_gate(con: sqlite3.Connection, market: str, min_samples: int) -> dict:
    rows = con.execute("SELECT fair_a, model_a, outcome_a FROM settled WHERE market=? AND outcome_a IS NOT NULL"
                       " AND model_a IS NOT NULL ORDER BY commence_time", (market,)).fetchall()
    n = len(rows)
    if n < min_samples:
        return {"actionable": False, "n_settled": n,
                "reason": f"uncalibrated: {n} settled pregame predictions, need {min_samples}",
                "weights": {"model": 0.0, "network": 0.0, "market": 1.0}}
    fair = np.array([r[0] for r in rows]); model = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    half = n // 2
    gains = []
    for i in range(half, n):  # expanding-window walk-forward
        w = min(GRID, key=lambda w: float(np.mean(_ll(w * model[:i] + (1 - w) * fair[:i], y[:i]))))
        p = w * model[i] + (1 - w) * fair[i]
        gains.append(float(_ll([fair[i]], [y[i]])[0] - _ll([p], [y[i]])[0]))
    ci = boot_ci(gains)
    w_all = min(GRID, key=lambda w: float(np.mean(_ll(w * model + (1 - w) * fair, y))))
    ok = bool(ci and ci[0] > 0)
    return {"actionable": ok, "n_settled": n, "n_walk_forward": len(gains), "gain_vs_market_ci": ci,
            "weights": {"model": w_all, "network": 0.0, "market": 1 - w_all},
            "reason": "walk-forward log-loss gain over market is credibly positive" if ok
            else "walk-forward gain over the market is not credibly positive"}


def history_gate(evidence: dict | None, market: str, min_history_bets: int, min_live_bets: int) -> dict:
    """Long-history check from tools/nba_history_score.py (real closing prices, walk-forward by season).
    Passes only when the model side's ROI over >= min_history_bets priced out-of-sample bets has a 95% CI lower
    bound above zero AND the live ledger sample does not contradict it (fewer than min_live_bets, or its ROI CI
    upper bound above zero). Missing evidence never passes."""
    if not evidence:
        return {"pass": False, "reason": "no history evidence file"}
    hist = (((evidence.get("history") or {}).get(market) or {}).get("refit") or {}).get("all") or {}
    live = (evidence.get("live_ledger") or {}).get(market) or {}
    n, ci = int(hist.get("priced_n") or 0), hist.get("roi_ci")
    summary = {"history_priced_bets": n, "history_roi": hist.get("roi"), "history_roi_ci": ci,
               "history_logloss_model": hist.get("logloss_model"), "history_logloss_market": hist.get("logloss_market"),
               "live_n": live.get("n"), "live_roi": live.get("roi"), "live_roi_ci": live.get("roi_ci"),
               "evidence_generated_at": evidence.get("generated_at")}
    if n < min_history_bets or not ci:
        return {"pass": False, **summary, "reason": f"history too small: {n} priced bets, need {min_history_bets}"}
    contra = bool((live.get("n") or 0) >= min_live_bets and live.get("roi_ci") and live["roi_ci"][1] < 0)
    ok = bool(ci[0] > 0 and not contra)
    if ok:
        why = f"history ROI {hist.get('roi'):+.1%} on {n} priced bets, 95% CI lower bound {ci[0]:+.1%} > 0"
    elif ci[0] <= 0:
        why = (f"no proven edge: {n} out-of-sample priced bets, ROI {hist.get('roi'):+.1%}, "
               f"95% CI [{ci[0]:+.1%}, {ci[1]:+.1%}] not above zero")
    else:
        why = f"history positive but live ledger contradicts (ROI CI upper {live['roi_ci'][1]:+.1%} < 0)"
    return {"pass": ok, **summary, "reason": why}


def _with_history(gate: dict, hist: dict | None) -> dict:
    """A market is actionable only if its existing gate AND the long-history gate both pass."""
    if hist is None:
        return gate
    out = dict(gate)
    out["history_gate"] = hist
    if not hist["pass"]:
        out["actionable"] = False
        out["reason"] = f"{hist['reason']}; {gate.get('reason')}"
    return out


def build_gates(history: dict, con: sqlite3.Connection, min_train: int, min_samples: int,
                history_evidence: dict | None = None, min_history_bets: int = 0,
                min_live_bets: int = 0) -> dict:
    spread = spread_walk_forward(history, min_train)
    ci = spread["gain_vs_market_ci"]
    sp_ok = bool(ci and ci[0] > 0)

    def hg(market):
        if history_evidence is None and not min_history_bets:
            return None          # legacy call (tests / no history configured)
        return history_gate(history_evidence, market, min_history_bets, min_live_bets)

    gates = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "walk-forward by season (spread, history) / expanding window (ledger); actionable iff lower 95% "
                  "bootstrap bound of log-loss gain vs de-vigged market > 0",
        "min_settled_samples": min_samples,
        "history_rule": ("and, when configured, the long walk-forward history at real closing prices must show model-side "
                         f"ROI with a 95% CI lower bound above zero over >= {min_history_bets} priced bets, not contradicted "
                         f"by the live ledger (>= {min_live_bets} bets with ROI CI upper bound below zero)"),
        "markets": {
            "spread": _with_history({"actionable": sp_ok, "weights": spread["weights"], "evidence": spread,
                       "reason": "walk-forward log-loss gain over market is credibly positive" if sp_ok else
                       f"walk-forward on {spread['n_oos']} games: gain vs market CI {[round(c, 5) for c in ci] if ci else None}"
                       " is not above zero"}, hg("spread")),
            "total": _with_history(ledger_gate(con, "total", min_samples), hg("total")),
            "moneyline": _with_history(ledger_gate(con, "moneyline", min_samples), hg("moneyline")),
            "player_prop": {"actionable": False, "reason": "no real prop lines from a free source; nothing to calibrate against"},
        },
    }
    return gates


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)


def summarize_ledger(con: sqlite3.Connection) -> dict:
    out = {}
    for market in ("spread", "total", "moneyline"):
        r = con.execute("SELECT COUNT(*), SUM(result='W'), SUM(result='L'), SUM(result='P'), SUM(profit), SUM(stake),"
                        " AVG(clv_ev) FROM recommendations WHERE market=? AND result IS NOT NULL", (market,)).fetchone()
        s = con.execute("SELECT COUNT(*) FROM settled WHERE market=?", (market,)).fetchone()[0]
        out[market] = {"settled_predictions": s, "bets": r[0], "W": r[1] or 0, "L": r[2] or 0, "P": r[3] or 0,
                       "profit": round(r[4] or 0, 2), "staked": round(r[5] or 0, 2),
                       "avg_clv_ev": None if r[6] is None else round(r[6], 4)}
    out["open_recommendations"] = con.execute("SELECT COUNT(*) FROM recommendations WHERE result IS NULL").fetchone()[0]
    return out


