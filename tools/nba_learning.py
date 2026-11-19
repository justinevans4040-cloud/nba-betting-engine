#!/usr/bin/env python3
"""NBA learning loop: record pregame prices, settle finals, refit gates, health.

  nba_learning.py record   --data-root D        (after each research run)
  nba_learning.py settle   --data-root D        (finals from schedule-cache-current.json)
  nba_learning.py gates    --data-root D --history H
  nba_learning.py health   --data-root D
  nba_learning.py all      --data-root D --history H

Recommendations only: nothing here places a bet.
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from odin_nba.history import load_history_csv  # noqa: E402
from odin_nba import learning as L  # noqa: E402

CONFIG_DIR = Path.home() / ".config/odin-lineforge-nba"


def load_config() -> dict:
    """Learning + bankroll settings live in config files, not in code."""
    cfg = {}
    for name in ("learning_config.json", "bankroll_config.json"):
        p = CONFIG_DIR / name
        if p.is_file():
            cfg.update(json.loads(p.read_text()))
    return cfg


def finals_from_cache(path: Path) -> dict:
    out = {}
    if path.is_file():
        for g in json.loads(path.read_text()):
            if g.get("home_score") is not None and g.get("away_score") is not None:
                out[str(g["id"])] = g
    return out


def cmd_record(a, cfg):
    picks = json.loads((a.data_root / "picks" / "latest.json").read_text())
    with L.connect(a.data_root / "nba_ledger.sqlite3") as con:
        return L.record(con, picks, float(cfg.get("current_bankroll", 0)))


def cmd_settle(a, cfg):
    with L.connect(a.data_root / "nba_ledger.sqlite3") as con:
        r = L.settle(con, finals_from_cache(a.data_root / "schedule-cache-current.json"))
        r["ledger"] = L.summarize_ledger(con)
        return r


def cmd_gates(a, cfg):
    hist = load_history_csv(a.history)
    with L.connect(a.data_root / "nba_ledger.sqlite3") as con:
        ev_path = a.data_root / "calibration" / "nba_history_scorecard.json"
        try:
            evidence = json.loads(ev_path.read_text()) if ev_path.is_file() else None
        except (OSError, ValueError):
            evidence = None
        g = L.build_gates(hist, con, int(cfg["min_train_games"]), int(cfg["min_settled_samples"]),
                          history_evidence=evidence, min_history_bets=int(cfg.get("min_history_bets") or 0),
                          min_live_bets=int(cfg.get("min_live_bets_to_contradict") or 0))
    L.write_json(a.data_root / "calibration" / "nba_market_gates.json", g)
    return {m: {"actionable": v["actionable"], "reason": v["reason"]} for m, v in g["markets"].items()}


def cmd_health(a, cfg):
    alerts = []
    picks_p = a.data_root / "picks" / "latest.json"
    gates_p = a.data_root / "calibration" / "nba_market_gates.json"
    research_p = a.data_root / "research" / "latest.json"
    if not gates_p.is_file():
        alerts.append("calibration gates file missing: every market is non-actionable")
    if research_p.is_file():
        r = json.loads(research_p.read_text())
        alerts += [f"data: {x}" for x in r.get("data_health_alerts") or []]
    else:
        alerts.append("no research output")
    if picks_p.is_file():
        p = json.loads(picks_p.read_text())
        if int(p.get("priced_fail") or 0):
            fails = [g for g in p.get("games") or [] if not g.get("ok") and g.get("skip_reason") != "game_completed"]
            if fails:
                alerts.append(f"{len(fails)} games could not be priced: " +
                              ", ".join(f"{g.get('matchup')} ({g.get('skip_reason') or g.get('error')})" for g in fails))
    finals = finals_from_cache(a.data_root / "schedule-cache-current.json")
    with L.connect(a.data_root / "nba_ledger.sqlite3") as con:
        unsettled = [e for (e,) in con.execute("SELECT DISTINCT event_id FROM observations WHERE event_id NOT IN"
                                               " (SELECT event_id FROM settled)").fetchall() if e in finals]
        ledger = L.summarize_ledger(con)
    if unsettled:
        alerts.append(f"{len(unsettled)} completed games not settled in the ledger")
    out = {"checked_at": datetime.now(timezone.utc).isoformat(), "status": "ALERT" if alerts else "OK",
           "alerts": alerts, "ledger": ledger}
    L.write_json(a.data_root / "health" / "latest.json", out)
    tag = "ODIN_NBA_HEALTH_ALERT" if alerts else "ODIN_NBA_HEALTH_OK"
    print(f"{tag} {json.dumps(alerts)}", file=sys.stderr if alerts else sys.stdout)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["record", "settle", "gates", "health", "all"])
    p.add_argument("--data-root", type=Path, default=Path.home() / ".local/share/odin-lineforge-nba/data")
    p.add_argument("--history", type=Path, default=None)
    a = p.parse_args()
    a.history = a.history or a.data_root / "past_games.csv"
    cfg = load_config()
    steps = {"record": [cmd_record], "settle": [cmd_settle], "gates": [cmd_gates], "health": [cmd_health],
             "all": [cmd_settle, cmd_gates, cmd_health]}[a.cmd]
    for fn in steps:
        print(fn.__name__, json.dumps(fn(a, cfg), default=float)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
