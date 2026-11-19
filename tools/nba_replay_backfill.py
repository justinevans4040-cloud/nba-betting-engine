#!/usr/bin/env python3
"""Feed the learning ledger from archived PREGAME research slates.

The engine started logging pregame observations on 2026-11-18. Before that,
data/research/slate-YYYYMMDD.json files already captured real pregame inputs
(ESPN line and prices, injuries, ratings as of that day). This tool re-prices
each archived slate with the current engine and records one observation per
market, stamped with the slate's own capture time, but only when that capture
time is before tip-off. Settlement then grades them against real finals.

Leakage guard: the engine is calibrated only on history rows dated before the
slate date. Replayed rows are tagged origin='replay_archived_pregame' in the
observation_origin table and never create stake recommendations.

  nba_replay_backfill.py --data-root D --history H [--dry-run]
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from odin_nba import learning as L  # noqa: E402
from odin_nba.engine import EngineConfig, LineForgeNBA  # noqa: E402
from odin_nba.gates import load_gates  # noqa: E402
from odin_nba.history import load_history_csv  # noqa: E402

ORIGIN = "replay_archived_pregame"
ORIGIN_SCHEMA = """CREATE TABLE IF NOT EXISTS observation_origin (
  event_id TEXT, market TEXT, observed_at TEXT, origin TEXT, source_file TEXT,
  PRIMARY KEY (event_id, market, observed_at));"""


def _ts(s: str | None):
    if not s:
        return None
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _pregame(ev: dict, tip, captured) -> bool:
    """True when the slate was captured before tip-off.

    Newer slates store the tip time. Older ones store only the UTC game date;
    then the capture must be on or before that date and ESPN must still have
    shown the game as not started (not completed, both scores 0)."""
    if tip is not None:
        return captured < tip
    if ev.get("completed"):
        return False
    scores = [(ev.get(s) or {}).get("score") for s in ("home", "away")]
    if any(str(x).strip() not in ("0", "0.0", "None", "") for x in scores):
        return False
    d = str(ev.get("date") or "")[:10]
    return bool(d) and captured.date().isoformat() <= d


def replay(data_root: Path, history: Path, today: str, dry_run: bool = False) -> dict:
    hist = load_history_csv(history)
    gates = load_gates(data_root / "calibration" / "nba_market_gates.json")
    con = L.connect(data_root / "nba_ledger.sqlite3")
    con.executescript(ORIGIN_SCHEMA)
    done = {(e, m) for e, m in con.execute("SELECT event_id, market FROM observations").fetchall()}
    out = {"slates": 0, "games_seen": 0, "observations": 0, "skipped_not_pregame": 0,
           "skipped_already_logged": 0, "skipped_unpriced": 0, "per_slate": {}}
    for f in sorted((data_root / "research").glob("slate-*.json")):
        d = f.stem.split("-")[1]
        if not (len(d) == 8 and d.isdigit()) or d >= today:
            continue
        pack = json.loads(f.read_text())
        captured = _ts(pack.get("as_of"))
        iso = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        mask = hist["date"] < iso
        if captured is None or mask.sum() < 2:
            continue
        engine = None
        out["slates"] += 1
        n_slate = 0
        for item in pack.get("events") or []:
            ev, game = item.get("event") or {}, item.get("game")
            if not game:
                continue
            out["games_seen"] += 1
            eid = str(ev.get("event_id") or "")
            tip = _ts(game.get("commence_time") or ev.get("start"))
            if not eid or not _pregame(ev, tip, captured):
                out["skipped_not_pregame"] += 1
                continue
            if engine is None:
                engine = LineForgeNBA(EngineConfig(gates=gates))
                engine.calibrate({k: v[mask] for k, v in hist.items()})
            tip = tip or _ts(f"{ev.get('date')}T00:00:00+00:00")
            try:
                rep = engine.analyze(game, bankroll=1.0)  # stakes are not recorded for replays
            except Exception:  # noqa: BLE001
                out["skipped_unpriced"] += 1
                continue
            for market, line, oa, ob, fair, model, final, sec, _ in L._sections(rep):
                if oa is None or ob is None or fair is None:
                    continue
                if (eid, market) in done:
                    out["skipped_already_logged"] += 1
                    continue
                obs_at = captured.isoformat()
                if not dry_run:
                    con.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (eid, rep.get("matchup") or ev.get("name"), tip.isoformat(), obs_at, market, line,
                                 int(oa), int(ob), fair / 100, None if model is None else model / 100, final / 100,
                                 (game.get("market") or {}).get("book_count") or 1, sec.get("pick"),
                                 (sec.get("ev_pct") or {}).get(sec.get("pick")), 0.0, 0,
                                 int(bool((game.get("freshness") or {}).get("verified", True)))))
                    con.execute("INSERT OR IGNORE INTO observation_origin VALUES (?,?,?,?,?)",
                                (eid, market, obs_at, ORIGIN, f.name))
                out["observations"] += 1
                n_slate += 1
        out["per_slate"][d] = n_slate
    if not dry_run:
        con.commit()
    con.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path.home() / ".local/share/odin-lineforge-nba/data")
    p.add_argument("--history", type=Path, default=None)
    p.add_argument("--today", default=None, help="YYYYMMDD (US Eastern slate date); slates from this date on are live")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    from zoneinfo import ZoneInfo
    today = a.today or datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
    r = replay(a.data_root, a.history or a.data_root / "past_games.csv", today, a.dry_run)
    print("ODIN_NBA_REPLAY_BACKFILL " + json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
