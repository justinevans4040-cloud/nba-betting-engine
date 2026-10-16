"""Refresh multi-source NBA research into the LIVE data tree and price the slate.

Usage on Ichabod:
  python3 tools/run_nba_research.py --dates 20251016
  python3 tools/run_nba_research.py --dates today

Writes:
  ~/.local/share/odin-lineforge-nba/data/research/slate-*.json
  ~/.local/share/odin-lineforge-nba/data/games/<date>_AWAY_at_HOME.json
  ~/.local/share/odin-lineforge-nba/data/picks/latest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from odin_nba.engine import LineForgeNBA  # noqa: E402
from odin_nba.history import load_history_csv  # noqa: E402
from odin_nba.research_ratings import fetch_league_ratings  # noqa: E402
from odin_nba.research_slate import build_research_pack, write_research_outputs  # noqa: E402

DEFAULT_DATA = Path.home() / ".local/share/odin-lineforge-nba/data"
DEFAULT_HISTORY = DEFAULT_DATA / "past_games.csv"


def _price_slate(
    pack: dict,
    *,
    history_path: Path | None,
    bankroll: float,
) -> dict:
    engine = LineForgeNBA()
    neural = {"enabled": False, "reason": "no history"}
    if history_path and history_path.is_file():
        engine.calibrate(load_history_csv(history_path))
        r = engine.network.report
        neural = {
            "enabled": bool(r.enabled),
            "train_games": r.train_games,
            "holdout_games": r.holdout_games,
            "holdout_log_loss": round(r.holdout_log_loss, 4),
            "baseline_log_loss": round(r.baseline_log_loss, 4),
            "reason": r.reason,
        }

    priced = []
    ok = fail = 0
    for item in pack.get("events") or []:
        ev = item.get("event") or {}
        game = item.get("game")
        if not game:
            fail += 1
            priced.append(
                {
                    "event_id": ev.get("event_id"),
                    "matchup": ev.get("name") or ev.get("short_name"),
                    "ok": False,
                    "skip_reason": item.get("skip_reason") or "no_game",
                }
            )
            continue
        try:
            report = engine.analyze(game, bankroll=bankroll)
            ok += 1
            priced.append(
                {
                    "event_id": ev.get("event_id"),
                    "matchup": report.get("matchup") or ev.get("name"),
                    "ok": True,
                    "spread_pick": report["spread"]["pick"],
                    "spread_cover_pct": report["spread"]["home_cover_pct"]["final"],
                    "spread_network_pct": report["spread"]["home_cover_pct"].get("network"),
                    "total_pick": (report.get("total") or {}).get("pick"),
                    "moneyline_pick": (report.get("moneyline") or {}).get("pick"),
                    "warnings": report.get("warnings") or [],
                    "report": report,
                }
            )
        except Exception as exc:  # noqa: BLE001 — keep slate moving
            fail += 1
            priced.append(
                {
                    "event_id": ev.get("event_id"),
                    "matchup": ev.get("name") or ev.get("short_name"),
                    "ok": False,
                    "error": str(exc),
                }
            )

    return {
        "as_of": datetime.now(timezone.utc).isoformat(),
        "dates": pack.get("dates"),
        "neural": neural,
        "priced_ok": ok,
        "priced_fail": fail,
        "games": priced,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dates", default="today", help="YYYYMMDD or 'today'")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    p.add_argument("--fantasy-season", type=int, default=2025)
    p.add_argument("--ratings-season", type=int, default=2025)
    p.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    p.add_argument("--bankroll", type=float, default=10_000.0)
    p.add_argument("--skip-price", action="store_true")
    args = p.parse_args()
    dates = args.dates
    if dates.lower() == "today":
        dates = datetime.now(timezone.utc).strftime("%Y%m%d")

    as_of = f"{dates[:4]}-{dates[4:6]}-{dates[6:8]}"
    cache = args.data_root / "schedule-cache-2018-2025.json"
    print(f"research slate dates={dates} ratings_season={args.ratings_season}", flush=True)
    ratings = fetch_league_ratings(
        args.ratings_season,
        schedule_cache=cache if cache.is_file() else None,
        as_of=as_of,
    )
    print(f"team_ratings={len(ratings)}", flush=True)

    pack = build_research_pack(
        dates,
        fantasy_season=args.fantasy_season,
        team_ratings=ratings,
    )
    written = write_research_outputs(pack, args.data_root)
    print(f"events={pack.get('event_count')} files={len(written)}", flush=True)
    for key, path in written.items():
        print(f"  {key}: {path}", flush=True)

    if not args.skip_price:
        picks = _price_slate(pack, history_path=args.history, bankroll=args.bankroll)
        picks_dir = args.data_root / "picks"
        picks_dir.mkdir(parents=True, exist_ok=True)
        latest = picks_dir / "latest.json"
        stamped = picks_dir / f"picks-{dates}.json"
        payload = json.dumps(picks, indent=2)
        latest.write_text(payload, encoding="utf-8")
        stamped.write_text(payload, encoding="utf-8")
        print(
            f"priced_ok={picks['priced_ok']} priced_fail={picks['priced_fail']} "
            f"neural={picks['neural'].get('enabled')} -> {latest}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
