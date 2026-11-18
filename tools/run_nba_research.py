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

from odin_nba.engine import EngineConfig, LineForgeNBA  # noqa: E402
from odin_nba.gates import load_gates  # noqa: E402
from odin_nba.history import load_history_csv  # noqa: E402
from odin_nba.research_ratings import fetch_league_ratings  # noqa: E402
from odin_nba.research_slate import build_research_pack, write_research_outputs  # noqa: E402

DEFAULT_DATA = Path.home() / ".local/share/odin-lineforge-nba/data"
DEFAULT_HISTORY = DEFAULT_DATA / "past_games.csv"
BANKROLL_CONFIG = Path.home() / ".config/odin-lineforge-nba/bankroll_config.json"


def _bankroll_config() -> dict:
    try:
        return json.loads(BANKROLL_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _price_slate(
    pack: dict,
    *,
    history_path: Path | None,
    bankroll: float,
    gates_path: Path | None = None,
) -> dict:
    bcfg = _bankroll_config()
    gates = load_gates(gates_path)
    cfg = EngineConfig(gates=gates)
    if "kelly_fraction" in bcfg:
        cfg.kelly_fraction = float(bcfg["kelly_fraction"])
    if "max_bet_percent" in bcfg:
        cfg.max_bankroll_pct = float(bcfg["max_bet_percent"])
    engine = LineForgeNBA(cfg)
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
            fresh = game.get("freshness") or {}
            if not fresh.get("verified"):
                # Inputs were refreshed and are still incomplete: show the
                # numbers, stake nothing, and say why.
                for m in ("spread", "total", "moneyline"):
                    sec = report.get(m)
                    if sec and sec.get("pick") not in (None, "PASS"):
                        sec.update(stake=0.0, actionable=False, status="NOT_ACTIONABLE",
                                   gate_reason="inputs incomplete after refresh")
            ok += 1
            priced.append(
                {
                    "event_id": ev.get("event_id"),
                    "matchup": report.get("matchup") or ev.get("name"),
                    "ok": True,
                    "commence_time": game.get("commence_time"),
                    "books": (game.get("market") or {}).get("book_count"),
                    "verified": bool((game.get("freshness") or {}).get("verified")),
                    "freshness": game.get("freshness"),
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
        "bankroll": bankroll,
        "kelly_fraction": cfg.kelly_fraction,
        "max_bankroll_pct": cfg.max_bankroll_pct,
        "gates": {m: {"actionable": v.get("actionable"), "reason": v.get("reason")}
                  for m, v in (gates.get("markets") or {}).items()},
        "gates_generated_at": gates.get("generated_at"),
        "data_health_alerts": pack.get("data_health_alerts") or [],
        "priced_ok": ok,
        "priced_fail": fail,
        "games": priced,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dates", default="today", help="YYYYMMDD or 'today'")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    # ESPN NBA seasons are labeled by the year they end (2026-27 -> 2027).
    _now = datetime.now(timezone.utc)
    _season = _now.year + 1 if _now.month >= 8 else _now.year
    p.add_argument("--fantasy-season", type=int, default=_season)
    p.add_argument("--ratings-season", type=int, default=_season)
    p.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    p.add_argument("--bankroll", type=float, default=float(_bankroll_config().get("current_bankroll", 1000.0)))
    p.add_argument("--gates", type=Path, default=None)
    p.add_argument("--skip-price", action="store_true")
    args = p.parse_args()
    dates = args.dates
    if dates.lower() == "today":
        dates = datetime.now(timezone.utc).strftime("%Y%m%d")

    as_of = f"{dates[:4]}-{dates[4:6]}-{dates[6:8]}"
    # Prefer the cache kept current by tools/update_nba_history.py; the
    # 2018-2025 file stops at 2025-04-13 and made ratings stale.
    cache = args.data_root / "schedule-cache-current.json"
    if not cache.is_file():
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
        gates_path = args.gates or args.data_root / "calibration" / "nba_market_gates.json"
        picks = _price_slate(pack, history_path=args.history, bankroll=args.bankroll, gates_path=gates_path)
        picks_dir = args.data_root / "picks"
        picks_dir.mkdir(parents=True, exist_ok=True)
        latest = picks_dir / "latest.json"
        stamped = picks_dir / f"picks-{dates}.json"
        # Always stamp today's run. Do not clobber latest.json with an empty
        # off-day slate when a prior priced slate already exists.
        stamped.write_text(json.dumps(picks, indent=2), encoding="utf-8")
        if picks["priced_ok"] > 0:
            latest.write_text(json.dumps(picks, indent=2), encoding="utf-8")
            target = latest
        elif latest.is_file():
            try:
                prev = json.loads(latest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                prev = {}
            if int(prev.get("priced_ok") or 0) > 0:
                print(
                    f"off-day/empty slate: kept previous latest "
                    f"(dates={prev.get('dates')} priced_ok={prev.get('priced_ok')})",
                    flush=True,
                )
                target = latest
            else:
                latest.write_text(json.dumps(picks, indent=2), encoding="utf-8")
                target = latest
        else:
            latest.write_text(json.dumps(picks, indent=2), encoding="utf-8")
            target = latest
        print(
            f"priced_ok={picks['priced_ok']} priced_fail={picks['priced_fail']} "
            f"neural={picks['neural'].get('enabled')} -> {target}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
