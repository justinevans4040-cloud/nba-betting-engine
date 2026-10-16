"""Assemble research packs + odin_nba game JSON from multi-source free feeds."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .availability import news_points
from .research_fantasy import fetch_fantasy_board, top_prop_candidate
from .research_injuries import (
    fetch_event_injuries,
    fetch_league_injuries,
    injury_net_for,
    news_from_summary,
    team_id_to_abbr,
)
from .research_odds import consensus, covers_consensus_hint, fetch_event_books, scoreboard_events


def _team_block(
    name: str,
    abbr: str,
    ratings: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Engine team object: real ESPN/form ratings when present, else neutral stub."""
    src = (ratings or {}).get(abbr) or {}
    net = float(src.get("net_rtg", 0.0))
    return {
        "name": src.get("name") or name,
        "abbr": abbr,
        "net_rtg": float(src.get("net_rtg", net)),
        "off_rtg": float(src.get("off_rtg", 112.0 + net / 2)),
        "def_rtg": float(src.get("def_rtg", 112.0 - net / 2)),
        "pace": float(src.get("pace", 100.0)),
    }


def build_research_pack(
    dates: str,
    *,
    fantasy_season: int = 2025,
    history_nets: dict[str, float] | None = None,
    team_ratings: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Wide look for one slate date: books, injuries, fantasy, news, ratings."""
    history_nets = history_nets or {}
    team_ratings = dict(team_ratings or {})
    # Allow callers to pass only nets; fold into rating stubs.
    for abbr, net in history_nets.items():
        if abbr not in team_ratings:
            team_ratings[abbr] = {
                "name": abbr,
                "abbr": abbr,
                "net_rtg": float(net),
                "off_rtg": 112.0 + float(net) / 2,
                "def_rtg": 112.0 - float(net) / 2,
                "pace": 100.0,
            }
    id_map = team_id_to_abbr()
    fantasy = fetch_fantasy_board(fantasy_season, id_to_abbr=id_map)
    if sum(len(v) for v in fantasy.values()) < 50:
        fantasy = fetch_fantasy_board(fantasy_season - 1, id_to_abbr=id_map)

    league_inj = fetch_league_injuries()
    events = scoreboard_events(dates)
    # Slate calendar date for rest (YYYYMMDD -> YYYY-MM-DD)
    as_of = f"{dates[:4]}-{dates[4:6]}-{dates[6:8]}" if len(dates) == 8 and dates.isdigit() else dates
    packs = []
    for ev in events:
        home_abbr = ev["home"]["abbr"]
        away_abbr = ev["away"]["abbr"]
        books = fetch_event_books(ev["event_id"], home_abbr)
        cons = consensus(books)
        covers = covers_consensus_hint(home_abbr, away_abbr)
        event_inj = fetch_event_injuries(ev["event_id"])
        # Prefer event-level injuries, fall back to league board
        inj_board = {
            home_abbr: event_inj.get(home_abbr) or league_inj.get(home_abbr) or [],
            away_abbr: event_inj.get(away_abbr) or league_inj.get(away_abbr) or [],
        }
        news = news_from_summary(ev["event_id"])
        shared_news = news.get("shared") or []
        home_news = shared_news
        away_news = shared_news
        home_fantasy = fantasy.get(home_abbr, [])
        away_fantasy = fantasy.get(away_abbr, [])
        prop = top_prop_candidate(home_fantasy, "points") or top_prop_candidate(away_fantasy, "points")

        home_rt = team_ratings.get(home_abbr) or {}
        away_rt = team_ratings.get(away_abbr) or {}
        inj_net = injury_net_for(home_abbr, away_abbr, inj_board)
        n_net = news_points(home_news) - news_points(away_news)

        if cons.get("home_spread") is None:
            # Cannot price without a spread; keep research-only record.
            packs.append({"event": ev, "game": None, "skip_reason": "no_consensus_spread"})
            continue
        game = {
            "home_team": _team_block(ev["home"]["name"], home_abbr, team_ratings),
            "away_team": _team_block(ev["away"]["name"], away_abbr, team_ratings),
            "home_rest": float(home_rt.get("rest_days", 1)),
            "away_rest": float(away_rt.get("rest_days", 1)),
            "home_travel_miles": 0,
            "away_travel_miles": 0,
            "vegas_spread": float(cons["home_spread"]),
            "spread_odds_home": -110,
            "spread_odds_away": -110,
            "home_injuries": inj_board.get(home_abbr, []),
            "away_injuries": inj_board.get(away_abbr, []),
            "home_news": home_news,
            "away_news": away_news,
            "research": {
                "event_id": ev["event_id"],
                "books": cons,
                "covers": covers,
                "injury_net": inj_net,
                "news_net": n_net,
                "fantasy_home_top": home_fantasy[:8],
                "fantasy_away_top": away_fantasy[:8],
                "ratings_as_of": as_of,
                "home_form_games": home_rt.get("form_games"),
                "away_form_games": away_rt.get("form_games"),
                "sources": [
                    "espn_scoreboard",
                    "espn_odds_providers",
                    "espn_injuries",
                    "espn_fantasy",
                    "espn_team_stats",
                    "schedule_form",
                    "covers.com",
                ],
            },
        }
        if cons.get("total") is not None:
            game["vegas_total"] = float(cons["total"])
            game["total_over_odds"] = -110
            game["total_under_odds"] = -110
        if cons.get("moneyline_home") is not None and cons.get("moneyline_away") is not None:
            game["moneyline_home"] = int(cons["moneyline_home"])
            game["moneyline_away"] = int(cons["moneyline_away"])
        if prop and prop.get("projected_stat") is not None:
            # Default prop line near projection so engine can price; real book line replaces when known.
            proj = float(prop["projected_stat"])
            game["sample_player_prop"] = {
                "player_name": prop["player_name"],
                "stat": prop["stat"],
                "line": round(proj * 2) / 2 - 0.5,
                "projected_stat": proj,
                "over_odds": -115,
                "under_odds": -105,
                "source": prop.get("source"),
            }
        packs.append({"event": ev, "game": game})

    return {
        "as_of": datetime.now(timezone.utc).isoformat(),
        "dates": dates,
        "event_count": len(packs),
        "events": packs,
    }


def write_research_outputs(pack: dict[str, Any], data_root: Path) -> dict[str, str]:
    """Write research JSON + one game JSON per event into LIVE data tree."""
    data_root = Path(data_root)
    research_dir = data_root / "research"
    games_dir = data_root / "games"
    research_dir.mkdir(parents=True, exist_ok=True)
    games_dir.mkdir(parents=True, exist_ok=True)
    stamp = pack["dates"]
    research_path = research_dir / f"slate-{stamp}.json"
    research_path.write_text(json.dumps(pack, indent=2), encoding="utf-8")
    written = {"research": str(research_path)}
    for item in pack.get("events") or []:
        ev = item["event"]
        game = item.get("game")
        if not game or game.get("vegas_spread") is None:
            continue
        fname = f"{stamp}_{ev['away']['abbr']}_at_{ev['home']['abbr']}.json".replace(" ", "")
        path = games_dir / fname
        # Strip bulky research from the engine game file but keep injuries/news/prop
        engine_game = {k: v for k, v in game.items() if k != "research"}
        engine_game["research_ref"] = str(research_path)
        path.write_text(json.dumps(engine_game, indent=2), encoding="utf-8")
        written[fname] = str(path)
    latest = research_dir / "latest.json"
    latest.write_text(json.dumps(pack, indent=2), encoding="utf-8")
    written["latest"] = str(latest)
    return written
