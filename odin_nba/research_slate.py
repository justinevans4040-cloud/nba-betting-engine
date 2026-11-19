"""Assemble research packs + odin_nba game JSON from multi-source free feeds."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .availability import news_points
from .research_fantasy import fetch_fantasy_board, top_prop_candidate
from .books import espn_quotes, fetch_action_network, market_consensus
from .odds_gap import _nickname, fetch_odds_gap
from .quote_validation import clean_quotes, load_config as load_odds_validation
from .research_injuries import (
    fetch_event_injuries_checked,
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


def _rest_from_dates(dates: list[str], tip_utc_date: str) -> float | None:
    """Days of rest before a game (same cap as history rows: 0..5), using the
    UTC tip-off date convention of the schedule cache. None = unknown."""
    prior = [d for d in dates or [] if d < tip_utc_date]
    if not prior:
        return None
    gap = (datetime.strptime(tip_utc_date, "%Y-%m-%d") - datetime.strptime(prior[-1], "%Y-%m-%d")).days - 1
    return float(max(0, min(gap, 5)))


def _alert(alerts: list[str], msg: str) -> None:
    alerts.append(msg)
    print(f"ODIN_NBA_DATA_HEALTH_ALERT {msg}", file=sys.stderr, flush=True)
    print(f"ODIN_NBA_DATA_HEALTH_ALERT {msg}", flush=True)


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

    alerts: list[str] = []
    refresh_log: list[dict[str, Any]] = []
    league_inj = fetch_league_injuries()
    if not league_inj:
        # An empty league board means the fetch failed (the league always has
        # injuries listed); refresh once more before relying on event pages.
        time.sleep(2)
        league_inj = fetch_league_injuries()
        refresh_log.append({"what": "league_injuries", "ok": bool(league_inj)})
    events = scoreboard_events(dates)
    an_quotes, an_meta = fetch_action_network(dates)
    refresh_log.append({"what": "action_network_odds", **an_meta})
    slate_teams = {}
    for ev in events:
        for side in ("home", "away"):
            slate_teams[_nickname(ev[side].get("name"))] = ev[side]["abbr"]
    og_quotes, og_meta = fetch_odds_gap(slate_teams)
    refresh_log.append({"what": "odds_gap_odds", **og_meta})
    if og_meta.get("status") == "FAILED":
        _alert(alerts, "odds_gap line shop failed after 3 attempts; priced from Action Network + ESPN only")
    vcfg = load_odds_validation()

    def _validated(quotes_in):
        kept, vrep = clean_quotes(quotes_in, vcfg)
        mk = market_consensus(kept)
        mk["validation"] = {k: vrep[k] for k in ("input_quotes", "kept_quotes", "critical", "warn", "operators")}
        mk["validation"]["dropped"] = vrep["dropped_markets"] + vrep["dropped_quotes"]
        mk["reference_lines"] = vrep["reference_lines"]
        return kept, mk
    # Slate calendar date for rest (YYYYMMDD -> YYYY-MM-DD)
    as_of = f"{dates[:4]}-{dates[4:6]}-{dates[6:8]}" if len(dates) == 8 and dates.isdigit() else dates
    packs = []
    for ev in events:
        home_abbr = ev["home"]["abbr"]
        away_abbr = ev["away"]["abbr"]
        if ev.get("completed"):
            packs.append({"event": ev, "game": None, "skip_reason": "game_completed"})
            continue
        books = fetch_event_books(ev["event_id"], home_abbr)
        cons = consensus(books)
        quotes = (espn_quotes(books) + list(an_quotes.get((home_abbr, away_abbr)) or [])
                  + list(og_quotes.get((home_abbr, away_abbr)) or []))
        quotes, market = _validated(quotes)
        if "spread" not in market:
            # Refresh, do not skip: re-pull both sources once before giving up.
            time.sleep(2)
            books = fetch_event_books(ev["event_id"], home_abbr)
            cons = consensus(books)
            an_retry, meta = fetch_action_network(dates)
            og_retry, _ = fetch_odds_gap(slate_teams)
            quotes = (espn_quotes(books) + list(an_retry.get((home_abbr, away_abbr)) or [])
                      + list(og_retry.get((home_abbr, away_abbr)) or []))
            quotes, market = _validated(quotes)
            refresh_log.append({"what": "odds_refetch", "event": ev["event_id"], "ok": "spread" in market})
        covers = covers_consensus_hint(home_abbr, away_abbr)
        event_inj, event_inj_ok = fetch_event_injuries_checked(ev["event_id"])
        if not event_inj_ok:
            time.sleep(2)
            event_inj, event_inj_ok = fetch_event_injuries_checked(ev["event_id"])
            refresh_log.append({"what": "event_injuries_refetch", "event": ev["event_id"], "ok": event_inj_ok})
        # Prefer event-level injuries, fall back to league board
        inj_board = {
            home_abbr: event_inj.get(home_abbr) or league_inj.get(home_abbr) or [],
            away_abbr: event_inj.get(away_abbr) or league_inj.get(away_abbr) or [],
        }
        injuries_verified = bool(event_inj_ok or league_inj)
        tip = str(ev.get("start") or "")
        tip_utc_date = tip[:10] if len(tip) >= 10 else as_of
        home_rest = _rest_from_dates((team_ratings.get(home_abbr) or {}).get("game_dates") or [], tip_utc_date)
        away_rest = _rest_from_dates((team_ratings.get(away_abbr) or {}).get("game_dates") or [], tip_utc_date)
        ratings_ok = bool(team_ratings.get(home_abbr)) and bool(team_ratings.get(away_abbr))
        freshness = {
            "odds_sources": sorted({q["source"] for q in quotes}),
            "odds_books": market.get("book_count", 0),
            "odds_fetched_at": an_meta.get("fetched_at"),
            "odds_feed_status": {"action_network": an_meta.get("status"), "odds_gap": og_meta.get("status")},
            "injuries_verified": injuries_verified,
            "injury_sources": [s for s, ok in (("espn_summary", event_inj_ok), ("espn_league", bool(league_inj))) if ok],
            "ratings_present": ratings_ok,
            "rest_known": home_rest is not None and away_rest is not None,
            "lineups": "not published by free sources pregame; injury statuses are the lineup signal",
        }
        freshness["verified"] = bool(freshness["odds_books"] and injuries_verified and ratings_ok and freshness["rest_known"])
        if not freshness["verified"]:
            missing = [k for k in ("odds_books", "injuries_verified", "ratings_present", "rest_known") if not freshness[k]]
            _alert(alerts, f"{away_abbr}@{home_abbr}: inputs still missing after refresh: {', '.join(missing)}")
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

        if "spread" not in market:
            # Both odds sources were refreshed and still have no two-sided spread.
            _alert(alerts, f"{away_abbr}@{home_abbr}: no two-sided spread quote from any source after refresh")
            packs.append({"event": ev, "game": None, "skip_reason": "no_market_after_refresh",
                          "freshness": freshness})
            continue
        sp = market["spread"]
        game = {
            "home_team": _team_block(ev["home"]["name"], home_abbr, team_ratings),
            "away_team": _team_block(ev["away"]["name"], away_abbr, team_ratings),
            "home_rest": float(home_rest if home_rest is not None else home_rt.get("rest_days", 1)),
            "away_rest": float(away_rest if away_rest is not None else away_rt.get("rest_days", 1)),
            "home_travel_miles": 0,
            "away_travel_miles": 0,
            "vegas_spread": float(sp["line"]),
            "spread_odds_home": int(sp["best_a"]["odds"]),
            "spread_odds_away": int(sp["best_b"]["odds"]),
            "market": market,
            "freshness": freshness,
            "commence_time": tip,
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
                    *sorted({q["source"] for q in quotes} - {"espn"}),
                    "espn_injuries",
                    "espn_fantasy",
                    "espn_team_stats",
                    "schedule_form",
                    "covers.com",
                ],
            },
        }
        if "total" in market:
            game["vegas_total"] = float(market["total"]["line"])
            game["total_over_odds"] = int(market["total"]["best_a"]["odds"])
            game["total_under_odds"] = int(market["total"]["best_b"]["odds"])
        if "moneyline" in market:
            game["moneyline_home"] = int(market["moneyline"]["best_a"]["odds"])
            game["moneyline_away"] = int(market["moneyline"]["best_b"]["odds"])
        if prop and prop.get("projected_stat") is not None:
            # Research only: no free source publishes the real prop line, and a
            # line invented near the projection is not a market to bet against.
            game["research"]["prop_candidate"] = {k: prop.get(k) for k in ("player_name", "stat", "projected_stat", "source")}
        packs.append({"event": ev, "game": game})

    return {
        "as_of": datetime.now(timezone.utc).isoformat(),
        "dates": dates,
        "event_count": len(packs),
        "events": packs,
        "data_health_alerts": alerts,
        "refresh_log": refresh_log,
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
