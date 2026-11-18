"""NBA injury reports from free ESPN endpoints (league + per-event summary)."""

from __future__ import annotations

from typing import Any

from .availability import STATUS_WEIGHT, injury_points
from .research_http import get_json

LEAGUE_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={eid}"
TEAMS = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"


def team_id_to_abbr() -> dict[str, str]:
    data = get_json(TEAMS) or {}
    out: dict[str, str] = {}
    for sport in data.get("sports") or []:
        for league in sport.get("leagues") or []:
            for wrap in league.get("teams") or []:
                team = wrap.get("team") or {}
                tid = str(team.get("id") or "")
                abbr = team.get("abbreviation") or ""
                if tid and abbr:
                    out[tid] = abbr
    return out


def _guess_tier(athlete: dict) -> str:
    # ESPN does not always expose star tier; default STARTER for listed guys, ROTATION otherwise.
    pos = str(athlete.get("position") or athlete.get("position", {}).get("abbreviation") if isinstance(athlete.get("position"), dict) else "")
    if athlete.get("starter"):
        return "STARTER"
    if pos.upper() in {"G", "F", "C", "PG", "SG", "SF", "PF"}:
        return "STARTER"
    return "ROTATION"


def _norm_status(raw: str | None) -> str:
    s = (raw or "OUT").upper()
    for key in STATUS_WEIGHT:
        if key in s:
            return key
    if "DAY" in s:
        return "QUESTIONABLE"
    return "OUT"


def fetch_league_injuries() -> dict[str, list[dict[str, Any]]]:
    """{team_abbr: [{player, status, tier, detail}]}"""
    data = get_json(LEAGUE_INJURIES) or {}
    id_map = team_id_to_abbr()
    by_team: dict[str, list[dict[str, Any]]] = {}
    # ESPN shape: {injuries: [ {team, injuries: [...] } ]} or teams list
    blocks = data.get("injuries") or data.get("items") or []
    if not blocks and isinstance(data, dict):
        # alternate: sports->leagues->teams
        for sport in data.get("sports") or []:
            for league in sport.get("leagues") or []:
                blocks.extend(league.get("teams") or [])
    for block in blocks:
        team = block.get("team") or {}
        abbr = team.get("abbreviation") or id_map.get(str(team.get("id") or ""), "")
        if not abbr:
            # some payloads nest differently
            abbr = id_map.get(str(block.get("id") or ""), "UNK")
        rows = []
        for inj in block.get("injuries") or block.get("items") or []:
            athlete = inj.get("athlete") or inj.get("player") or {}
            status = _norm_status(inj.get("status") or inj.get("type") or inj.get("longComment"))
            rows.append(
                {
                    "player": athlete.get("displayName") or athlete.get("fullName") or "Unknown",
                    "status": status,
                    "tier": _guess_tier(athlete),
                    "detail": inj.get("longComment") or inj.get("shortComment") or inj.get("description"),
                    "source": "espn_injuries",
                }
            )
        if abbr:
            by_team.setdefault(abbr, []).extend(rows)
    return by_team


def fetch_event_injuries(event_id: str) -> dict[str, list[dict[str, Any]]]:
    return fetch_event_injuries_checked(event_id)[0]


def fetch_event_injuries_checked(event_id: str) -> tuple[dict[str, list[dict[str, Any]]], bool]:
    """(injuries by team, fetched_ok). fetched_ok is False only when the summary
    request itself failed, so an empty list can be told apart from no data."""
    raw = get_json(SUMMARY.format(eid=event_id))
    return _event_injuries(raw or {}), isinstance(raw, dict)


def _event_injuries(summary: dict) -> dict[str, list[dict[str, Any]]]:
    by_team: dict[str, list[dict[str, Any]]] = {}
    for block in summary.get("injuries") or []:
        team = block.get("team") or {}
        abbr = team.get("abbreviation") or ""
        rows = []
        for inj in block.get("injuries") or []:
            athlete = inj.get("athlete") or {}
            rows.append(
                {
                    "player": athlete.get("displayName") or "Unknown",
                    "status": _norm_status(inj.get("status")),
                    "tier": _guess_tier(athlete),
                    "detail": inj.get("longComment") or inj.get("description"),
                    "source": "espn_summary",
                }
            )
        if abbr:
            by_team[abbr] = rows
    return by_team


def injury_net_for(home_abbr: str, away_abbr: str, board: dict[str, list[dict[str, Any]]]) -> float:
    """Points of home margin: home injuries hurt home, away injuries help home."""
    home_list = board.get(home_abbr, [])
    away_list = board.get(away_abbr, [])
    return injury_points(away_list) - injury_points(home_list)


def news_from_summary(event_id: str) -> dict[str, list[str]]:
    summary = get_json(SUMMARY.format(eid=event_id)) or {}
    articles = (summary.get("news") or {}).get("articles") or []
    headlines = [a.get("headline") or a.get("description") or "" for a in articles if a]
    headlines = [h for h in headlines if h]
    # Split is weak without team tagging; return shared pool for both sides.
    return {"shared": headlines[:12]}
