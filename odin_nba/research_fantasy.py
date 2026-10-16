"""Fantasy player projections per team (free ESPN Fantasy basketball feed)."""

from __future__ import annotations

import json
import urllib.request
from collections import defaultdict
from typing import Any

from .research_http import UA

FANTASY_DEFAULTS = (
    "https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{season}"
    "/segments/0/leaguedefaults/1?view=kona_player_info"
)

STAT_POINTS = "0"
STAT_REBOUNDS = "6"
STAT_ASSISTS = "3"
STAT_THREES = "17"
STAT_STEALS = "2"
STAT_BLOCKS = "1"
STAT_TURNOVERS = "11"
STAT_MINUTES = "28"


def _num(stats_map: dict, *keys: str) -> float | None:
    for key in keys:
        if key in stats_map:
            try:
                return float(stats_map[key])
            except (TypeError, ValueError):
                continue
    return None


def _get_fantasy_json(season: int) -> dict | list:
    url = FANTASY_DEFAULTS.format(season=season)
    filt = {
        "players": {
            "limit": 1000,
            "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
        }
    }
    req = urllib.request.Request(
        url,
        headers={
            **UA,
            "X-Fantasy-Filter": json.dumps(filt),
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def _best_stat_block(player_wrap: dict) -> dict[str, Any]:
    """Prefer season-average rows (scoringPeriodId 0) over single-game lines."""
    blocks = (player_wrap.get("player") or {}).get("stats") or []
    scored: list[tuple[int, dict]] = []
    for block in blocks:
        raw = block.get("averageStats") or block.get("stats") or {}
        if not raw or "0" not in raw:
            continue
        score = len(raw)
        if block.get("scoringPeriodId") in (0, None):
            score += 100
        if int(block.get("statSplitTypeId") or 0) in (0, 1, 2, 3):
            score += 25
        if block.get("externalId") and str(block.get("externalId")).isdigit() and len(str(block.get("externalId"))) > 6:
            score -= 50  # single game ids
        scored.append((score, {"meta": block, "averageStats": raw}))
    if not scored:
        return {"meta": {}, "averageStats": {}}
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def fetch_fantasy_board(season: int = 2025, id_to_abbr: dict[str, str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Return {team_abbr: [player projection dicts...]} sorted by projected points."""
    id_to_abbr = id_to_abbr or {}
    try:
        data = _get_fantasy_json(season)
    except Exception as exc:  # noqa: BLE001
        print(f"fantasy warn season={season}: {exc}", flush=True)
        data = {}
    players = data if isinstance(data, list) else (data or {}).get("players") or []
    by_team: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for wrap in players:
        pl = wrap.get("player") or {}
        pro = pl.get("proTeamId")
        team_abbr = pl.get("proTeamAbbreviation") or id_to_abbr.get(str(pro or ""), str(pro or "FA"))
        block = _best_stat_block(wrap)
        avg = block["averageStats"]
        pts = _num(avg, STAT_POINTS)
        name = pl.get("fullName") or f"{pl.get('firstName', '')} {pl.get('lastName', '')}".strip()
        if not name or pts is None:
            continue
        by_team[str(team_abbr)].append(
            {
                "player_id": wrap.get("id") or pl.get("id"),
                "name": name,
                "team_id": pro,
                "team": team_abbr,
                "injury_status": pl.get("injuryStatus"),
                "projected": {
                    "points": pts,
                    "rebounds": _num(avg, STAT_REBOUNDS),
                    "assists": _num(avg, STAT_ASSISTS),
                    "threes": _num(avg, STAT_THREES, "13"),
                    "steals": _num(avg, STAT_STEALS),
                    "blocks": _num(avg, STAT_BLOCKS),
                    "turnovers": _num(avg, STAT_TURNOVERS),
                    "minutes": _num(avg, STAT_MINUTES, "40"),
                },
                "default_position": pl.get("defaultPositionId"),
                "source": "espn_fantasy",
            }
        )
    for rows in by_team.values():
        rows.sort(
            key=lambda r: (r["projected"]["points"] is not None, r["projected"]["points"] or -1),
            reverse=True,
        )
    return dict(by_team)


def top_prop_candidate(team_board: list[dict[str, Any]], stat: str = "points") -> dict[str, Any] | None:
    ranked = [p for p in team_board if (p.get("projected") or {}).get(stat) is not None]
    if not ranked:
        return None
    ranked.sort(key=lambda p: p["projected"][stat], reverse=True)
    best = ranked[0]
    return {
        "player_name": best["name"],
        "stat": stat,
        "projected_stat": best["projected"][stat],
        "line": None,
        "source": "espn_fantasy",
    }
