"""Season team ratings from free ESPN stats + recent schedule margins."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .research_http import get_json

TEAMS = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"
STATS = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/"
    "{season}/types/2/teams/{tid}/statistics/0"
)
SCHEDULE = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/"
    "{tid}/schedule?season={season}"
)


def _stat_map(payload: dict | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(payload, dict):
        return out
    cats = (payload.get("splits") or {}).get("categories") or payload.get("categories") or []
    for cat in cats:
        for st in cat.get("stats") or []:
            name = st.get("name")
            val = st.get("value")
            if name is not None and isinstance(val, (int, float)):
                out[str(name)] = float(val)
    return out


def _team_directory() -> list[dict[str, str]]:
    data = get_json(TEAMS) or {}
    out: list[dict[str, str]] = []
    for sport in data.get("sports") or []:
        for league in sport.get("leagues") or []:
            for wrap in league.get("teams") or []:
                team = wrap.get("team") or {}
                tid = str(team.get("id") or "")
                abbr = str(team.get("abbreviation") or "")
                name = str(team.get("displayName") or team.get("name") or "")
                if tid and abbr:
                    out.append({"id": tid, "abbr": abbr, "name": name})
    return out


def _margins_from_schedule_cache(cache_path: Path | None) -> dict[str, list[tuple[str, float]]]:
    """abbr -> [(date, margin), ...] chronological."""
    by_abbr: dict[str, list[tuple[str, float]]] = defaultdict(list)
    if not cache_path or not cache_path.is_file():
        return by_abbr
    try:
        games = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return by_abbr
    for g in games:
        date = g.get("date") or ""
        ha, aa = g.get("home_abbr") or "", g.get("away_abbr") or ""
        hs, as_ = g.get("home_score"), g.get("away_score")
        if not date or not ha or not aa or hs is None or as_ is None:
            continue
        by_abbr[ha].append((date, float(hs) - float(as_)))
        by_abbr[aa].append((date, float(as_) - float(hs)))
    for abbr in by_abbr:
        by_abbr[abbr].sort(key=lambda x: x[0])
    return by_abbr


def _rolling_net(points: list[tuple[str, float]], window: int = 20) -> float:
    if not points:
        return 0.0
    chunk = points[-window:]
    return float(sum(m for _, m in chunk) / len(chunk))


def _rest_before(points: list[tuple[str, float]], as_of: str) -> float:
    """Days of rest before as_of (YYYY-MM-DD), capped like bootstrap."""
    prior = [d for d, _ in points if d < as_of]
    if not prior:
        return 3.0
    last = prior[-1]
    a = datetime.strptime(last, "%Y-%m-%d")
    b = datetime.strptime(as_of, "%Y-%m-%d")
    gap = (b - a).days - 1
    return float(max(0, min(gap, 5)))


def fetch_league_ratings(
    season: int = 2025,
    *,
    schedule_cache: Path | None = None,
    as_of: str | None = None,
    window: int = 20,
) -> dict[str, dict[str, Any]]:
    """Return {abbr: {name, net_rtg, off_rtg, def_rtg, pace, rest_days?}}.

    Off/pace from ESPN season stats. Net from recent schedule margins (cache preferred).
    def_rtg = off_rtg - net_rtg so the engine's net edge matches recent form.
    """
    teams = _team_directory()
    margins = _margins_from_schedule_cache(schedule_cache)
    # If cache empty, pull prior season schedules (one pass).
    if not margins:
        for t in teams:
            payload = get_json(SCHEDULE.format(tid=t["id"], season=season)) or {}
            for event in payload.get("events") or []:
                comps = event.get("competitions") or []
                if not comps:
                    continue
                comp = comps[0]
                status = ((comp.get("status") or {}).get("type") or {})
                if not status.get("completed"):
                    continue
                date = (event.get("date") or "")[:10]
                home = away = None
                for c in comp.get("competitors") or []:
                    if c.get("homeAway") == "home":
                        home = c
                    elif c.get("homeAway") == "away":
                        away = c
                if not home or not away or not date:
                    continue
                try:
                    hs = float(home.get("score") if not isinstance(home.get("score"), dict) else home["score"].get("value"))
                    as_ = float(away.get("score") if not isinstance(away.get("score"), dict) else away["score"].get("value"))
                except (TypeError, ValueError):
                    continue
                ha = (home.get("team") or {}).get("abbreviation") or ""
                aa = (away.get("team") or {}).get("abbreviation") or ""
                if ha:
                    margins[ha].append((date, hs - as_))
                if aa:
                    margins[aa].append((date, as_ - hs))
        for abbr in margins:
            margins[abbr].sort(key=lambda x: x[0])

    as_of = as_of or datetime.now().strftime("%Y-%m-%d")
    out: dict[str, dict[str, Any]] = {}
    for t in teams:
        st = _stat_map(get_json(STATS.format(season=season, tid=t["id"])))
        pace = float(st.get("paceFactor") or 100.0)
        ppe = st.get("pointsPerEstimatedPossessions")
        if ppe is not None:
            off = float(ppe) * 100.0
        else:
            avg_pts = st.get("avgPoints")
            off = float(avg_pts) / pace * 100.0 if avg_pts and pace else 112.0
        pts = margins.get(t["abbr"]) or []
        # Prefer margins on/before as_of so we do not leak future results.
        pts = [(d, m) for d, m in pts if d < as_of] or pts
        net = _rolling_net(pts, window=window)
        deff = off - net
        row: dict[str, Any] = {
            "name": t["name"],
            "abbr": t["abbr"],
            "net_rtg": round(net, 2),
            "off_rtg": round(off, 2),
            "def_rtg": round(deff, 2),
            "pace": round(pace, 2),
            "rest_days": _rest_before(pts, as_of),
            "source_season": season,
            "form_games": min(len(pts), window),
            # Completed-game dates (cache stores UTC tip-off dates) so callers
            # can compute rest against each game's own UTC tip-off date.
            "game_dates": [d for d, _ in (margins.get(t["abbr"]) or [])][-10:],
        }
        out[t["abbr"]] = row
    return out
