"""Build data/past_games.csv from free ESPN schedules + closing odds.

Feeds the existing odin_nba history/neural path. Does not replace the engine.
Columns match odin_nba.history.REQUIRED_COLUMNS.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from odin_nba.research_http import get_json  # noqa: E402  — allowlisted HTTPS only

SCOREBOARD_TEAMS = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"
SCHEDULE = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/"
    "{team_id}/schedule?season={season}"
)
ODDS_INDEX = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/"
    "{eid}/competitions/{eid}/odds"
)
COLUMNS = [
    "date",
    "home_net",
    "away_net",
    "home_rest",
    "away_rest",
    "injury_net",
    "news_net",
    "closing_spread",
    "home_margin",
]


def team_ids() -> list[str]:
    data = get_json(SCOREBOARD_TEAMS) or {}
    out = []
    for sport in data.get("sports") or []:
        for league in sport.get("leagues") or []:
            for wrap in league.get("teams") or []:
                team = wrap.get("team") or {}
                if team.get("id"):
                    out.append(str(team["id"]))
    return out


def _score(competitor: dict) -> float | None:
    raw = competitor.get("score")
    if raw is None:
        return None
    if isinstance(raw, dict):
        raw = raw.get("value", raw.get("displayValue"))
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def parse_schedule_games(payload: dict) -> list[dict]:
    games = []
    for event in payload.get("events") or []:
        comps = event.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        status = ((comp.get("status") or {}).get("type") or {})
        if not status.get("completed"):
            continue
        home = away = None
        for c in comp.get("competitors") or []:
            if c.get("homeAway") == "home":
                home = c
            elif c.get("homeAway") == "away":
                away = c
        if not home or not away:
            continue
        hs, as_ = _score(home), _score(away)
        if hs is None or as_ is None:
            continue
        date = (event.get("date") or comp.get("date") or "")[:10]
        if not date:
            continue
        games.append(
            {
                "id": str(event.get("id") or comp.get("id")),
                "date": date,
                "home_id": str((home.get("team") or {}).get("id") or ""),
                "away_id": str((away.get("team") or {}).get("id") or ""),
                "home_abbr": (home.get("team") or {}).get("abbreviation") or "",
                "away_abbr": (away.get("team") or {}).get("abbreviation") or "",
                "home_score": hs,
                "away_score": as_,
                "home_margin": hs - as_,
            }
        )
    return games


def home_closing_spread(odds: dict) -> float | None:
    """Return closing home line (-6.5 = home favored), or None."""
    home = odds.get("homeTeamOdds") or {}
    for bucket in ("close", "current", "open"):
        block = home.get(bucket) or {}
        ps = block.get("pointSpread") or {}
        raw = ps.get("american") or ps.get("alternateDisplayValue")
        if raw is not None and str(raw).strip() != "":
            try:
                return float(str(raw).replace("+", ""))
            except ValueError:
                pass
    details = (odds.get("details") or "").strip()
    # e.g. "BOS -10.5" — need home abbr context; caller may pass via details only if home favorite.
    spread_abs = odds.get("spread")
    if details and spread_abs is not None:
        try:
            mag = abs(float(spread_abs))
        except (TypeError, ValueError):
            return None
        # details favorite abbreviation is first token
        fav = details.split()[0].upper() if details.split() else ""
        home_is_fav = "home" in details.lower()  # rare
        # Without home abbr here, leave to caller; return signed from provider convention:
        # ESPN "spread" is often absolute; details carry the side.
        if fav:
            return None  # require abbr-aware parse below
        return -mag if home_is_fav else None
    return None


def home_closing_spread_for(odds: dict, home_abbr: str) -> float | None:
    direct = home_closing_spread(odds)
    if direct is not None:
        return direct
    details = (odds.get("details") or "").strip()
    if not details or not home_abbr:
        return None
    parts = details.replace(":", " ").split()
    if len(parts) < 2:
        return None
    fav = parts[0].upper()
    try:
        line = float(parts[1].replace("+", ""))
    except ValueError:
        return None
    # line in details is already signed for the favorite (usually negative)
    if fav == home_abbr.upper():
        return line if line < 0 else -abs(line)
    # away is favorite → home gets the opposite sign
    return -line if line < 0 else abs(line)


def rolling_net(history: list[float], window: int = 20) -> float:
    if not history:
        return 0.0
    chunk = history[-window:]
    return float(sum(chunk) / len(chunk))


def rest_days(last_date: str | None, this_date: str) -> float:
    if not last_date:
        return 3.0
    a = datetime.strptime(last_date, "%Y-%m-%d")
    b = datetime.strptime(this_date, "%Y-%m-%d")
    gap = (b - a).days - 1
    return float(max(0, min(gap, 5)))


def collect_games(seasons: range, sleep_s: float) -> list[dict]:
    ids = team_ids()
    print(f"teams={len(ids)} seasons={seasons.start}..{seasons.stop - 1}", flush=True)
    by_id: dict[str, dict] = {}
    for season in seasons:
        for tid in ids:
            payload = get_json(SCHEDULE.format(team_id=tid, season=season))
            if not payload:
                continue
            for g in parse_schedule_games(payload):
                by_id[g["id"]] = g
            time.sleep(sleep_s)
        print(f"season {season}: unique_games={len(by_id)}", flush=True)
    return sorted(by_id.values(), key=lambda g: (g["date"], g["id"]))


def _consensus_home_spread(event_id: str, home_abbr: str) -> float | None:
    """Median home spread across every free ESPN sportsbook provider for the event."""
    index = get_json(ODDS_INDEX.format(eid=event_id)) or {}
    if int(index.get("count") or 0) <= 0:
        return None
    spreads: list[float] = []
    for item in index.get("items") or []:
        ref = item.get("$ref")
        if not ref:
            continue
        odds = get_json(ref)
        if not odds:
            continue
        # Prefer pregame books; still collect live if that is all we have.
        name = str(((odds.get("provider") or {}).get("name") or "")).lower()
        spread = home_closing_spread_for(odds, home_abbr)
        if spread is None:
            continue
        if "live" in name and spreads:
            continue
        spreads.append(spread)
    if not spreads:
        return None
    spreads.sort()
    mid = len(spreads) // 2
    if len(spreads) % 2:
        return float(spreads[mid])
    return float((spreads[mid - 1] + spreads[mid]) / 2.0)


def attach_odds(games: list[dict], sleep_s: float, checkpoint: Path | None = None) -> list[dict]:
    out = []
    for i, g in enumerate(games, 1):
        spread = _consensus_home_spread(g["id"], g["home_abbr"])
        if spread is None:
            if i % 200 == 0:
                print(f"odds progress {i}/{len(games)} kept={len(out)}", flush=True)
            time.sleep(sleep_s)
            continue
        row = dict(g)
        row["closing_spread"] = spread
        out.append(row)
        if i % 100 == 0:
            print(f"odds progress {i}/{len(games)} kept={len(out)}", flush=True)
            if checkpoint is not None and out:
                write_csv(to_history_rows(out), checkpoint)
                print(f"checkpoint wrote {len(out)} games -> {checkpoint}", flush=True)
        time.sleep(sleep_s)
    return out


def to_history_rows(games_with_odds: list[dict]) -> list[dict]:
    margins: dict[str, list[float]] = defaultdict(list)
    last_played: dict[str, str] = {}
    rows = []
    for g in games_with_odds:
        hid, aid = g["home_id"], g["away_id"]
        home_net = rolling_net(margins[hid])
        away_net = rolling_net(margins[aid])
        rows.append(
            {
                "date": g["date"],
                "home_net": round(home_net, 4),
                "away_net": round(away_net, 4),
                "home_rest": rest_days(last_played.get(hid), g["date"]),
                "away_rest": rest_days(last_played.get(aid), g["date"]),
                "injury_net": 0.0,
                "news_net": 0.0,
                "closing_spread": g["closing_spread"],
                "home_margin": g["home_margin"],
            }
        )
        margins[hid].append(g["home_score"] - g["away_score"])
        margins[aid].append(g["away_score"] - g["home_score"])
        last_played[hid] = g["date"]
        last_played[aid] = g["date"]
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".local/share/odin-lineforge-nba/data/past_games.csv",
    )
    # ESPN free odds for completed games are sparse/absent before ~2018-19.
    # Default window is the era that actually returns closing lines.
    p.add_argument("--start-season", type=int, default=2018)
    p.add_argument("--end-season", type=int, default=2025)
    p.add_argument("--sleep", type=float, default=0.03)
    p.add_argument("--skip-odds-sleep", type=float, default=0.03)
    args = p.parse_args()

    games = collect_games(range(args.start_season, args.end_season + 1), args.sleep)
    print(f"collected_unique={len(games)} seasons={args.start_season}..{args.end_season}", flush=True)
    checkpoint = args.out.with_suffix(".partial.csv")
    with_odds = attach_odds(games, args.skip_odds_sleep, checkpoint=checkpoint)
    print(f"with_closing_odds={len(with_odds)}", flush=True)
    if len(with_odds) < 300:
        print(
            f"FAIL: only {len(with_odds)} games with closing odds "
            "(need ~300+ for neural gate). Not replacing live CSV.",
            flush=True,
        )
        return 2
    rows = to_history_rows(with_odds)
    write_csv(rows, args.out)
    if checkpoint.exists():
        checkpoint.unlink()
    print(f"wrote {len(rows)} rows -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
