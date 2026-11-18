"""Multi-book NBA lines from free public feeds (ESPN providers + consensus pages).

Maps book names Justin cares about when ESPN exposes them (DraftKings, ESPN BET,
etc.). Caesars / BetMGM appear when those provider IDs are present on the event.
No paid Odds API keys.
"""

from __future__ import annotations

import re
import statistics
from typing import Any

from .research_http import get_json, get_text

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={dates}"
ODDS_INDEX = (
    "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/"
    "{eid}/competitions/{eid}/odds"
)

# ESPN provider id → friendly book label
PROVIDER_LABELS = {
    "58": "espn_bet",
    "59": "espn_bet_live",
    "100": "draftkings",
    "31": "caesars",
    "36": "betmgm",
    "37": "fanduel",
    "41": "williamhill",
    "45": "betrivers",
    "98": "hard_rock",
}


def _home_spread_from_odds(odds: dict, home_abbr: str) -> float | None:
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
    if fav == home_abbr.upper():
        return line if line < 0 else -abs(line)
    return -line if line < 0 else abs(line)


def _total_from_odds(odds: dict) -> float | None:
    raw = odds.get("overUnder")
    try:
        return float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def fetch_event_books(event_id: str, home_abbr: str) -> list[dict[str, Any]]:
    """Return one row per sportsbook offering for this ESPN event."""
    index = get_json(ODDS_INDEX.format(eid=event_id)) or {}
    books: list[dict[str, Any]] = []
    for item in index.get("items") or []:
        ref = item.get("$ref")
        if not ref:
            continue
        odds = get_json(ref)
        if not odds:
            continue
        prov = odds.get("provider") or {}
        pid = str(prov.get("id") or "")
        label = PROVIDER_LABELS.get(pid) or re.sub(r"\W+", "_", (prov.get("name") or f"book_{pid}").lower())
        # Skip pure live-reprice books for consensus when a pregame book exists
        spread = _home_spread_from_odds(odds, home_abbr)
        total = _total_from_odds(odds)
        ml_home = (odds.get("homeTeamOdds") or {}).get("moneyLine")
        ml_away = (odds.get("awayTeamOdds") or {}).get("moneyLine")
        sp_home_odds = (odds.get("homeTeamOdds") or {}).get("spreadOdds")
        sp_away_odds = (odds.get("awayTeamOdds") or {}).get("spreadOdds")
        books.append(
            {
                "provider_id": pid,
                "book": label,
                "name": prov.get("name"),
                "details": odds.get("details"),
                "home_spread": spread,
                "total": total,
                "moneyline_home": ml_home,
                "moneyline_away": ml_away,
                "spread_home_odds": sp_home_odds,
                "spread_away_odds": sp_away_odds,
                "over_odds": odds.get("overOdds"),
                "under_odds": odds.get("underOdds"),
                "live": "live" in label or pid == "59",
            }
        )
    return books


def consensus(books: list[dict[str, Any]], *, include_live: bool = False) -> dict[str, Any]:
    """Median consensus across books; wider look = better see."""
    usable = [b for b in books if include_live or not b.get("live")]
    if not usable:
        usable = list(books)
    spreads = [b["home_spread"] for b in usable if b.get("home_spread") is not None]
    totals = [b["total"] for b in usable if b.get("total") is not None]
    ml_h = [b["moneyline_home"] for b in usable if b.get("moneyline_home") is not None]
    ml_a = [b["moneyline_away"] for b in usable if b.get("moneyline_away") is not None]
    out: dict[str, Any] = {
        "books": usable,
        "book_count": len(usable),
        "home_spread": float(statistics.median(spreads)) if spreads else None,
        "total": float(statistics.median(totals)) if totals else None,
        "moneyline_home": int(statistics.median(ml_h)) if ml_h else None,
        "moneyline_away": int(statistics.median(ml_a)) if ml_a else None,
        "spread_range": (min(spreads), max(spreads)) if spreads else None,
        "total_range": (min(totals), max(totals)) if totals else None,
    }
    return out


def covers_consensus_hint(home_abbr: str, away_abbr: str) -> dict[str, Any] | None:
    """Best-effort scrape of Covers NBA matchup odds page (free HTML)."""
    # Covers matchup slugs vary; use odds hub search page text for abbreviations.
    url = "https://www.covers.com/sport/basketball/nba/odds"
    html = get_text(url)
    if not html:
        return None
    # Very loose: look for HOME -6.5 style near abbreviations; store raw presence only.
    blob = re.sub(r"\s+", " ", html)
    hit = home_abbr.upper() in blob.upper() and away_abbr.upper() in blob.upper()
    return {"source": "covers.com", "page": url, "matchup_mentioned": hit}


def scoreboard_events(dates: str) -> list[dict[str, Any]]:
    data = get_json(SCOREBOARD.format(dates=dates)) or {}
    out = []
    for ev in data.get("events") or []:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        home = away = None
        for c in comp.get("competitors") or []:
            if c.get("homeAway") == "home":
                home = c
            elif c.get("homeAway") == "away":
                away = c
        if not home or not away:
            continue
        out.append(
            {
                "event_id": str(ev.get("id")),
                "date": (ev.get("date") or "")[:10],
                "start": ev.get("date") or "",
                "name": ev.get("name"),
                "short_name": ev.get("shortName"),
                "completed": bool(((comp.get("status") or {}).get("type") or {}).get("completed")),
                "home": {
                    "id": str((home.get("team") or {}).get("id") or ""),
                    "abbr": (home.get("team") or {}).get("abbreviation") or "",
                    "name": (home.get("team") or {}).get("displayName") or "",
                    "score": home.get("score"),
                },
                "away": {
                    "id": str((away.get("team") or {}).get("id") or ""),
                    "abbr": (away.get("team") or {}).get("abbreviation") or "",
                    "name": (away.get("team") or {}).get("displayName") or "",
                    "score": away.get("score"),
                },
            }
        )
    return out
