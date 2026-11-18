"""Multi-book NBA prices: Action Network (many books) + ESPN providers.

Every quote keeps its own prices. Fair probabilities come from removing each
book's vig separately and averaging across books that quote the consensus
(median) line; the price used for a bet is the best price offered at that
line. Nothing is invented: a market with no real two-sided quote is absent.
"""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone
from typing import Any

from .odds import remove_vig
from .research_http import get_json

AN_SCOREBOARD = "https://api.actionnetwork.com/web/v2/scoreboard/nba?date={dates}&periods=event"
AN_BOOKS = "https://api.actionnetwork.com/web/v1/books"

# Action Network / other feeds -> ESPN abbreviations used everywhere else.
ABBR_CANON = {"GSW": "GS", "NYK": "NY", "NOP": "NO", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH",
              "PHO": "PHX", "BRK": "BKN", "NJN": "BKN"}


def canon(abbr: str | None) -> str:
    a = str(abbr or "").upper().strip()
    return ABBR_CANON.get(a, a)


def _pair(rows: list[dict], a: str, b: str) -> tuple[dict | None, dict | None]:
    by = {}
    for r in rows or []:
        if r.get("is_live") or str(r.get("line_status") or "normal") not in ("normal", ""):
            continue
        if r.get("odds") is None:
            continue
        by.setdefault(str(r.get("side")), []).append(r)
    if a not in by or b not in by:
        return None, None
    # Same line on both sides (spread: home = -away; total: equal).
    for ra in by[a]:
        for rb in by[b]:
            va, vb = ra.get("value"), rb.get("value")
            if va is None or vb is None:
                continue
            if abs(float(va) + float(vb)) < 1e-9 or abs(float(va) - float(vb)) < 1e-9:
                return ra, rb
    return None, None


def fetch_action_network(dates: str, attempts: int = 3) -> tuple[dict, dict]:
    """{(home, away): [quote, ...]} for one ESPN slate date, plus fetch meta."""
    meta: dict[str, Any] = {"source": "action_network", "fetched_at": datetime.now(timezone.utc).isoformat()}
    payload = None
    for i in range(attempts):
        payload = get_json(AN_SCOREBOARD.format(dates=dates))
        if isinstance(payload, dict) and payload.get("games") is not None:
            break
        time.sleep(2 ** i)
    if not isinstance(payload, dict):
        meta["status"] = "FAILED"
        return {}, meta
    names = {}
    books = get_json(AN_BOOKS) or {}
    for b in books.get("books") or [] if isinstance(books, dict) else []:
        if b.get("id") is not None:
            names[str(b["id"])] = str(b.get("display_name") or b.get("name") or f"book_{b['id']}")
    out: dict[tuple[str, str], list[dict]] = {}
    for g in payload.get("games") or []:
        teams = {t.get("id"): t for t in g.get("teams") or []}
        home = canon((teams.get(g.get("home_team_id")) or {}).get("abbr"))
        away = canon((teams.get(g.get("away_team_id")) or {}).get("abbr"))
        if not home or not away:
            continue
        quotes = []
        for bid, mk in (g.get("markets") or {}).items():
            ev = (mk or {}).get("event") or {}
            q: dict[str, Any] = {"book": names.get(str(bid), f"an_book_{bid}"), "source": "action_network"}
            h, a = _pair(ev.get("spread"), "home", "away")
            if h:
                q.update(home_spread=float(h["value"]), spread_home_odds=int(h["odds"]), spread_away_odds=int(a["odds"]))
            o, u = _pair(ev.get("total"), "over", "under")
            if o:
                q.update(total=float(o["value"]), over_odds=int(o["odds"]), under_odds=int(u["odds"]))
            mh = [r for r in ev.get("moneyline") or [] if r.get("side") == "home" and not r.get("is_live") and r.get("odds") is not None]
            ma = [r for r in ev.get("moneyline") or [] if r.get("side") == "away" and not r.get("is_live") and r.get("odds") is not None]
            if mh and ma:
                q.update(ml_home=int(mh[0]["odds"]), ml_away=int(ma[0]["odds"]))
            if len(q) > 2:
                quotes.append(q)
        out[(home, away)] = quotes
    meta.update(status="OK", games=len(out), books_avg=round(statistics.fmean([len(v) for v in out.values()]), 1) if out else 0)
    return out, meta


def espn_quotes(books: list[dict]) -> list[dict]:
    """Normalise research_odds.fetch_event_books rows (pregame only)."""
    out = []
    for b in books or []:
        if b.get("live"):
            continue
        q: dict[str, Any] = {"book": b.get("book") or b.get("name"), "source": "espn"}
        if b.get("home_spread") is not None and b.get("spread_home_odds") is not None and b.get("spread_away_odds") is not None:
            q.update(home_spread=float(b["home_spread"]), spread_home_odds=int(b["spread_home_odds"]),
                     spread_away_odds=int(b["spread_away_odds"]))
        if b.get("total") is not None and b.get("over_odds") is not None and b.get("under_odds") is not None:
            q.update(total=float(b["total"]), over_odds=int(b["over_odds"]), under_odds=int(b["under_odds"]))
        if b.get("moneyline_home") is not None and b.get("moneyline_away") is not None:
            q.update(ml_home=int(b["moneyline_home"]), ml_away=int(b["moneyline_away"]))
        if len(q) > 2:
            out.append(q)
    return out


def _valid(o) -> bool:
    try:
        return abs(float(o)) >= 100
    except (TypeError, ValueError):
        return False


def market_consensus(quotes: list[dict]) -> dict[str, Any]:
    """Consensus line, multi-book no-vig probability, and best price per side."""
    out: dict[str, Any] = {"books": sorted({q["book"] for q in quotes}), "book_count": len({q["book"] for q in quotes})}
    specs = (("spread", "home_spread", "spread_home_odds", "spread_away_odds"),
             ("total", "total", "over_odds", "under_odds"),
             ("moneyline", None, "ml_home", "ml_away"))
    for name, line_key, ka, kb in specs:
        rows = [q for q in quotes if _valid(q.get(ka)) and _valid(q.get(kb)) and (line_key is None or q.get(line_key) is not None)]
        if not rows:
            continue
        line = None
        if line_key:
            line = float(statistics.median(q[line_key] for q in rows))
            at = [q for q in rows if abs(q[line_key] - line) < 1e-9]
            if not at:  # median between two lines: use the most quoted line
                counts: dict[float, int] = {}
                for q in rows:
                    counts[q[line_key]] = counts.get(q[line_key], 0) + 1
                line = max(counts, key=lambda v: (counts[v], -abs(v - line)))
                at = [q for q in rows if abs(q[line_key] - line) < 1e-9]
            rows = at
        fair = [remove_vig(q[ka], q[kb]) for q in rows]
        best_a = max(rows, key=lambda q: _dec(q[ka]))
        best_b = max(rows, key=lambda q: _dec(q[kb]))
        out[name] = {
            "line": line,
            "fair_a": statistics.fmean(f[0] for f in fair),
            "fair_b": statistics.fmean(f[1] for f in fair),
            "fair_spread_across_books": (round(max(f[0] for f in fair) - min(f[0] for f in fair), 4)),
            "avg_overround": statistics.fmean(f[2] for f in fair),
            "best_a": {"odds": int(best_a[ka]), "book": best_a["book"]},
            "best_b": {"odds": int(best_b[kb]), "book": best_b["book"]},
            "books_at_line": len(rows),
            "line_range": [min(q[line_key] for q in quotes if q.get(line_key) is not None),
                           max(q[line_key] for q in quotes if q.get(line_key) is not None)] if line_key else None,
        }
    return out


def _dec(o: float) -> float:
    o = float(o)
    return 1 + (o / 100.0 if o > 0 else 100.0 / abs(o))
