"""NBA quotes from TheOddsGap line shop (the same feed the NFL engine uses).

One call returns every sport; only NBA games that have not tipped off are
listed. Each book's quote keeps its own prices. A market whose price is
missing is left out for that book: no default -110 is ever filled in.
"""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone
from typing import Any

from .research_http import get_json

ODDS_GAP_URL = "https://theoddsgap.com/api/lineshop"
ODDS_GAP_SPORT = "basketball_nba"
# The line shop scans every sport in one request; it can be slow.
ODDS_GAP_TIMEOUT_S = 120.0


def _american(val) -> int | None:
    if val is None:
        return None
    s = str(val).strip().upper()
    if s in ("EVEN", "EV"):
        return 100
    try:
        return int(float(s.replace("+", "")))
    except ValueError:
        return None


def _num(val) -> float | None:
    try:
        return None if val is None else float(val)
    except (TypeError, ValueError):
        return None


def _nickname(name: str) -> str:
    """'Los Angeles Clippers' and 'LA Clippers' -> 'clippers'. NBA nicknames are unique."""
    parts = str(name or "").strip().lower().split()
    return parts[-1] if parts else ""


def _age_seconds(stamp: str | None, now: datetime) -> float | None:
    if not stamp:
        return None
    try:
        t = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return (now - t).total_seconds()


def parse_lineshop(payload: dict, teams: dict[str, str], now: datetime | None = None) -> tuple[dict, dict]:
    """teams: {nickname: ESPN abbr} for tonight's slate.

    Returns ({(home_abbr, away_abbr): [quote, ...]}, meta). Games scanned longer
    ago than the feed's own stale_after_seconds are dropped as stale.
    """
    now = now or datetime.now(timezone.utc)
    stale_after = _num((payload or {}).get("stale_after_seconds"))
    out: dict[tuple[str, str], list[dict]] = {}
    stale = unmatched = 0
    for g in (payload or {}).get("games") or []:
        if str(g.get("sport") or "") != ODDS_GAP_SPORT:
            continue
        home = teams.get(_nickname(g.get("home")))
        away = teams.get(_nickname(g.get("away")))
        if not home or not away:
            unmatched += 1
            continue
        age = _age_seconds(g.get("scanned_at"), now)
        if stale_after is not None and (age is None or age > stale_after):
            stale += 1
            continue
        ml = g.get("book_odds") or {}
        sp = (g.get("spread_data") or {}).get("all_books") or {}
        tot = (g.get("totals_data") or {}).get("all_books") or {}
        quotes = []
        for bk in sorted(set(ml) | set(sp) | set(tot)):
            label = (ml.get(bk) or sp.get(bk) or tot.get(bk) or {}).get("label") or bk
            q: dict[str, Any] = {"book": label, "book_key": bk, "source": "odds_gap",
                                 "quoted_at": (ml.get(bk) or {}).get("as_of") or g.get("scanned_at")}
            s = sp.get(bk) or {}
            hl, al = _num(s.get("home_line")), _num(s.get("away_line"))
            hj, aj = _american(s.get("home_juice")), _american(s.get("away_juice"))
            if None not in (hl, al, hj, aj) and abs(hl + al) < 1e-9:
                q.update(home_spread=hl, spread_home_odds=hj, spread_away_odds=aj)
            t = tot.get(bk) or {}
            tl, oj, uj = _num(t.get("total")), _american(t.get("over_juice")), _american(t.get("under_juice"))
            if None not in (tl, oj, uj):
                q.update(total=tl, over_odds=oj, under_odds=uj)
            m = ml.get(bk) or {}
            mh, ma = _american(m.get("home_odds")), _american(m.get("away_odds"))
            if None not in (mh, ma):
                q.update(ml_home=mh, ml_away=ma)
            if any(k in q for k in ("home_spread", "total", "ml_home")):
                quotes.append(q)
        if quotes:
            out[(home, away)] = quotes
    meta = {"games": len(out), "stale_games_dropped": stale, "unmatched_games": unmatched,
            "books_avg": round(statistics.fmean(len(v) for v in out.values()), 1) if out else 0,
            "feed_as_of": (payload or {}).get("as_of"), "stale_after_seconds": stale_after}
    return out, meta


def fetch_odds_gap(teams: dict[str, str], attempts: int = 3) -> tuple[dict, dict]:
    meta: dict[str, Any] = {"source": "odds_gap", "fetched_at": datetime.now(timezone.utc).isoformat()}
    payload = None
    for i in range(attempts):
        payload = get_json(ODDS_GAP_URL, retries=1, timeout=ODDS_GAP_TIMEOUT_S)
        if isinstance(payload, dict) and payload.get("games") is not None:
            break
        payload = None
        time.sleep(2 ** i)
    if payload is None:
        meta["status"] = "FAILED"
        return {}, meta
    out, info = parse_lineshop(payload, teams)
    meta.update(info, status="OK" if out else "OK_EMPTY")
    return out, meta
