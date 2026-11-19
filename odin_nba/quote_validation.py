"""Clean and de-duplicate sportsbook quotes before any price is used.

Same checks the NFL fetcher applies (price and line bounds, two-sided
markets only), plus a cross-book outlier check, and one quote per operator:
the same operator seen through two feeds counts once (first feed in priority
order wins). Reference lines (Action Network 'Open' and 'Consensus') are not
bettable quotes; they are kept for display but never priced.

Bounds come from ~/.config/odin-lineforge-nba/odds_validation.json when that
file exists; the defaults below mirror the NFL sanitizer's price bounds.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

CONFIG_PATH = Path.home() / ".config/odin-lineforge-nba/odds_validation.json"

DEFAULTS: dict[str, Any] = {
    # American price bounds (NFL fetch-odds.py _sanitize_price).
    "min_abs_price": 100,
    "max_abs_line_price": 400,
    "max_abs_moneyline_price": 5000,
    # Line bounds for an NBA full-game market.
    "max_abs_spread": 30.0,
    "min_total": 170.0,
    "max_total": 290.0,
    # A book whose line is this far from the cross-book median is a bad quote.
    "max_spread_dev_from_median": 3.0,
    "max_total_dev_from_median": 6.0,
    # Two-way overround bounds (exchanges sit near 1.0).
    "min_overround": 0.97,
    "max_overround": 1.15,
    # Priority when one operator is reachable through several feeds.
    "source_priority": ["action_network", "odds_gap", "espn"],
}

REFERENCE_BOOKS = {"open", "consensus"}

# Feed labels -> one operator key ("DK NJ", "draftkings", "DraftKings" -> draftkings).
ALIASES = {
    "dk": "draftkings", "williamhill": "caesars", "williamhill_us": "caesars", "william_hill": "caesars",
    "betonlineag": "betonline", "betonline_ag": "betonline", "mybookieag": "mybookie", "mybookie_ag": "mybookie",
    "polymarket_us": "polymarket", "hardrockbet": "hard_rock", "hard_rock_bet": "hard_rock",
    "espnbet": "espn_bet", "ballybet": "bally_bet", "betparx": "betparx", "fanatics_sportsbook": "fanatics",
}
REGION = re.compile(r"_(nj|nv|pa|az|co|il|in|ia|mi|ny|va|tn|oh|ma|nc|us)$")


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    p = path or CONFIG_PATH
    try:
        cfg.update(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    return cfg


def operator_key(label: str | None) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", str(label or "").lower()).strip("_")
    k = REGION.sub("", k)
    return ALIASES.get(k, k)


def _price_ok(p, lo, cap) -> bool:
    try:
        return lo <= abs(float(p)) <= cap
    except (TypeError, ValueError):
        return False


def _overround(a, b) -> float:
    def imp(o):
        o = float(o)
        return 100.0 / (o + 100.0) if o > 0 else abs(o) / (abs(o) + 100.0)
    return imp(a) + imp(b)


def _strip(q: dict, keys: tuple[str, ...]) -> None:
    for k in keys:
        q.pop(k, None)


SPREAD_KEYS = ("home_spread", "spread_home_odds", "spread_away_odds")
TOTAL_KEYS = ("total", "over_odds", "under_odds")
ML_KEYS = ("ml_home", "ml_away")


def clean_quotes(quotes: list[dict], cfg: dict | None = None) -> tuple[list[dict], dict]:
    """Return (bettable quotes, report). Nothing is invented; bad markets are removed."""
    cfg = cfg or load_config()
    lo = cfg["min_abs_price"]
    report: dict[str, Any] = {"input_quotes": len(quotes), "reference_lines": [], "duplicates": [],
                              "dropped_markets": [], "dropped_quotes": []}
    prio = {s: i for i, s in enumerate(cfg["source_priority"])}
    ordered = sorted(quotes, key=lambda q: prio.get(q.get("source"), len(prio)))
    seen: dict[str, str] = {}
    kept: list[dict] = []
    for q0 in ordered:
        q = dict(q0)
        op = operator_key(q.get("book"))
        if op in REFERENCE_BOOKS:
            report["reference_lines"].append({"book": q.get("book"), "source": q.get("source"),
                                              "home_spread": q.get("home_spread"), "total": q.get("total")})
            continue
        if op in seen:
            report["duplicates"].append({"operator": op, "source": q.get("source"), "kept_from": seen[op]})
            continue
        q["operator"] = op
        why = []
        if "home_spread" in q:
            if not (_price_ok(q.get("spread_home_odds"), lo, cfg["max_abs_line_price"]) and
                    _price_ok(q.get("spread_away_odds"), lo, cfg["max_abs_line_price"]) and
                    abs(float(q["home_spread"])) <= cfg["max_abs_spread"] and
                    cfg["min_overround"] <= _overround(q["spread_home_odds"], q["spread_away_odds"]) <= cfg["max_overround"]):
                _strip(q, SPREAD_KEYS); why.append("spread")
        if "total" in q:
            if not (_price_ok(q.get("over_odds"), lo, cfg["max_abs_line_price"]) and
                    _price_ok(q.get("under_odds"), lo, cfg["max_abs_line_price"]) and
                    cfg["min_total"] <= float(q["total"]) <= cfg["max_total"] and
                    cfg["min_overround"] <= _overround(q["over_odds"], q["under_odds"]) <= cfg["max_overround"]):
                _strip(q, TOTAL_KEYS); why.append("total")
        if "ml_home" in q:
            if not (_price_ok(q.get("ml_home"), lo, cfg["max_abs_moneyline_price"]) and
                    _price_ok(q.get("ml_away"), lo, cfg["max_abs_moneyline_price"]) and
                    cfg["min_overround"] <= _overround(q["ml_home"], q["ml_away"]) <= cfg["max_overround"]):
                _strip(q, ML_KEYS); why.append("moneyline")
        if why:
            report["dropped_markets"].append({"book": q.get("book"), "source": q.get("source"), "markets": why})
        if not any(k in q for k in ("home_spread", "total", "ml_home")):
            report["dropped_quotes"].append({"book": q.get("book"), "source": q.get("source")})
            continue
        seen[op] = q.get("source")
        kept.append(q)
    # Cross-book outlier check against the median line.
    for key, keys, dev in (("home_spread", SPREAD_KEYS, cfg["max_spread_dev_from_median"]),
                           ("total", TOTAL_KEYS, cfg["max_total_dev_from_median"])):
        lines = [float(q[key]) for q in kept if key in q]
        if len(lines) < 3:
            continue
        med = statistics.median(lines)
        for q in kept:
            if key in q and abs(float(q[key]) - med) > dev:
                report["dropped_markets"].append({"book": q.get("book"), "source": q.get("source"),
                                                  "markets": [f"{key}_outlier_vs_median_{med}"]})
                _strip(q, keys)
    kept = [q for q in kept if any(k in q for k in ("home_spread", "total", "ml_home"))]
    report["kept_quotes"] = len(kept)
    report["operators"] = sorted(q["operator"] for q in kept)
    report["critical"] = 0 if kept else 1
    report["warn"] = len(report["dropped_markets"]) + len(report["dropped_quotes"])
    return kept, report
