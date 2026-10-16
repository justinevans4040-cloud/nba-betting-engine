"""Injury and news adjustments, in points of home margin."""

from __future__ import annotations

import re

TIER_POINTS = {
    "MVP_SUPERSTAR": 5.5,
    "ALL_STAR": 3.5,
    "STARTER": 1.5,
    "ROTATION": 0.5,
    "BENCH": 0.1,
}

STATUS_WEIGHT = {
    "OUT": 1.0,
    "DOUBTFUL": 0.85,
    "QUESTIONABLE": 0.5,
    "PROBABLE": 0.1,
    "AVAILABLE": 0.0,
}

# Rest and back-to-back words are deliberately absent: schedule is already
# scored from rest days, and counting it here again would double it.
POSITIVE_TERMS = ["dominant", "win streak", "winning streak", "returns", "returning", "cleared", "healthy"]
NEGATIVE_TERMS = ["losing streak", "slump", "sick", "illness", "flu", "minutes restriction",
                  "minutes_restriction", "trade request", "distraction", "suspended"]


def injury_points(injuries: list[dict]) -> float:
    """Points a team loses from players listed on the report.

    Only list absences that the team's season ratings don't already reflect;
    a player out for months is already baked into off_rtg/def_rtg.
    """
    total = 0.0
    for entry in injuries:
        tier = entry.get("tier", "ROTATION")
        status = entry.get("status", "OUT").upper()
        total += TIER_POINTS.get(tier, 0.5) * STATUS_WEIGHT.get(status, 1.0)
    return total


def _count(terms: list[str], text: str) -> int:
    return sum(1 for t in terms if re.search(rf"\b{re.escape(t)}\b", text))


def news_points(headlines: list[str], cap: float = 1.0) -> float:
    """Small, capped nudge from headline keywords. Range [-cap, +cap]."""
    score = 0.0
    for line in headlines:
        text = line.lower()
        score += 0.35 * _count(POSITIVE_TERMS, text) - 0.45 * _count(NEGATIVE_TERMS, text)
    return max(-cap, min(cap, score))
