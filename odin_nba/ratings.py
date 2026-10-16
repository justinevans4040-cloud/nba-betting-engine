"""Team efficiency projection: pace, offense/defense ratings, home court, rest, travel, altitude."""

from __future__ import annotations

from dataclasses import dataclass

ALTITUDE_TEAMS = {"Denver Nuggets", "Utah Jazz"}


@dataclass
class RatingConfig:
    home_court_points: float = 2.8
    altitude_points: float = 1.2
    back_to_back_per100: float = -2.2
    well_rested_per100: float = 0.8
    travel_per100_per_1000mi: float = -0.4


def rest_adjustment(rest_days: int, travel_miles: float, cfg: RatingConfig) -> float:
    """Offensive-efficiency change (points per 100 possessions) from schedule."""
    adj = 0.0
    if rest_days == 0:
        adj += cfg.back_to_back_per100
    elif rest_days >= 3:
        adj += cfg.well_rested_per100
    adj += (travel_miles / 1000.0) * cfg.travel_per100_per_1000mi
    return adj


def project_game(
    home: dict,
    away: dict,
    home_rest: int,
    away_rest: int,
    home_travel_miles: float = 0.0,
    away_travel_miles: float = 0.0,
    cfg: RatingConfig | None = None,
) -> dict:
    """Projected score from season efficiency ratings.

    Offensive/defensive ratings already include shooting, turnovers, rebounding
    and free throws, so the Four Factors are not added on top.
    """
    cfg = cfg or RatingConfig()
    home_off = home.get("off_rtg", 114.0) + rest_adjustment(home_rest, home_travel_miles, cfg)
    away_off = away.get("off_rtg", 114.0) + rest_adjustment(away_rest, away_travel_miles, cfg)
    home_def = home.get("def_rtg", 114.0)
    away_def = away.get("def_rtg", 114.0)
    pace = (home.get("pace", 99.0) + away.get("pace", 99.0)) / 2.0

    home_edge = cfg.home_court_points
    if home.get("altitude", home.get("name") in ALTITUDE_TEAMS):
        home_edge += cfg.altitude_points
    # home_edge is in game points; convert to per-100 so pace scaling keeps it intact.
    edge_per100 = home_edge * 100.0 / pace

    home_eff = (home_off + away_def) / 2.0 + edge_per100 / 2.0
    away_eff = (away_off + home_def) / 2.0 - edge_per100 / 2.0
    home_score = home_eff * pace / 100.0
    away_score = away_eff * pace / 100.0

    return {
        "home_score": home_score,
        "away_score": away_score,
        "margin": home_score - away_score,
        "total": home_score + away_score,
        "pace": pace,
    }
