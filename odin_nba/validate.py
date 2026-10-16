"""Hard validation for game JSON before pricing — no silent NaNs or broken odds."""

from __future__ import annotations

import math
from typing import Any

from .odds import _check_american


def _finite(name: str, value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")
    return x


def _team(name: str, team: dict) -> None:
    if not isinstance(team, dict):
        raise ValueError(f"{name} must be an object")
    for key in ("name", "net_rtg", "off_rtg", "def_rtg", "pace"):
        if key not in team:
            raise ValueError(f"{name} missing {key}")
    for key in ("net_rtg", "off_rtg", "def_rtg", "pace"):
        _finite(f"{name}.{key}", team[key])
    if not str(team.get("name") or "").strip():
        raise ValueError(f"{name}.name is empty")


def validate_game(game: dict) -> dict:
    """Return the same game after checking required fields and odds sanity."""
    if not isinstance(game, dict):
        raise ValueError("game must be a JSON object")
    _team("home_team", game.get("home_team"))
    _team("away_team", game.get("away_team"))
    for key in ("home_rest", "away_rest", "vegas_spread"):
        if key not in game or game[key] is None:
            raise ValueError(f"missing required field {key}")
        _finite(key, game[key])

    for key in ("spread_odds_home", "spread_odds_away"):
        if key in game and game[key] is not None:
            _check_american(_finite(key, game[key]))

    if game.get("vegas_total") is not None:
        _finite("vegas_total", game["vegas_total"])
        for key in ("total_over_odds", "total_under_odds"):
            if game.get(key) is not None:
                _check_american(_finite(key, game[key]))

    # Drop null moneylines so analyze does not treat key-presence as valid odds.
    if game.get("moneyline_home") is None or game.get("moneyline_away") is None:
        game.pop("moneyline_home", None)
        game.pop("moneyline_away", None)
    else:
        _check_american(_finite("moneyline_home", game["moneyline_home"]))
        _check_american(_finite("moneyline_away", game["moneyline_away"]))

    prop = game.get("sample_player_prop")
    if prop is not None:
        if not isinstance(prop, dict):
            raise ValueError("sample_player_prop must be an object")
        for key in ("line", "projected_stat"):
            if prop.get(key) is None:
                raise ValueError(f"sample_player_prop.{key} required")
            _finite(f"sample_player_prop.{key}", prop[key])
        for key in ("over_odds", "under_odds"):
            if prop.get(key) is not None:
                _check_american(_finite(f"sample_player_prop.{key}", prop[key]))
    return game
