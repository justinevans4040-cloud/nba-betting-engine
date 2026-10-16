"""Odds conversions, vig removal, expected value, and Kelly sizing."""

from __future__ import annotations


def _check_american(odds: float) -> None:
    if abs(odds) < 100:
        raise ValueError(f"American odds must be <= -100 or >= +100, got {odds}")


def american_to_decimal(odds: float) -> float:
    _check_american(odds)
    if odds > 0:
        return odds / 100.0 + 1.0
    return 100.0 / abs(odds) + 1.0


def decimal_to_american(decimal_odds: float) -> float:
    if decimal_odds <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got {decimal_odds}")
    if decimal_odds >= 2.0:
        return round((decimal_odds - 1.0) * 100.0, 2)
    return round(-100.0 / (decimal_odds - 1.0), 2)


def implied_probability(odds: float) -> float:
    return 1.0 / american_to_decimal(odds)


def remove_vig(odds_a: float, odds_b: float) -> tuple[float, float, float]:
    """Proportional vig removal for a two-way market.

    Returns (fair_prob_a, fair_prob_b, overround).
    """
    imp_a = implied_probability(odds_a)
    imp_b = implied_probability(odds_b)
    total = imp_a + imp_b
    return imp_a / total, imp_b / total, total - 1.0


def expected_value(p_win: float, odds: float, p_push: float = 0.0) -> float:
    """EV per 1 unit staked. A push returns the stake."""
    profit = american_to_decimal(odds) - 1.0
    p_lose = 1.0 - p_win - p_push
    return p_win * profit - p_lose


def kelly_stake(
    p_win: float,
    odds: float,
    bankroll: float,
    fraction: float = 0.25,
    max_bankroll_pct: float = 0.03,
    p_push: float = 0.0,
) -> float:
    """Fractional Kelly stake in dollars, capped at max_bankroll_pct of bankroll.

    With pushes, the growth-optimal full-Kelly fraction is
    (b*p_win - p_lose) / (b * (p_win + p_lose)).
    """
    b = american_to_decimal(odds) - 1.0
    p_lose = 1.0 - p_win - p_push
    edge = b * p_win - p_lose
    if b <= 0 or edge <= 0:
        return 0.0
    full_kelly = edge / (b * (p_win + p_lose))
    stake = bankroll * min(full_kelly * fraction, max_bankroll_pct)
    return round(stake, 2)
