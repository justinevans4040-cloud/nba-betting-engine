"""Outcome probabilities for spreads, totals, moneylines, player props, and parlays."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_STD_NORMAL = NormalDist()
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def _is_whole(x: float) -> bool:
    return float(x).is_integer()


def _line_probs(mean: float, threshold: float, sd: float) -> tuple[float, float, float]:
    """P(above), P(push), P(below) for an integer-valued outcome around `threshold`.

    Scores are whole numbers, so a whole-number line has a real push chance,
    approximated with a half-point continuity correction.
    """
    dist = NormalDist(mean, sd)
    if _is_whole(threshold):
        below = dist.cdf(threshold - 0.5)
        above = 1.0 - dist.cdf(threshold + 0.5)
        return above, 1.0 - above - below, below
    below = dist.cdf(threshold)
    return 1.0 - below, 0.0, below


def spread_probs(expected_home_margin: float, home_spread: float, sd: float) -> dict:
    """Home spread -6.5 means the home team must win by 7+ to cover."""
    home, push, away = _line_probs(expected_home_margin, -home_spread, sd)
    return {"home_cover": home, "away_cover": away, "push": push}


def total_probs(expected_total: float, line: float, sd: float) -> dict:
    over, push, under = _line_probs(expected_total, line, sd)
    return {"over": over, "under": under, "push": push}


def moneyline_probs(expected_home_margin: float, sd: float) -> dict:
    """NBA games can't tie, so the tie mass is split proportionally."""
    home, tie, away = _line_probs(expected_home_margin, 0.0, sd)
    return {"home_win": home / (home + away), "away_win": away / (home + away)}


def _neg_binomial_pmf(k: int, mean: float, variance: float) -> float:
    r = mean * mean / (variance - mean)
    p = mean / variance
    log_pmf = (
        math.lgamma(k + r) - math.lgamma(k + 1) - math.lgamma(r)
        + r * math.log(p) + k * math.log1p(-p)
    )
    return math.exp(log_pmf)


def _poisson_pmf(k: int, mean: float) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def stat_pmf(k: int, mean: float, variance_ratio: float) -> float:
    """Count distribution for a player stat. variance_ratio = variance / mean.

    Real box-score stats vary more than Poisson (ratio 1.0) allows, so a ratio
    above 1 switches to a negative binomial with the same mean.
    """
    if variance_ratio <= 1.0 + 1e-9:
        return _poisson_pmf(k, mean)
    return _neg_binomial_pmf(k, mean, mean * variance_ratio)


def prop_probs(mean: float, line: float, variance_ratio: float = 1.0) -> dict:
    if mean <= 0:
        raise ValueError("Projected stat must be positive")
    line = float(line)
    floor_line = math.floor(line)
    under = sum(stat_pmf(k, mean, variance_ratio) for k in range(floor_line + 1))
    push = 0.0
    if _is_whole(line):
        push = stat_pmf(floor_line, mean, variance_ratio)
        under -= push
    over = max(0.0, 1.0 - under - push)
    return {"over": over, "under": under, "push": push}


def bivariate_normal_cdf(h: float, k: float, rho: float) -> float:
    """P(Z1 <= h, Z2 <= k) for standard normals with correlation rho.

    Uses Plackett's identity: integrate the bivariate density over the
    correlation from 0 to rho.
    """
    rho = float(np.clip(rho, -0.999, 0.999))
    base = _STD_NORMAL.cdf(h) * _STD_NORMAL.cdf(k)
    if rho == 0.0:
        return base
    r = 0.5 * rho * (_GL_NODES + 1.0)
    one_minus = 1.0 - r * r
    density = np.exp(-(h * h - 2.0 * r * h * k + k * k) / (2.0 * one_minus)) / (
        2.0 * math.pi * np.sqrt(one_minus)
    )
    return float(base + 0.5 * rho * np.dot(_GL_WEIGHTS, density))


def parlay_probability(prob_a: float, prob_b: float, correlation: float = 0.0) -> float:
    """Joint hit probability of two legs linked by a Gaussian copula."""
    for p in (prob_a, prob_b):
        if not 0.0 < p < 1.0:
            raise ValueError("Leg probabilities must be strictly between 0 and 1")
    h = _STD_NORMAL.inv_cdf(prob_a)
    k = _STD_NORMAL.inv_cdf(prob_b)
    joint = bivariate_normal_cdf(h, k, correlation)
    lower = max(0.0, prob_a + prob_b - 1.0)
    upper = min(prob_a, prob_b)
    return float(np.clip(joint, lower, upper))
