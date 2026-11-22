"""Full game analysis: spread, total, moneyline, and player prop, with pick and stake."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import distributions as dist
from .availability import injury_points, news_points
from .gates import market_gate
from .history import margin_sd_vs_line
from .neural import CoverNetwork
from .odds import expected_value, kelly_stake, remove_vig
from .ratings import RatingConfig, project_game
from .validate import validate_game

DEFAULT_PROP_VARIANCE_RATIO = {"points": 1.8, "rebounds": 1.4, "assists": 1.5, "threes": 1.3}


@dataclass
class EngineConfig:
    spread_sd: float = 12.5
    total_sd: float = 18.0
    # Share of the final probability taken from the de-vigged market price.
    # Closing lines are sharp; leaning on them keeps a model mistake from
    # turning into a huge fake edge.
    market_weight: float = 0.5
    network_weight: float = 0.5
    min_ev: float = 0.02
    kelly_fraction: float = 0.25
    max_bankroll_pct: float = 0.05
    big_edge_warning: float = 0.08
    prop_variance_ratio: dict = field(default_factory=lambda: dict(DEFAULT_PROP_VARIANCE_RATIO))
    ratings: RatingConfig = field(default_factory=RatingConfig)
    # Calibration gates (odin_nba.gates). None = legacy behaviour (tests);
    # a dict = per-market weights + actionable flags from walk-forward evidence.
    gates: dict | None = None


def _blend(model_p: float, market_p: float, market_weight: float) -> float:
    return market_weight * market_p + (1.0 - market_weight) * model_p


def _market_fair(game: dict, market: str, odds_a: float, odds_b: float) -> tuple[float, float, str]:
    """Multi-book consensus no-vig probability when present, else this pair's."""
    cons = ((game.get("market") or {}).get(market)) or {}
    fa = cons.get("fair_a")
    p, _, vig = remove_vig(odds_a, odds_b)
    if fa is not None and 0.0 < float(fa) < 1.0:
        return float(fa), vig, f"consensus_{cons.get('books_at_line', '?')}_books"
    return p, vig, "single_quote"


class LineForgeNBA:
    def __init__(self, config: EngineConfig | None = None, network: CoverNetwork | None = None):
        self.config = config or EngineConfig()
        self.network = network

    def calibrate(self, history: dict[str, np.ndarray]) -> None:
        """Set spread spread-of-outcomes from real results and train the network."""
        self.config.spread_sd = margin_sd_vs_line(history)
        self.network = CoverNetwork()
        self.network.train(history)

    def _weights(self, market: str, has_network: bool) -> tuple[float, float, float]:
        """(model, network, market) weights for a market."""
        cfg = self.config
        if cfg.gates is not None:
            w = market_gate(cfg.gates, market).get("weights")
            if w:
                wm, wn, wk = float(w.get("model", 0)), float(w.get("network", 0)), float(w.get("market", 1))
                if not has_network:
                    wk += wn
                    wn = 0.0
                tot = wm + wn + wk
                return wm / tot, wn / tot, wk / tot
        if market == "spread" and has_network:
            m = (1 - cfg.market_weight)
            return m * (1 - cfg.network_weight), m * cfg.network_weight, cfg.market_weight
        return 1 - cfg.market_weight, 0.0, cfg.market_weight

    def _pick(self, sides: list[tuple[str, float, float, float]], bankroll: float, market: str = "spread") -> dict:
        """sides: (name, p_win, p_push, american_odds). Returns the best side or PASS."""
        cfg = self.config
        graded = [
            {"side": name, "win_prob": p, "push_prob": push, "odds": odds,
             "ev": expected_value(p, odds, push)}
            for name, p, push, odds in sides
        ]
        best = max(graded, key=lambda s: s["ev"])
        evs = {s["side"]: round(s["ev"] * 100, 2) for s in graded}
        if best["ev"] < cfg.min_ev:
            return {"pick": "PASS", "ev_pct": evs, "stake": 0.0}
        stake = kelly_stake(best["win_prob"], best["odds"], bankroll, cfg.kelly_fraction,
                            cfg.max_bankroll_pct, best["push_prob"])
        out = {"pick": best["side"], "ev_pct": evs, "stake": stake, "_ev": best["ev"]}
        if cfg.gates is not None:
            gate = market_gate(cfg.gates, market)
            out["actionable"] = gate["actionable"]
            if not gate["actionable"]:
                out["stake"] = 0.0
                out["status"] = "NOT_ACTIONABLE"
                out["gate_reason"] = gate["reason"]
            else:
                out["status"] = "ACTIONABLE"
        return out

    def analyze(self, game: dict, bankroll: float = 10_000.0) -> dict:
        game = validate_game(dict(game))
        bankroll = float(bankroll)
        if bankroll <= 0 or not math.isfinite(bankroll):
            raise ValueError(f"bankroll must be a positive finite number, got {bankroll}")
        cfg = self.config
        home, away = game["home_team"], game["away_team"]
        warnings: list[str] = []

        projection = project_game(
            home, away, game["home_rest"], game["away_rest"],
            game.get("home_travel_miles", 0.0), game.get("away_travel_miles", 0.0), cfg.ratings,
        )
        injury_net = injury_points(game.get("home_injuries", [])) - injury_points(game.get("away_injuries", []))
        news_net = news_points(game.get("home_news", [])) - news_points(game.get("away_news", []))
        margin = projection["margin"] - injury_net + news_net
        total = projection["total"]

        # Spread
        spread = game["vegas_spread"]
        odds_home, odds_away = game.get("spread_odds_home", -110), game.get("spread_odds_away", -110)
        stat = dist.spread_probs(margin, spread, cfg.spread_sd)
        no_push = 1.0 - stat["push"]
        model_home = stat["home_cover"] / no_push

        network_home = None
        if self.network is not None and self.network.enabled:
            features = np.array([home.get("net_rtg", 0.0), away.get("net_rtg", 0.0),
                                 float(game["home_rest"]), float(game["away_rest"]),
                                 injury_net, news_net, spread])
            network_home = float(self.network.predict(features)[0])

        market_home, spread_vig, spread_fair_src = _market_fair(game, "spread", odds_home, odds_away)
        wm, wn, wk = self._weights("spread", network_home is not None)
        final_home = wm * model_home + wn * (network_home if network_home is not None else 0.0) + wk * market_home
        spread_pick = self._pick([
            ("HOME", final_home * no_push, stat["push"], odds_home),
            ("AWAY", (1 - final_home) * no_push, stat["push"], odds_away),
        ], bankroll, "spread")

        result = {
            "matchup": f"{away['name']} @ {home['name']}",
            "projection": {
                "home_score": round(projection["home_score"] - injury_net / 2 + news_net / 2, 1),
                "away_score": round(projection["away_score"] + injury_net / 2 - news_net / 2, 1),
                "home_margin": round(margin, 2),
                "total": round(total, 1),
                "pace": round(projection["pace"], 1),
                "margin_from_ratings": round(projection["margin"], 2),
                "margin_from_injuries": round(-injury_net, 2),
                "margin_from_news": round(news_net, 2),
            },
            "spread": {
                "line": spread,
                "odds": {"home": odds_home, "away": odds_away},
                "home_cover_pct": {
                    "ratings_model": round(stat["home_cover"] / no_push * 100, 2),
                    "network": None if network_home is None else round(network_home * 100, 2),
                    "market_no_vig": round(market_home * 100, 2),
                    "final": round(final_home * 100, 2),
                },
                "market_source": spread_fair_src,
                "weights": {"model": round(wm, 3), "network": round(wn, 3), "market": round(wk, 3)},
                "push_pct": round(stat["push"] * 100, 2),
                "book_margin_pct": round(spread_vig * 100, 2),
                **spread_pick,
            },
        }

        # Total
        if "vegas_total" in game:
            line = game["vegas_total"]
            o_odds, u_odds = game.get("total_over_odds", -110), game.get("total_under_odds", -110)
            tp = dist.total_probs(total, line, cfg.total_sd)
            t_no_push = 1.0 - tp["push"]
            market_over, _, total_src = _market_fair(game, "total", o_odds, u_odds)
            twm, _, twk = self._weights("total", False)
            final_over = twm * (tp["over"] / t_no_push) + twk * market_over
            result["total"] = {
                "line": line,
                "over_pct": round(final_over * 100, 2),
                "under_pct": round((1 - final_over) * 100, 2),
                "push_pct": round(tp["push"] * 100, 6),
                "model_over_pct": round(tp["over"] / t_no_push * 100, 2),
                "market_over_pct": round(market_over * 100, 2),
                "market_source": total_src,
                "odds": {"over": o_odds, "under": u_odds},
                **self._pick([
                    ("OVER", final_over * t_no_push, tp["push"], o_odds),
                    ("UNDER", (1 - final_over) * t_no_push, tp["push"], u_odds),
                ], bankroll, "total"),
            }

        # Moneyline
        if "moneyline_home" in game and "moneyline_away" in game:
            ml = dist.moneyline_probs(margin, cfg.spread_sd)
            market_ml, _, ml_src = _market_fair(game, "moneyline", game["moneyline_home"], game["moneyline_away"])
            mwm, _, mwk = self._weights("moneyline", False)
            final_ml = mwm * ml["home_win"] + mwk * market_ml
            result["moneyline"] = {
                "odds": {"home": game["moneyline_home"], "away": game["moneyline_away"]},
                "home_win_pct": round(final_ml * 100, 2),
                "model_home_win_pct": round(ml["home_win"] * 100, 2),
                "market_home_win_pct": round(market_ml * 100, 2),
                "market_source": ml_src,
                **self._pick([
                    ("HOME", final_ml, 0.0, game["moneyline_home"]),
                    ("AWAY", 1 - final_ml, 0.0, game["moneyline_away"]),
                ], bankroll, "moneyline"),
            }

        # Player prop
        prop = game.get("sample_player_prop")
        if prop:
            stat_name = prop.get("stat", "points").lower()
            ratio = cfg.prop_variance_ratio.get(stat_name, 1.5)
            pp = dist.prop_probs(prop["projected_stat"], prop["line"], ratio)
            o_odds, u_odds = prop.get("over_odds", -110), prop.get("under_odds", -110)
            p_no_push = 1.0 - pp["push"]
            market_over, _, _ = remove_vig(o_odds, u_odds)
            final_over = _blend(pp["over"] / p_no_push, market_over, cfg.market_weight)
            result["player_prop"] = {
                "player": prop.get("player_name"),
                "stat": stat_name,
                "line": prop["line"],
                "projection": prop["projected_stat"],
                "over_pct": round(final_over * 100, 2),
                "model_over_pct": round(pp["over"] / p_no_push * 100, 2),
                "push_pct": round(pp["push"] * 100, 2),
                **self._pick([
                    ("OVER", final_over * p_no_push, pp["push"], o_odds),
                    ("UNDER", (1 - final_over) * p_no_push, pp["push"], u_odds),
                ], bankroll, "player_prop"),
            }

        for market in ("spread", "total", "moneyline", "player_prop"):
            section = result.get(market)
            if section and section.pop("_ev", 0.0) > cfg.big_edge_warning:
                warnings.append(
                    f"{market}: edge above {cfg.big_edge_warning:.0%}. Edges this big usually mean the line "
                    "already knows something (late injury, lineup news). Double-check before betting."
                )

        if self.network is None:
            warnings.append("Neural network is off: no real past games loaded. Picks use the ratings model and the market.")
        elif not self.network.enabled:
            warnings.append("Neural network is off: it did not beat the baseline on recent past games.")

        result["warnings"] = warnings
        return result
