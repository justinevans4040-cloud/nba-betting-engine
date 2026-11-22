import csv
import os
import tempfile
import unittest

import numpy as np

from odin_nba.books import market_consensus
from odin_nba.engine import EngineConfig, LineForgeNBA
from odin_nba.history import load_history_csv
from odin_nba import learning as L
from odin_nba.neural import CoverNetwork
from odin_nba.research_slate import _rest_from_dates
from tests.test_engine import SAMPLE


class BooksTests(unittest.TestCase):
    def test_multi_book_devig_and_best_price(self):
        q = [
            {"book": "A", "source": "an", "home_spread": -4.5, "spread_home_odds": -110, "spread_away_odds": -110},
            {"book": "B", "source": "an", "home_spread": -4.5, "spread_home_odds": -105, "spread_away_odds": -115},
            {"book": "C", "source": "an", "home_spread": -5.5, "spread_home_odds": -110, "spread_away_odds": -110},
        ]
        m = market_consensus(q)["spread"]
        self.assertEqual(m["line"], -4.5)
        self.assertEqual(m["books_at_line"], 2)
        self.assertEqual(m["best_a"], {"odds": -105, "book": "B"})
        self.assertEqual(m["best_b"], {"odds": -110, "book": "A"})
        self.assertAlmostEqual(m["fair_a"] + m["fair_b"], 1.0)
        self.assertLess(m["fair_a"], 0.5)  # B pays more on home, so home is the less likely side

    def test_no_quote_no_market(self):
        self.assertNotIn("spread", market_consensus([{"book": "A", "source": "an", "ml_home": -150, "ml_away": 130}]))


class GateTests(unittest.TestCase):
    def test_closed_market_evidence_does_not_withhold_picks(self):
        gates = {"markets": {m: {"actionable": False} for m in ("spread", "total", "moneyline")}}
        r = LineForgeNBA(EngineConfig(gates=gates)).analyze(SAMPLE, bankroll=1000)
        for market in ("spread", "total", "moneyline"):
            self.assertNotEqual(r[market]["pick"], "PASS")
            self.assertNotIn("status", r[market])

    def test_actionable_quarter_kelly_capped_at_five_percent(self):
        gates = {"markets": {"moneyline": {"actionable": True, "reason": "ok",
                                           "weights": {"model": 1.0, "network": 0.0, "market": 0.0}}}}
        cfg = EngineConfig(gates=gates)
        r = LineForgeNBA(cfg).analyze(SAMPLE, bankroll=1000)
        self.assertLessEqual(r["moneyline"]["stake"], 0.05 * 1000 + 1e-9)
        self.assertEqual(cfg.kelly_fraction, 0.25)

    def test_consensus_market_prob_used(self):
        g = dict(SAMPLE)
        g["market"] = {"spread": {"fair_a": 0.61, "books_at_line": 7}}
        gates = {"markets": {"spread": {"actionable": False, "reason": "x",
                                        "weights": {"model": 0.0, "network": 0.0, "market": 1.0}}}}
        r = LineForgeNBA(EngineConfig(gates=gates)).analyze(g)
        self.assertAlmostEqual(r["spread"]["home_cover_pct"]["final"], 61.0)
        self.assertEqual(r["spread"]["market_source"], "consensus_7_books")


class HistoryTests(unittest.TestCase):
    def test_odds_stored_as_spread_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.csv")
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["date", "home_net", "away_net", "home_rest", "away_rest", "injury_net", "news_net",
                            "closing_spread", "home_margin"])
                w.writerow(["2022-10-20", 1, 0, 1, 1, 0, 0, -110.0, 7])
                w.writerow(["2022-10-21", 1, 0, 1, 1, 0, 0, -6.5, 30])
            data = load_history_csv(p)
            self.assertEqual(list(data["closing_spread"]), [-6.5])

    def test_network_baseline_is_coin_flip(self):
        rng = np.random.default_rng(3)
        n = 1500
        data = {"date": np.array([f"2020-01-{i % 28 + 1:02d}" for i in range(n)])}
        for c in ("home_net", "away_net", "home_rest", "away_rest", "injury_net", "news_net"):
            data[c] = rng.normal(size=n)
        data["closing_spread"] = rng.choice([-3.5, 3.5], size=n)
        data["home_margin"] = -data["closing_spread"] + rng.normal(size=n) * 12  # line is fair
        rep = CoverNetwork().train(data)
        self.assertAlmostEqual(rep.baseline_log_loss, float(np.log(2)), places=6)
        self.assertFalse(rep.enabled)


class RestTests(unittest.TestCase):
    def test_back_to_back_with_utc_dates(self):
        # Last game tipped 2026-11-18 UTC (Nov 17 evening ET); tonight tips 2026-11-19 UTC.
        self.assertEqual(_rest_from_dates(["2026-11-15", "2026-11-18"], "2026-11-19"), 0.0)
        self.assertIsNone(_rest_from_dates([], "2026-11-19"))


class LedgerTests(unittest.TestCase):
    def test_record_settle_clv_and_gate(self):
        con = L.connect(":memory:")
        picks = {"as_of": "2026-11-18T20:00:00+00:00", "games": [{
            "ok": True, "event_id": "1", "matchup": "A @ B", "commence_time": "2026-11-19T00:00:00Z",
            "books": 7, "verified": True,
            "report": {"spread": {"line": -4.5, "odds": {"home": -110, "away": -110},
                                  "home_cover_pct": {"market_no_vig": 50.0, "ratings_model": 60.0, "final": 56.0},
                                  "pick": "HOME", "ev_pct": {"HOME": 6.9, "AWAY": -16}, "stake": 25.0,
                                  "actionable": True}}}]}
        self.assertEqual(L.record(con, picks, 1000.0), {"observations": 1, "new_recommendations": 1})
        later = dict(picks, as_of="2026-11-18T23:30:00+00:00")
        later["games"][0]["report"]["spread"]["home_cover_pct"]["market_no_vig"] = 55.0
        L.record(con, later, 1000.0)
        L.record(con, later, 1000.0)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0], 2)
        finals = {"1": {"home_score": 110, "away_score": 100}}
        L.settle(con, finals)
        from unittest.mock import patch
        from odin_nba.closing_lines import refresh_closes
        close = {"provider":"Book", "home_line":-4.5,"home_spread":-110,"away_spread":-110,
                 "home_ml":-150,"away_ml":130,"total_line":210.5,"over":-110,"under":-110}
        with patch('odin_nba.closing_lines.fetch_close',return_value=close):
            self.assertEqual(refresh_closes(con, finals),1)
        rows = con.execute("SELECT cycle_at, graded, result, profit, clv FROM predictions ORDER BY cycle_at").fetchall()
        self.assertEqual(rows[0][1], 0)
        self.assertEqual(rows[1][1:3], (1, "W"))
        self.assertAlmostEqual(rows[1][3], 100 / 110)
        self.assertAlmostEqual(rows[1][4], (1 + 100 / 110) * 0.5 - 1)
        identity = L.record_weekly_evaluation(con, {"markets":{"spread":{"weights":{"model":.5}}}})
        stored = con.execute("SELECT metrics_json FROM weekly_model_evaluations WHERE evaluation_id=?", (identity,)).fetchone()
        metrics = __import__('json').loads(stored[0])
        self.assertEqual(metrics['graded_picks']['spread']['wins'], 1)
        self.assertEqual(L.record_weekly_evaluation(con, {"markets":{"spread":{"weights":{"model":.5}}}}), identity)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM weekly_model_evaluations").fetchone()[0], 1)
        res, profit, clv = con.execute("SELECT result, profit, clv_ev FROM recommendations").fetchone()
        self.assertEqual(res, "W")
        self.assertAlmostEqual(profit, 22.73, places=2)
        self.assertAlmostEqual(clv, (1 + 100 / 110) * 0.55 - 1, places=6)
        gate = L.fit_market_weights(con, "spread")
        self.assertEqual(gate["n_settled"], 1)
        self.assertEqual(gate["weights"]["model"], 0.5)
        self.assertEqual(gate["weights"]["market"], 0.5)

    def test_postgame_prices_not_recorded(self):
        con = L.connect(":memory:")
        picks = {"as_of": "2026-11-19T01:00:00+00:00", "games": [{
            "ok": True, "event_id": "1", "commence_time": "2026-11-19T00:00:00Z",
            "report": {"moneyline": {"odds": {"home": -150, "away": 130}, "market_home_win_pct": 58.0,
                                     "model_home_win_pct": 60.0, "home_win_pct": 59.0, "pick": "PASS"}}}]}
        self.assertEqual(L.record(con, picks, 1000.0)["observations"], 0)


if __name__ == "__main__":
    unittest.main()
