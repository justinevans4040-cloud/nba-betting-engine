import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from odin_nba import CoverNetwork, LineForgeNBA
from odin_nba.availability import injury_points, news_points
from odin_nba.history import cover_labels, load_history_csv, synthetic_history, write_history_csv
from odin_nba.ratings import project_game

SAMPLE = json.loads((Path(__file__).resolve().parent.parent / "samples" / "celtics_vs_warriors.json").read_text())


def game(**changes):
    g = copy.deepcopy(SAMPLE)
    g.update(changes)
    return g


class RatingsTests(unittest.TestCase):
    def test_even_teams_home_edge(self):
        team = {"off_rtg": 114.0, "def_rtg": 114.0, "pace": 100.0}
        p = project_game({**team, "name": "A"}, {**team, "name": "B"}, 1, 1)
        self.assertAlmostEqual(p["margin"], 2.8, places=6)
        self.assertAlmostEqual(p["total"], 228.0, places=6)

    def test_altitude_and_back_to_back(self):
        team = {"off_rtg": 114.0, "def_rtg": 114.0, "pace": 100.0}
        base = project_game({**team, "name": "A"}, {**team, "name": "B"}, 1, 1)["margin"]
        denver = project_game({**team, "name": "Denver Nuggets"}, {**team, "name": "B"}, 1, 1)["margin"]
        tired = project_game({**team, "name": "A"}, {**team, "name": "B"}, 1, 0)["margin"]
        self.assertAlmostEqual(denver - base, 1.2, places=6)
        self.assertGreater(tired, base)

    def test_travel_is_used(self):
        team = {"off_rtg": 114.0, "def_rtg": 114.0, "pace": 100.0}
        near = project_game({**team, "name": "A"}, {**team, "name": "B"}, 1, 1, 0, 0)["margin"]
        far = project_game({**team, "name": "A"}, {**team, "name": "B"}, 1, 1, 0, 3000)["margin"]
        self.assertGreater(far, near)


class AvailabilityTests(unittest.TestCase):
    def test_injuries(self):
        self.assertAlmostEqual(injury_points([{"tier": "MVP_SUPERSTAR", "status": "OUT"}]), 5.5)
        self.assertAlmostEqual(injury_points([{"tier": "STARTER", "status": "questionable"}]), 0.75)

    def test_rest_words_not_double_counted(self):
        self.assertEqual(news_points(["Warriors on fatigued b2b schedule, team rested"]), 0.0)

    def test_losing_streak_is_not_positive(self):
        self.assertLessEqual(news_points(["Team on a losing streak"]), 0.0)
        self.assertGreater(news_points(["Team on a win streak"]), 0.0)

    def test_capped(self):
        self.assertEqual(news_points(["sick illness flu suspended slump distraction"]), -1.0)


class HistoryTests(unittest.TestCase):
    def test_cover_label_sign(self):
        data = {"home_margin": np.array([7.0, 6.0, 7.0, -3.0]),
                "closing_spread": np.array([-6.5, -6.5, -7.0, 4.5])}
        labels, keep = cover_labels(data)
        self.assertEqual(labels[keep].tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(keep.tolist(), [True, True, False, True])

    def test_synthetic_covers_near_half(self):
        labels, keep = cover_labels(synthetic_history(6000))
        self.assertAlmostEqual(labels[keep].mean(), 0.5, delta=0.03)

    def test_csv_round_trip(self):
        data = synthetic_history(50)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "games.csv"
            write_history_csv(data, path)
            loaded = load_history_csv(path)
        np.testing.assert_allclose(loaded["closing_spread"], data["closing_spread"])

    def test_csv_missing_columns(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.csv"
            path.write_text("date,home_net\n2024-01-01,1\n")
            with self.assertRaises(ValueError):
                load_history_csv(path)


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Noisy lines leave a real, learnable edge in the synthetic data.
        cls.data = synthetic_history(8000, seed=3, line_noise=4.0)
        cls.net = CoverNetwork(epochs=800)
        cls.report = cls.net.train(cls.data)

    def test_turns_on_when_it_beats_baseline(self):
        self.assertTrue(self.report.enabled, self.report)

    def test_harder_spread_lowers_network_cover(self):
        row = np.array([5.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        probs = []
        for spread in (-2.5, -6.5, -12.5, -20.5):
            row[-1] = spread
            probs.append(float(self.net.predict(row)[0]))
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_stays_off_on_pure_noise(self):
        data = synthetic_history(4000, seed=11, line_noise=0.0)
        rng = np.random.default_rng(0)
        data["home_margin"] = -data["closing_spread"] + rng.choice([-5.0, 5.0], len(data["date"]))
        self.assertFalse(CoverNetwork(epochs=400).train(data).enabled)

    def test_too_few_games(self):
        self.assertFalse(CoverNetwork().train(synthetic_history(100)).enabled)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "net.npz")
            self.net.save(path)
            loaded = CoverNetwork.load(path)
        row = np.array([5.0, 0.0, 1.0, 1.0, 0.0, 0.0, -4.5])
        self.assertAlmostEqual(float(loaded.predict(row)[0]), float(self.net.predict(row)[0]))
        self.assertTrue(loaded.enabled)


class EngineTests(unittest.TestCase):
    def test_integer_total_publishes_push_probability_for_ev(self):
        result = LineForgeNBA().analyze(game(vegas_total=220.0))
        total = result["total"]
        push = total["push_pct"] / 100
        self.assertGreater(push, 0)
        p = total["over_pct"] / 100 * (1 - push)
        odds = total["odds"]["over"]
        profit = odds / 100 if odds > 0 else 100 / -odds
        ev = p * profit - (1 - p - push)
        self.assertAlmostEqual(ev * 100, total["ev_pct"]["OVER"], delta=0.02)

    def setUp(self):
        self.engine = LineForgeNBA()

    def test_sample_runs_and_is_sane(self):
        r = self.engine.analyze(SAMPLE, bankroll=10_000)
        for market in ("spread", "total", "moneyline", "player_prop"):
            self.assertIn(market, r)
            self.assertLessEqual(r[market]["stake"], self.engine.config.max_bankroll_pct * 10_000)
        self.assertLess(max(r["spread"]["ev_pct"].values()), 25.0)

    def test_huge_home_spread_picks_away(self):
        r = self.engine.analyze(game(vegas_spread=-20.5))
        self.assertEqual(r["spread"]["pick"], "AWAY")
        self.assertGreater(r["spread"]["stake"], 0)

    def test_fair_line_passes(self):
        margin = self.engine.analyze(SAMPLE)["projection"]["home_margin"]
        r = self.engine.analyze(game(vegas_spread=-round(margin * 2) / 2))
        self.assertEqual(r["spread"]["pick"], "PASS")
        self.assertEqual(r["spread"]["stake"], 0.0)

    def test_cover_falls_as_spread_grows(self):
        finals = [self.engine.analyze(game(vegas_spread=s))["spread"]["home_cover_pct"]["final"]
                  for s in (-2.5, -6.5, -12.5, -20.5)]
        self.assertEqual(finals, sorted(finals, reverse=True))

    def test_cover_falls_as_spread_grows_with_network(self):
        engine = LineForgeNBA()
        engine.calibrate(synthetic_history(8000, seed=3, line_noise=4.0))
        self.assertTrue(engine.network.enabled)
        finals = [engine.analyze(game(vegas_spread=s))["spread"]["home_cover_pct"]["final"]
                  for s in (-2.5, -6.5, -12.5, -20.5)]
        self.assertEqual(finals, sorted(finals, reverse=True))

    def test_network_off_is_reported(self):
        r = self.engine.analyze(SAMPLE)
        self.assertTrue(any("Neural network is off" in w for w in r["warnings"]))

    def test_optional_markets_skipped(self):
        g = game()
        for k in ("vegas_total", "moneyline_home", "moneyline_away", "sample_player_prop"):
            g.pop(k)
        r = self.engine.analyze(g)
        self.assertNotIn("total", r)
        self.assertNotIn("moneyline", r)
        self.assertNotIn("player_prop", r)


if __name__ == "__main__":
    unittest.main()
