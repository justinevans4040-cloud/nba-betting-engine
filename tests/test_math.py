import math
import unittest

from odin_nba import distributions as dist
from odin_nba.odds import (american_to_decimal, decimal_to_american, expected_value,
                           kelly_stake, remove_vig)


class OddsTests(unittest.TestCase):
    def test_conversions_round_trip(self):
        for odds in (-250, -110, 100, 150, 400):
            self.assertAlmostEqual(decimal_to_american(american_to_decimal(odds)), odds, places=2)
        self.assertAlmostEqual(american_to_decimal(150), 2.5)
        self.assertAlmostEqual(american_to_decimal(-110), 1.909090, places=5)

    def test_rejects_impossible_odds(self):
        with self.assertRaises(ValueError):
            american_to_decimal(-50)

    def test_vig_removal(self):
        a, b, vig = remove_vig(-110, -110)
        self.assertAlmostEqual(a, 0.5)
        self.assertAlmostEqual(vig, 0.047619, places=5)
        a, b, _ = remove_vig(-200, 170)
        self.assertAlmostEqual(a + b, 1.0)
        self.assertGreater(a, b)

    def test_expected_value(self):
        self.assertAlmostEqual(expected_value(0.5238095, -110), 0.0, places=5)
        self.assertAlmostEqual(expected_value(0.5, 100), 0.0)
        self.assertAlmostEqual(expected_value(0.5, 100, p_push=0.1), 0.1)

    def test_kelly(self):
        self.assertEqual(kelly_stake(0.52, -110, 10_000), 0.0)
        # Full Kelly at +100 with 55% is 10%; quarter Kelly is 2.5%.
        self.assertAlmostEqual(kelly_stake(0.55, 100, 10_000, max_bankroll_pct=1.0), 250.0)
        self.assertEqual(kelly_stake(0.80, 100, 10_000), 300.0)


class SpreadAndTotalTests(unittest.TestCase):
    def test_spread_sign(self):
        p = dist.spread_probs(6.5, -6.5, 12.5)
        self.assertAlmostEqual(p["home_cover"], 0.5, places=6)
        self.assertGreater(dist.spread_probs(10, -6.5, 12.5)["home_cover"], 0.6)
        self.assertGreater(dist.spread_probs(-3, +4.5, 12.5)["home_cover"], 0.5)

    def test_harder_spread_lowers_cover(self):
        covers = [dist.spread_probs(8.0, s, 12.5)["home_cover"] for s in (-2.5, -6.5, -12.5, -20.5)]
        self.assertEqual(covers, sorted(covers, reverse=True))

    def test_whole_number_line_has_push(self):
        p = dist.spread_probs(7.0, -7.0, 12.5)
        self.assertGreater(p["push"], 0.02)
        self.assertAlmostEqual(p["home_cover"] + p["away_cover"] + p["push"], 1.0)
        self.assertEqual(dist.spread_probs(7.0, -6.5, 12.5)["push"], 0.0)

    def test_totals(self):
        t = dist.total_probs(230.0, 225.5, 18.0)
        self.assertGreater(t["over"], 0.5)
        self.assertAlmostEqual(t["over"] + t["under"], 1.0)

    def test_moneyline(self):
        self.assertAlmostEqual(dist.moneyline_probs(0.0, 12.5)["home_win"], 0.5)
        self.assertGreater(dist.moneyline_probs(5.0, 12.5)["home_win"], 0.6)


class PropTests(unittest.TestCase):
    def test_negative_binomial_matches_mean_and_variance(self):
        mean, ratio = 29.8, 1.8
        ks = range(0, 200)
        pmf = [dist.stat_pmf(k, mean, ratio) for k in ks]
        m = sum(k * p for k, p in zip(ks, pmf))
        var = sum((k - m) ** 2 * p for k, p in zip(ks, pmf))
        self.assertAlmostEqual(sum(pmf), 1.0, places=6)
        self.assertAlmostEqual(m, mean, places=4)
        self.assertAlmostEqual(var, mean * ratio, places=3)

    def test_wider_spread_is_less_confident(self):
        poisson_over = dist.prop_probs(29.8, 27.5, 1.0)["over"]
        nb_over = dist.prop_probs(29.8, 27.5, 1.8)["over"]
        self.assertGreater(poisson_over, nb_over)
        self.assertGreater(nb_over, 0.5)

    def test_whole_number_line_push_not_counted_as_under(self):
        p = dist.prop_probs(29.8, 28, 1.8)
        self.assertGreater(p["push"], 0.0)
        self.assertAlmostEqual(p["over"] + p["under"] + p["push"], 1.0)
        below = sum(dist.stat_pmf(k, 29.8, 1.8) for k in range(28))
        self.assertAlmostEqual(p["under"], below)

    def test_accepts_int_line(self):
        dist.prop_probs(10.0, 9)


class ParlayTests(unittest.TestCase):
    def test_known_closed_form(self):
        for rho in (-0.6, -0.2, 0.3, 0.8):
            expected = 0.25 + math.asin(rho) / (2 * math.pi)
            self.assertAlmostEqual(dist.bivariate_normal_cdf(0.0, 0.0, rho), expected, places=6)

    def test_independent_is_product(self):
        self.assertAlmostEqual(dist.parlay_probability(0.6, 0.55, 0.0), 0.33)

    def test_never_beats_weakest_leg(self):
        for rho in (0.25, 0.9, 0.99):
            self.assertLessEqual(dist.parlay_probability(0.9, 0.2, rho), 0.2 + 1e-12)

    def test_positive_correlation_raises_joint(self):
        self.assertGreater(dist.parlay_probability(0.55, 0.55, 0.3), 0.55 * 0.55)
        self.assertLess(dist.parlay_probability(0.55, 0.55, -0.3), 0.55 * 0.55)


if __name__ == "__main__":
    unittest.main()
