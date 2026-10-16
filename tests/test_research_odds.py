"""Offline tests for multi-book consensus helpers."""

from __future__ import annotations

import unittest

from odin_nba.research_odds import consensus


class ConsensusTests(unittest.TestCase):
    def test_median_ignores_live_when_pregame_exists(self):
        books = [
            {"book": "espn_bet", "home_spread": -6.5, "total": 224.5, "moneyline_home": -250, "moneyline_away": 200, "live": False},
            {"book": "draftkings", "home_spread": -7.0, "total": 225.0, "moneyline_home": -260, "moneyline_away": 210, "live": False},
            {"book": "espn_bet_live", "home_spread": -18.5, "total": 240.0, "moneyline_home": -800, "moneyline_away": 500, "live": True},
        ]
        c = consensus(books)
        self.assertEqual(c["book_count"], 2)
        self.assertEqual(c["home_spread"], -6.75)
        self.assertEqual(c["total"], 224.75)


if __name__ == "__main__":
    unittest.main()
