"""Validation + URL allowlist hardening tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from odin_nba.engine import LineForgeNBA
from odin_nba.research_http import assert_safe_url, get_json
from odin_nba.validate import validate_game

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "celtics_vs_warriors.json"


class ValidateGameTests(unittest.TestCase):
    def test_sample_game_valid(self):
        game = json.loads(SAMPLE.read_text(encoding="utf-8"))
        validate_game(game)

    def test_rejects_null_spread(self):
        game = json.loads(SAMPLE.read_text(encoding="utf-8"))
        game["vegas_spread"] = None
        with self.assertRaises(ValueError):
            validate_game(game)

    def test_strips_null_moneylines(self):
        game = json.loads(SAMPLE.read_text(encoding="utf-8"))
        game["moneyline_home"] = None
        game["moneyline_away"] = 150
        cleaned = validate_game(game)
        self.assertNotIn("moneyline_home", cleaned)
        self.assertNotIn("moneyline_away", cleaned)

    def test_rejects_bad_american_odds(self):
        game = json.loads(SAMPLE.read_text(encoding="utf-8"))
        game["spread_odds_home"] = -50
        with self.assertRaises(ValueError):
            validate_game(game)

    def test_engine_rejects_nan_bankroll(self):
        game = json.loads(SAMPLE.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            LineForgeNBA().analyze(game, bankroll=float("nan"))


class UrlAllowlistTests(unittest.TestCase):
    def test_allows_espn_https(self):
        u = assert_safe_url("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard")
        self.assertTrue(u.startswith("https://site.api.espn.com/"))

    def test_upgrades_http_espn_ref(self):
        u = assert_safe_url(
            "http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/1/competitions/1/odds/58"
        )
        self.assertTrue(u.startswith("https://sports.core.api.espn.com/"))

    def test_blocks_file_and_lan(self):
        with self.assertRaises(ValueError):
            assert_safe_url("file:///etc/passwd")
        with self.assertRaises(ValueError):
            assert_safe_url("http://127.0.0.1/secret")
        with self.assertRaises(ValueError):
            assert_safe_url("https://evil.example/x")
        self.assertIsNone(get_json("file:///etc/passwd"))


if __name__ == "__main__":
    unittest.main()
