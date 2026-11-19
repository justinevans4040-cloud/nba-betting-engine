"""odds_gap parsing, quote validation, de-duplication, exhibition handling."""

from __future__ import annotations

import importlib.util
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from odin_nba.odds_gap import parse_lineshop
from odin_nba.quote_validation import DEFAULTS, clean_quotes, operator_key

NOW = datetime(2026, 11, 19, 0, 0, tzinfo=timezone.utc)


def _game(scanned=NOW, **over):
    g = {"sport": "basketball_nba", "home": "Denver Nuggets", "away": "Boston Celtics",
         "scanned_at": scanned.isoformat(),
         "book_odds": {"pinnacle": {"label": "Pinnacle", "home_odds": -150, "away_odds": 135},
                       "kalshi": {"label": "Kalshi", "home_odds": -140, "away_odds": 128}},
         "spread_data": {"all_books": {
             "pinnacle": {"label": "Pinnacle", "home_line": -3.5, "away_line": 3.5, "home_juice": -105, "away_juice": -105},
             "bovada": {"label": "Bovada", "home_line": -3.5, "away_line": 3.5, "home_juice": None, "away_juice": -110}}},
         "totals_data": {"all_books": {"pinnacle": {"label": "Pinnacle", "total": 229.5, "over_juice": -108, "under_juice": -102}}}}
    g.update(over)
    return g


TEAMS = {"nuggets": "DEN", "celtics": "BOS", "clippers": "LAC"}


class OddsGapParse(unittest.TestCase):
    def test_parses_books_without_inventing_juice(self):
        out, meta = parse_lineshop({"stale_after_seconds": 3900, "games": [_game()]}, TEAMS, NOW)
        q = {x["book_key"]: x for x in out[("DEN", "BOS")]}
        self.assertEqual(q["pinnacle"]["home_spread"], -3.5)
        self.assertEqual(q["pinnacle"]["spread_home_odds"], -105)
        self.assertEqual(q["pinnacle"]["total"], 229.5)
        self.assertEqual(q["kalshi"]["ml_home"], -140)
        # Bovada has no home juice: its spread is absent, never filled with -110.
        self.assertNotIn("bovada", q)
        self.assertEqual(meta["games"], 1)

    def test_stale_scan_dropped_using_feed_threshold(self):
        old = _game(scanned=NOW - timedelta(seconds=4000))
        out, meta = parse_lineshop({"stale_after_seconds": 3900, "games": [old]}, TEAMS, NOW)
        self.assertEqual(out, {})
        self.assertEqual(meta["stale_games_dropped"], 1)

    def test_other_sports_and_unknown_teams_ignored(self):
        g1 = _game(sport="basketball_ncaab")
        g2 = _game(home="Purdue Boilermakers")
        out, meta = parse_lineshop({"stale_after_seconds": 3900, "games": [g1, g2]}, TEAMS, NOW)
        self.assertEqual(out, {})
        self.assertEqual(meta["unmatched_games"], 1)


def _q(book, source, sp=-3.5, ho=-110, ao=-110, **kw):
    q = {"book": book, "source": source, "home_spread": sp, "spread_home_odds": ho, "spread_away_odds": ao}
    q.update(kw)
    return q


class Validation(unittest.TestCase):
    def test_operator_keys_merge_feed_labels(self):
        self.assertEqual(operator_key("DK NJ"), "draftkings")
        self.assertEqual(operator_key("draftkings"), "draftkings")
        self.assertEqual(operator_key("Caesars NV"), "caesars")
        self.assertEqual(operator_key("williamhill_us"), "caesars")
        self.assertEqual(operator_key("Polymarket_US"), "polymarket")

    def test_duplicate_operator_counted_once_priority_order(self):
        kept, rep = clean_quotes([_q("draftkings", "espn"), _q("DK NJ", "action_network"),
                                  _q("DraftKings", "odds_gap"), _q("Pinnacle", "odds_gap")], dict(DEFAULTS))
        self.assertEqual(sorted(q["operator"] for q in kept), ["draftkings", "pinnacle"])
        dk = next(q for q in kept if q["operator"] == "draftkings")
        self.assertEqual(dk["source"], "action_network")
        self.assertEqual(len(rep["duplicates"]), 2)

    def test_reference_lines_not_priced(self):
        kept, rep = clean_quotes([_q("Open", "action_network", sp=-1.5), _q("Consensus", "action_network"),
                                  _q("FanDuel NJ", "action_network")], dict(DEFAULTS))
        self.assertEqual([q["operator"] for q in kept], ["fanduel"])
        self.assertEqual(len(rep["reference_lines"]), 2)

    def test_bad_prices_and_outliers_removed(self):
        quotes = [_q("A", "odds_gap"), _q("B", "odds_gap"), _q("C", "odds_gap"),
                  _q("D", "odds_gap", sp=-12.5),               # outlier vs median
                  _q("E", "odds_gap", ho=-900, ao=500),        # price beyond line-price bound
                  _q("F", "odds_gap", ho=-110, ao=50)]         # |price| < 100 is not American odds
        kept, rep = clean_quotes(quotes, dict(DEFAULTS))
        self.assertEqual(sorted(q["operator"] for q in kept), ["a", "b", "c"])
        self.assertEqual(rep["critical"], 0)

    def test_market_level_drop_keeps_other_markets(self):
        q = _q("G", "odds_gap", total=400.0, over_odds=-110, under_odds=-110, ml_home=-150, ml_away=130)
        kept, _ = clean_quotes([q], dict(DEFAULTS))
        self.assertNotIn("total", kept[0])
        self.assertEqual(kept[0]["ml_home"], -150)


def _load_updater():
    p = Path(__file__).resolve().parents[2] / "tools" / "update_nba_history.py"
    spec = importlib.util.spec_from_file_location("update_nba_history", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Exhibitions(unittest.TestCase):
    def test_all_star_games_flagged_not_retried(self):
        m = _load_updater()
        games = [{"id": "1", "home_id": "13", "away_id": "30"},
                 {"id": "2", "home_id": "132374", "away_id": "111386"}]
        self.assertEqual(m.mark_exhibitions(games, {"13", "30"}), 1)
        self.assertTrue(games[1]["exhibition"])
        self.assertNotIn("exhibition", games[0])

    def test_no_franchise_list_flags_nothing(self):
        m = _load_updater()
        games = [{"id": "2", "home_id": "132374", "away_id": "111386"}]
        self.assertEqual(m.mark_exhibitions(games, set()), 0)


if __name__ == "__main__":
    unittest.main()
