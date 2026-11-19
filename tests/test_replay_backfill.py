"""Archived pregame slates feed the ledger without leakage or stakes."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from odin_nba import learning as L
from odin_nba.history import synthetic_history, write_history_csv

SAMPLE = json.loads((Path(__file__).resolve().parent.parent / "samples" / "celtics_vs_warriors.json").read_text())


def _tool():
    p = Path(__file__).resolve().parents[2] / "tools" / "nba_replay_backfill.py"
    spec = importlib.util.spec_from_file_location("nba_replay_backfill", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class ReplayBackfill(unittest.TestCase):
    def _root(self, captured: str, tip: str) -> Path:
        root = Path(tempfile.mkdtemp())
        (root / "research").mkdir()
        hist = synthetic_history(3000, seed=5)
        hist["date"] = np.array([f"2025-{1 + i % 12:02d}-01" for i in range(len(hist["home_margin"]))])
        write_history_csv(hist, root / "past_games.csv")
        game = dict(SAMPLE)
        game.pop("commence_time", None)
        pack = {"as_of": captured, "events": [{"event": {"event_id": "E1", "name": "X", "start": tip}, "game": game}]}
        (root / "research" / "slate-20261110.json").write_text(json.dumps(pack))
        return root

    def test_pregame_slate_recorded_tagged_and_settles(self):
        root = self._root("2026-11-10T20:00:00+00:00", "2026-11-11T00:30Z")
        r = _tool().replay(root, root / "past_games.csv", "20261118")
        self.assertGreater(r["observations"], 0)
        con = sqlite3.connect(root / "nba_ledger.sqlite3")
        self.assertEqual(con.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0], 0)
        self.assertEqual(con.execute("SELECT SUM(stake) FROM observations").fetchone()[0], 0.0)
        origins = {o for (o,) in con.execute("SELECT origin FROM observation_origin")}
        self.assertEqual(origins, {"replay_archived_pregame"})
        res = L.settle(con, {"E1": {"home_score": 110.0, "away_score": 100.0}})
        self.assertGreater(res["settled_market_rows"], 0)
        # Re-running adds nothing (idempotent).
        self.assertEqual(_tool().replay(root, root / "past_games.csv", "20261118")["observations"], 0)

    def test_capture_after_tip_is_not_pregame(self):
        root = self._root("2026-11-11T01:00:00+00:00", "2026-11-11T00:30Z")
        r = _tool().replay(root, root / "past_games.csv", "20261118")
        self.assertEqual(r["observations"], 0)
        self.assertEqual(r["skipped_not_pregame"], 1)

    def test_old_slate_without_tip_uses_not_started_evidence(self):
        m = _tool()
        cap = m._ts("2026-11-12T22:16:00+00:00")
        ev = {"date": "2026-11-13", "completed": False, "home": {"score": "0"}, "away": {"score": "0"}}
        self.assertTrue(m._pregame(ev, None, cap))
        self.assertFalse(m._pregame(dict(ev, home={"score": "54"}), None, cap))
        self.assertFalse(m._pregame(dict(ev, date="2026-11-11"), None, cap))
        self.assertFalse(m._pregame(dict(ev, completed=True), None, cap))

    def test_live_slates_from_today_are_left_alone(self):
        root = self._root("2026-11-10T20:00:00+00:00", "2026-11-11T00:30Z")
        r = _tool().replay(root, root / "past_games.csv", "20261110")
        self.assertEqual(r["slates"], 0)


if __name__ == "__main__":
    unittest.main()
