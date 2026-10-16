"""Unit tests for ratings helpers (no network)."""

from __future__ import annotations

import unittest

from odin_nba.research_ratings import _rolling_net, _rest_before


class RatingsHelpersTests(unittest.TestCase):
    def test_rolling_net_window(self):
        pts = [(f"2025-01-{i:02d}", float(i)) for i in range(1, 6)]
        self.assertAlmostEqual(_rolling_net(pts, window=3), (3 + 4 + 5) / 3)

    def test_rest_before(self):
        pts = [("2025-01-01", 1.0), ("2025-01-03", 2.0)]
        # Jan 5 after Jan 3 => 1 day rest
        self.assertEqual(_rest_before(pts, "2025-01-05"), 1.0)
        self.assertEqual(_rest_before([], "2025-01-05"), 3.0)


if __name__ == "__main__":
    unittest.main()
