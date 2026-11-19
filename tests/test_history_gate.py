"""History-evidence gate (FIX_LOG 22): a market needs real-price history with ROI CI above zero."""
import unittest

from odin_nba import learning as L


def _ev(roi_ci, priced_n=5000, live_ci=None, live_n=0):
    return {"generated_at": "t", "history": {"total": {"refit": {"all": {
        "priced_n": priced_n, "roi": sum(roi_ci) / 2, "roi_ci": roi_ci, "logloss_model": 0.7, "logloss_market": 0.69}}}},
        "live_ledger": {"total": {"n": live_n, "roi": 0.0, "roi_ci": live_ci}}}


class HistoryGateTests(unittest.TestCase):
    def test_missing_evidence_never_passes(self):
        self.assertFalse(L.history_gate(None, "total", 300, 30)["pass"])

    def test_ci_including_zero_fails(self):
        g = L.history_gate(_ev([-0.04, 0.01]), "total", 300, 30)
        self.assertFalse(g["pass"])
        self.assertIn("not above zero", g["reason"])

    def test_positive_ci_passes(self):
        self.assertTrue(L.history_gate(_ev([0.01, 0.05]), "total", 300, 30)["pass"])

    def test_small_history_fails(self):
        self.assertFalse(L.history_gate(_ev([0.01, 0.05], priced_n=100), "total", 300, 30)["pass"])

    def test_live_contradiction_fails(self):
        g = L.history_gate(_ev([0.01, 0.05], live_ci=[-0.3, -0.01], live_n=60), "total", 300, 30)
        self.assertFalse(g["pass"])

    def test_small_live_sample_cannot_contradict(self):
        self.assertTrue(L.history_gate(_ev([0.01, 0.05], live_ci=[-0.3, -0.01], live_n=10), "total", 300, 30)["pass"])

    def test_with_history_blocks_an_otherwise_actionable_gate(self):
        gate = {"actionable": True, "reason": "ledger ok", "weights": {"model": 1.0, "network": 0.0, "market": 0.0}}
        out = L._with_history(gate, L.history_gate(_ev([-0.02, 0.03]), "total", 300, 30))
        self.assertFalse(out["actionable"])
        self.assertIn("history_gate", out)

    def test_legacy_call_without_history_is_unchanged(self):
        gate = {"actionable": True, "reason": "x"}
        self.assertIs(L._with_history(gate, None), gate)


if __name__ == "__main__":
    unittest.main()
