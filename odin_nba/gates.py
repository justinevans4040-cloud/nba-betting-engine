"""Per-market calibration gates written by tools/nba_learning.py.

A market is actionable (gets a stake) only when walk-forward, out-of-sample
evidence shows the engine's final probability beats the de-vigged market
(lower 95% bootstrap bound of the log-loss gain above zero) on at least the
configured minimum of settled samples. Missing or unreadable gates mean no
market is actionable: probabilities are still shown, stakes are zero.
"""

from __future__ import annotations

import json
from pathlib import Path

MARKETS = ("spread", "total", "moneyline", "player_prop")


def load_gates(path: str | Path | None) -> dict:
    if path:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(data.get("markets"), dict):
                return data
        except (OSError, ValueError):
            pass
    return {"markets": {m: {"actionable": False, "reason": "no calibration gates file"} for m in MARKETS},
            "source": None}


def market_gate(gates: dict | None, market: str) -> dict:
    g = ((gates or {}).get("markets") or {}).get(market) or {}
    return {
        "actionable": bool(g.get("actionable", False)),
        "reason": g.get("reason") or "market not calibrated",
        "weights": g.get("weights"),
    }
