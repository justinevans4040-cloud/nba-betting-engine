"""Load measured per-market model weights."""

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
    return {"markets": {}, "source": None}


def market_gate(gates: dict | None, market: str) -> dict:
    g = ((gates or {}).get("markets") or {}).get(market) or {}
    return {"weights": g.get("weights")}
