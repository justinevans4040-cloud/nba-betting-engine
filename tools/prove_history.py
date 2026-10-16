"""Prove past_games.csv calibrates and enables the neural net."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Prefer LIVE app tree when present on Ichabod; else repo checkout.
LIVE_APP = Path.home() / ".local/share/odin-lineforge-nba/app"
ROOT = LIVE_APP if (LIVE_APP / "odin_nba").is_dir() else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from odin_nba.engine import LineForgeNBA  # noqa: E402
from odin_nba.history import load_history_csv  # noqa: E402

DEFAULT_CSV = Path.home() / ".local/share/odin-lineforge-nba/data/past_games.csv"
SAMPLE = ROOT / "samples" / "celtics_vs_warriors.json"


def main() -> int:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.is_file():
        print(f"FAIL: missing {csv_path}")
        return 2
    data = load_history_csv(csv_path)
    n = len(data["date"])
    print(f"rows={n} date_range={data['date'][0]}..{data['date'][-1]}")
    engine = LineForgeNBA()
    engine.calibrate(data)
    r = engine.network.report
    print(
        f"train={r.train_games} holdout={r.holdout_games} "
        f"hold_loss={r.holdout_log_loss:.4f} baseline={r.baseline_log_loss:.4f} "
        f"enabled={r.enabled} reason={r.reason}"
    )
    game = json.loads(SAMPLE.read_text(encoding="utf-8"))
    report = engine.analyze(game)
    net = report["spread"]["home_cover_pct"].get("network")
    print(
        f"sample_spread_final={report['spread']['home_cover_pct']['final']} "
        f"network_pct={net} pick={report['spread']['pick']}"
    )
    warns = report.get("warnings") or []
    print("warnings:", "; ".join(warns) if warns else "(none)")
    if n < 300:
        print("FAIL: need ~300+ games")
        return 2
    if not r.enabled:
        print("WARN: history loaded but neural stayed off")
        return 1
    print("PASS history wired")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
