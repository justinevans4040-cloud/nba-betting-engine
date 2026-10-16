"""Refresh multi-source NBA research into the LIVE data tree.

Usage on Ichabod:
  python3 tools/run_nba_research.py --dates 20251016
  python3 tools/run_nba_research.py --dates today

Writes:
  ~/.local/share/odin-lineforge-nba/data/research/slate-*.json
  ~/.local/share/odin-lineforge-nba/data/games/<date>_AWAY_at_HOME.json
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from odin_nba.research_slate import build_research_pack, write_research_outputs  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dates", default="today", help="YYYYMMDD or 'today'")
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path.home() / ".local/share/odin-lineforge-nba/data",
    )
    p.add_argument("--fantasy-season", type=int, default=2025)
    args = p.parse_args()
    dates = args.dates
    if dates.lower() == "today":
        dates = datetime.utcnow().strftime("%Y%m%d")

    print(f"research slate dates={dates}", flush=True)
    pack = build_research_pack(dates, fantasy_season=args.fantasy_season)
    written = write_research_outputs(pack, args.data_root)
    print(f"events={pack.get('event_count')} files={len(written)}", flush=True)
    for key, path in written.items():
        print(f"  {key}: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
