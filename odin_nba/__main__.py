"""Command line: python -m odin_nba [--game FILE] [--history CSV] [--bankroll N] [--json]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import LineForgeNBA
from .history import load_history_csv

SAMPLE_GAME = Path(__file__).resolve().parent.parent / "samples" / "celtics_vs_warriors.json"


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _pick_line(section: dict) -> str:
    evs = ", ".join(f"{side.lower()} {ev:+.1f}%" for side, ev in section["ev_pct"].items())
    if section["pick"] == "PASS":
        return f"PASS  (EV {evs})"
    return f"{section['pick']}  stake {_money(section['stake'])}  (EV {evs})"


def render(report: dict) -> str:
    p = report["projection"]
    s = report["spread"]
    lines = [
        "=" * 64,
        f"ODIN LINEFORGE NBA  |  {report['matchup']}",
        "=" * 64,
        f"Projected score   home {p['home_score']}  away {p['away_score']}  total {p['total']}",
        f"Home margin       {p['home_margin']:+}  (ratings {p['margin_from_ratings']:+}, "
        f"injuries {p['margin_from_injuries']:+}, news {p['margin_from_news']:+})",
        "",
        f"SPREAD home {s['line']:+}   home cover {s['home_cover_pct']['final']}%  "
        f"(model {s['home_cover_pct']['ratings_model']}%, market {s['home_cover_pct']['market_no_vig']}%)",
        f"  -> {_pick_line(s)}",
    ]
    if "total" in report:
        t = report["total"]
        lines += [f"TOTAL {t['line']}   over {t['over_pct']}%  (model {t['model_over_pct']}%)",
                  f"  -> {_pick_line(t)}"]
    if "moneyline" in report:
        m = report["moneyline"]
        lines += [f"MONEYLINE {m['odds']['home']}/{m['odds']['away']}   home win {m['home_win_pct']}%  "
                  f"(model {m['model_home_win_pct']}%)", f"  -> {_pick_line(m)}"]
    if "player_prop" in report:
        pp = report["player_prop"]
        lines += [f"PROP {pp['player']} {pp['stat']} {pp['line']} (proj {pp['projection']})   "
                  f"over {pp['over_pct']}%  (model {pp['model_over_pct']}%)", f"  -> {_pick_line(pp)}"]
    if report["warnings"]:
        lines += ["", "Notes:"] + [f"  - {w}" for w in report["warnings"]]
    lines.append("=" * 64)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Price an NBA game.")
    parser.add_argument("--game", type=Path, default=SAMPLE_GAME, help="Game JSON file")
    parser.add_argument("--history", type=Path, help="CSV of past games to calibrate and train on")
    parser.add_argument("--bankroll", type=float, default=10_000.0)
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of the report")
    args = parser.parse_args()

    engine = LineForgeNBA()
    if args.history:
        engine.calibrate(load_history_csv(args.history))
        r = engine.network.report
        print(f"History: {r.train_games} train / {r.holdout_games} check games. "
              f"Network log loss {r.holdout_log_loss:.4f} vs baseline {r.baseline_log_loss:.4f}. {r.reason}",
              file=sys.stderr)

    report = engine.analyze(json.loads(args.game.read_text()), bankroll=args.bankroll)
    print(json.dumps(report, indent=2) if args.json else render(report))


if __name__ == "__main__":
    main()
