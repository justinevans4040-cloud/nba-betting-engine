"""Independent recompute of engine math vs odin-nba report (hostile audit)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from odin_nba import distributions as dist  # noqa: E402
from odin_nba.availability import injury_points, news_points  # noqa: E402
from odin_nba.engine import EngineConfig, LineForgeNBA  # noqa: E402
from odin_nba.odds import expected_value, remove_vig  # noqa: E402
from odin_nba.ratings import project_game  # noqa: E402


def _approx(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol


def audit_game(path: Path, bankroll: float = 10_000.0) -> list[str]:
    game = json.loads(path.read_text(encoding="utf-8"))
    cfg = EngineConfig()
    report = LineForgeNBA(cfg).analyze(game, bankroll=bankroll)
    fails: list[str] = []

    home, away = game["home_team"], game["away_team"]
    proj = project_game(
        home, away, game["home_rest"], game["away_rest"],
        game.get("home_travel_miles", 0.0), game.get("away_travel_miles", 0.0), cfg.ratings,
    )
    injury_net = injury_points(game.get("home_injuries", [])) - injury_points(game.get("away_injuries", []))
    news_net = news_points(game.get("home_news", [])) - news_points(game.get("away_news", []))
    margin = proj["margin"] - injury_net + news_net
    total = proj["total"]

    if not _approx(report["projection"]["home_margin"], margin, 0.05):
        fails.append(f"margin mismatch report={report['projection']['home_margin']} recomputed={margin}")
    if not _approx(report["projection"]["total"], total, 0.15):
        fails.append(f"total mismatch report={report['projection']['total']} recomputed={total}")

    spread = game["vegas_spread"]
    odds_h = game.get("spread_odds_home", -110)
    odds_a = game.get("spread_odds_away", -110)
    stat = dist.spread_probs(margin, spread, cfg.spread_sd)
    no_push = 1.0 - stat["push"]
    model_home = stat["home_cover"] / no_push
    market_home, _, _ = remove_vig(odds_h, odds_a)
    final_home = cfg.market_weight * market_home + (1.0 - cfg.market_weight) * model_home
    if not _approx(report["spread"]["home_cover_pct"]["final"], final_home * 100, 0.05):
        fails.append(
            f"spread final% mismatch report={report['spread']['home_cover_pct']['final']} "
            f"recomputed={final_home * 100:.4f}"
        )

    # Probabilities must sum sensibly
    for market in ("spread", "total", "player_prop"):
        section = report.get(market)
        if not section:
            continue
        for key, val in section.items():
            if isinstance(val, float) and not math.isfinite(val):
                fails.append(f"{market}.{key} not finite: {val}")

    # EV sign must match pick when not PASS
    for market in ("spread", "total", "moneyline", "player_prop"):
        section = report.get(market)
        if not section or section.get("pick") == "PASS":
            continue
        pick = section["pick"]
        evs = section["ev_pct"]
        if pick not in evs:
            fails.append(f"{market} pick {pick} missing from ev_pct")
            continue
        if evs[pick] < 2.0 - 1e-6:
            fails.append(f"{market} picked {pick} with EV {evs[pick]} < min_ev 2%")
        # picked side must be best EV
        best = max(evs, key=evs.get)
        if best != pick:
            fails.append(f"{market} pick {pick} but best EV is {best}")

    # Independent EV check on spread home side
    p_home = final_home * no_push
    ev_home = expected_value(p_home, odds_h, stat["push"]) * 100
    if not _approx(report["spread"]["ev_pct"]["HOME"], ev_home, 0.15):
        fails.append(
            f"spread HOME EV mismatch report={report['spread']['ev_pct']['HOME']} recomputed={ev_home:.4f}"
        )

    return fails


def main() -> int:
    sample = ROOT / "samples" / "celtics_vs_warriors.json"
    paths = [sample]
    data_games = Path.home() / ".local/share/odin-lineforge-nba/data/games"
    if data_games.is_dir():
        paths.extend(sorted(data_games.glob("20261016_*.json"))[:5])

    all_fails = []
    for path in paths:
        fails = audit_game(path)
        status = "PASS" if not fails else "FAIL"
        print(f"{status} {path.name}")
        for f in fails:
            print(f"  - {f}")
            all_fails.append(f"{path.name}: {f}")
    print(f"audited={len(paths)} failures={len(all_fails)}")
    return 1 if all_fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
