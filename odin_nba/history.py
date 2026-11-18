"""Historical game data: CSV loading, cover labels, and a synthetic generator for tests."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

FEATURES = ["home_net", "away_net", "home_rest", "away_rest", "injury_net", "news_net", "closing_spread"]
REQUIRED_COLUMNS = ["date", *FEATURES, "home_margin"]


def load_history_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Load past games, sorted by date. One row per game, home-team perspective.

    closing_spread is the home line (-6.5 = home favored by 6.5).
    home_margin is final home score minus away score.
    injury_net is home injury points minus away injury points.
    """
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no games")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    rows.sort(key=lambda r: r["date"])
    rows, rejected = _valid_rows(rows)
    if rejected:
        import sys
        print(f"ODIN_NBA_DATA_HEALTH_ALERT {path}: {rejected} rows rejected (closing_spread is not a point spread)",
              file=sys.stderr)
    data = {c: np.array([float(r[c]) for r in rows]) for c in REQUIRED_COLUMNS if c != "date"}
    data["date"] = np.array([r["date"] for r in rows])
    return data


def _valid_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop rows whose closing_spread is not a half-point line no larger than the
    biggest final margin in the file (catches American odds like -110 stored as
    a spread, which corrupted the 2022-23 season)."""
    bound = max(abs(float(r["home_margin"])) for r in rows)
    good = []
    for r in rows:
        v = float(r["closing_spread"])
        if abs(v) <= bound and abs(v * 2 - round(v * 2)) < 1e-9:
            good.append(r)
    return good, len(rows) - len(good)


def cover_labels(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Returns (labels, keep_mask). Home covers when margin + spread > 0; pushes are dropped."""
    result = data["home_margin"] + data["closing_spread"]
    keep = result != 0
    return (result > 0).astype(float), keep


def feature_matrix(data: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([data[c] for c in FEATURES])


def margin_sd_vs_line(data: dict[str, np.ndarray]) -> float:
    """How far real results land from the closing line, in points."""
    return float(np.std(data["home_margin"] + data["closing_spread"]))


def synthetic_history(num_games: int = 6000, seed: int = 7, line_noise: float = 1.5,
                      game_sd: float = 12.0) -> dict[str, np.ndarray]:
    """Fake games for testing only. Lines are priced from team strength, so covers land near 50%."""
    rng = np.random.default_rng(seed)
    home_net = rng.normal(0.0, 5.0, num_games)
    away_net = rng.normal(0.0, 5.0, num_games)
    home_rest = rng.choice([0, 1, 2, 3], num_games, p=[0.18, 0.52, 0.20, 0.10]).astype(float)
    away_rest = rng.choice([0, 1, 2, 3], num_games, p=[0.22, 0.48, 0.20, 0.10]).astype(float)
    injury_net = rng.normal(0.0, 2.0, num_games)
    news_net = rng.normal(0.0, 0.4, num_games)

    true_edge = (home_net - away_net) + 2.8 + (home_rest - away_rest) * 0.6 - injury_net + news_net
    closing_spread = np.round(-(true_edge + rng.normal(0.0, line_noise, num_games)) * 2.0) / 2.0
    home_margin = np.round(true_edge + rng.normal(0.0, game_sd, num_games))
    home_margin[home_margin == 0] = 1.0

    return {
        "date": np.array([f"synthetic-{i:06d}" for i in range(num_games)]),
        "home_net": home_net,
        "away_net": away_net,
        "home_rest": home_rest,
        "away_rest": away_rest,
        "injury_net": injury_net,
        "news_net": news_net,
        "closing_spread": closing_spread,
        "home_margin": home_margin,
    }


def write_history_csv(data: dict[str, np.ndarray], path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_COLUMNS)
        for i in range(len(data["date"])):
            writer.writerow([data[c][i] for c in REQUIRED_COLUMNS])
