"""Small NumPy neural network that predicts home-cover probability from past games.

It only switches on after it beats a no-edge baseline on games it never trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .history import cover_labels, feature_matrix


def _log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class TrainingReport:
    train_games: int
    holdout_games: int
    holdout_log_loss: float
    baseline_log_loss: float
    holdout_accuracy: float
    enabled: bool
    reason: str


@dataclass
class CoverNetwork:
    hidden_dim: int = 16
    learning_rate: float = 0.05
    epochs: int = 1500
    l2: float = 1e-3
    seed: int = 42
    min_improvement: float = 0.002
    enabled: bool = False
    report: TrainingReport | None = None
    _params: dict = field(default_factory=dict, repr=False)

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self._params
        hidden = np.tanh(X @ p["W1"] + p["b1"])
        logits = hidden @ p["W2"] + p["b2"]
        return hidden, 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return (X - self._params["mean"]) / self._params["std"]

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        n_in = X.shape[1]
        p = self._params
        p["W1"] = rng.normal(0, np.sqrt(1.0 / n_in), (n_in, self.hidden_dim))
        p["b1"] = np.zeros(self.hidden_dim)
        p["W2"] = rng.normal(0, np.sqrt(1.0 / self.hidden_dim), (self.hidden_dim, 1))
        p["b2"] = np.zeros(1)
        Xs = self._scale(X)
        y = y.reshape(-1, 1)
        m = len(Xs)
        for _ in range(self.epochs):
            hidden, out = self._forward(Xs)
            # Cross-entropy with a sigmoid output: the output gradient is simply (out - y).
            d_logits = (out - y) / m
            dW2 = hidden.T @ d_logits + self.l2 * p["W2"]
            d_hidden = (d_logits @ p["W2"].T) * (1.0 - hidden ** 2)
            dW1 = Xs.T @ d_hidden + self.l2 * p["W1"]
            p["W2"] -= self.learning_rate * dW2
            p["b2"] -= self.learning_rate * d_logits.sum(axis=0)
            p["W1"] -= self.learning_rate * dW1
            p["b1"] -= self.learning_rate * d_hidden.sum(axis=0)

    def train(self, data: dict[str, np.ndarray], holdout_fraction: float = 0.2) -> TrainingReport:
        """Train on the earliest games and grade on the most recent ones."""
        y_all, keep = cover_labels(data)
        X_all = feature_matrix(data)[keep]
        y_all = y_all[keep]
        n = len(y_all)
        split = int(n * (1.0 - holdout_fraction))
        if split < 200 or n - split < 100:
            self.enabled = False
            self.report = TrainingReport(split, n - split, float("nan"), float("nan"), float("nan"),
                                         False, "Not enough games to train and check (need about 300+).")
            return self.report

        X_train, y_train = X_all[:split], y_all[:split]
        X_hold, y_hold = X_all[split:], y_all[split:]
        self._params = {"mean": X_train.mean(axis=0), "std": X_train.std(axis=0) + 1e-8}
        self._fit(X_train, y_train)

        p_hold = self._forward(self._scale(X_hold))[1].ravel()
        hold_loss = _log_loss(p_hold, y_hold)
        # The market's de-vigged spread price is a coin flip, so the baseline the
        # network must beat is p=0.5 (log loss ln 2), not the training cover rate.
        base_loss = _log_loss(np.full_like(y_hold, 0.5), y_hold)
        accuracy = float(np.mean((p_hold > 0.5) == y_hold))
        self.enabled = hold_loss < base_loss - self.min_improvement
        reason = (
            "Beat the no-edge baseline on recent games it never saw."
            if self.enabled
            else "Did not beat the no-edge baseline on recent games, so it stays off."
        )
        self.report = TrainingReport(split, n - split, hold_loss, base_loss, accuracy, self.enabled, reason)
        return self.report

    def predict(self, features: np.ndarray) -> np.ndarray:
        if not self._params:
            raise RuntimeError("Network has not been trained")
        X = np.atleast_2d(features)
        return self._forward(self._scale(X))[1].ravel()

    def save(self, path: str) -> None:
        np.savez(path, enabled=self.enabled, **self._params)

    @classmethod
    def load(cls, path: str) -> "CoverNetwork":
        stored = np.load(path)
        net = cls()
        net._params = {k: stored[k] for k in ("W1", "b1", "W2", "b2", "mean", "std")}
        net.hidden_dim = net._params["W1"].shape[1]
        net.enabled = bool(stored["enabled"])
        return net
