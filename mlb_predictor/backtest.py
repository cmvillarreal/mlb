"""Replays historical completed games through the Elo model to bootstrap
ratings and/or validate calibration (Brier score, log loss, bucketed
calibration table)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from mlb_predictor.data.mlb_stats import ScheduledGame
from mlb_predictor.models.elo import EloRatingSystem
from mlb_predictor.teams import find_team_in_text


@dataclass
class CalibrationBucket:
    low: float
    high: float
    n: int = 0
    wins: int = 0

    @property
    def predicted_mid(self) -> float:
        return (self.low + self.high) / 2

    @property
    def actual_rate(self) -> float | None:
        return self.wins / self.n if self.n else None


@dataclass
class BacktestResult:
    n_games: int
    brier_score: float
    log_loss: float
    calibration: list[CalibrationBucket] = field(default_factory=list)


def _team_key(name: str) -> str | None:
    team = find_team_in_text(name)
    return team.abbreviation if team else None


def replay_games(
    games: list[ScheduledGame], elo: EloRatingSystem | None = None
) -> tuple[EloRatingSystem, list[tuple[float, int]]]:
    """Feed completed games through Elo in order, updating ratings as we go.

    Returns the (mutated) Elo system and a list of (pre-game home win
    probability, actual home win 0/1) pairs — the predictions are always
    made *before* that game's result is applied, so this can double as a
    walk-forward validation, not just a rating bootstrap.
    """
    elo = elo or EloRatingSystem()
    predictions = []

    for game in games:
        if not game.is_final or game.home_score is None or game.away_score is None:
            continue
        home_key = _team_key(game.home_team_name)
        away_key = _team_key(game.away_team_name)
        if home_key is None or away_key is None:
            continue
        if game.home_score == game.away_score:
            continue  # shouldn't happen for a Final MLB game; skip defensively

        predicted_home_prob = elo.win_probability(home_key, away_key)
        actual_home_win = 1 if game.home_score > game.away_score else 0
        predictions.append((predicted_home_prob, actual_home_win))

        elo.update_game(home_key, away_key, game.home_score, game.away_score)

    return elo, predictions


def _calibration_table(
    predictions: list[tuple[float, int]], bucket_width: float = 0.1
) -> list[CalibrationBucket]:
    buckets = []
    low = 0.0
    while low < 1.0:
        buckets.append(CalibrationBucket(low=low, high=low + bucket_width))
        low += bucket_width

    for prob, actual in predictions:
        idx = min(int(prob / bucket_width), len(buckets) - 1)
        buckets[idx].n += 1
        buckets[idx].wins += actual
    return buckets


def evaluate(predictions: list[tuple[float, int]]) -> BacktestResult:
    n = len(predictions)
    if n == 0:
        return BacktestResult(n_games=0, brier_score=float("nan"), log_loss=float("nan"))

    brier_sum = 0.0
    log_loss_sum = 0.0
    eps = 1e-12
    for prob, actual in predictions:
        brier_sum += (prob - actual) ** 2
        p = min(max(prob, eps), 1 - eps)
        log_loss_sum -= actual * math.log(p) + (1 - actual) * math.log(1 - p)

    return BacktestResult(
        n_games=n,
        brier_score=brier_sum / n,
        log_loss=log_loss_sum / n,
        calibration=_calibration_table(predictions),
    )


def run_backtest(
    games: list[ScheduledGame], elo: EloRatingSystem | None = None
) -> tuple[EloRatingSystem, BacktestResult]:
    elo, predictions = replay_games(games, elo)
    return elo, evaluate(predictions)
