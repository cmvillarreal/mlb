"""Combines team Elo ratings with starting-pitcher adjustments into a
single pre-game win probability for both teams."""

from __future__ import annotations

from dataclasses import dataclass

from mlb_predictor import config
from mlb_predictor.models.elo import EloRatingSystem
from mlb_predictor.models.pitcher import pitcher_elo_adjustment


@dataclass
class GamePrediction:
    home_team: str
    away_team: str
    home_win_prob: float
    away_win_prob: float
    home_effective_elo: float
    away_effective_elo: float


class GamePredictor:
    def __init__(self, elo: EloRatingSystem):
        self.elo = elo

    def predict(
        self,
        home_team: str,
        away_team: str,
        home_pitcher_era: float | None = None,
        home_pitcher_ip: float | None = None,
        away_pitcher_era: float | None = None,
        away_pitcher_ip: float | None = None,
    ) -> GamePrediction:
        home_rating = self.elo.get_rating(home_team) + config.HOME_ADVANTAGE
        away_rating = self.elo.get_rating(away_team)

        home_rating += pitcher_elo_adjustment(home_pitcher_era, home_pitcher_ip)
        away_rating += pitcher_elo_adjustment(away_pitcher_era, away_pitcher_ip)

        home_win_prob = EloRatingSystem.expected_score(home_rating, away_rating)

        return GamePrediction(
            home_team=home_team,
            away_team=away_team,
            home_win_prob=home_win_prob,
            away_win_prob=1.0 - home_win_prob,
            home_effective_elo=home_rating,
            away_effective_elo=away_rating,
        )
