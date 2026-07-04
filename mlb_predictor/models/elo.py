"""Elo rating system for MLB teams.

Methodology follows the shape of FiveThirtyEight's published sports Elo
approach (logistic expected-score function, margin-of-victory scaling,
a fixed home-field bump, and between-season regression to the mean) —
adapted here specifically for baseball's long, low-scoring season.
"""

from __future__ import annotations

import math

from mlb_predictor import config


class EloRatingSystem:
    def __init__(self, base_elo: float = config.BASE_ELO):
        self.base_elo = base_elo
        self._ratings: dict[str, float] = {}

    def get_rating(self, team: str) -> float:
        return self._ratings.get(team, self.base_elo)

    def set_rating(self, team: str, rating: float) -> None:
        self._ratings[team] = rating

    def all_ratings(self) -> dict[str, float]:
        return dict(self._ratings)

    def load(self, ratings: dict[str, float]) -> None:
        self._ratings = dict(ratings)

    @staticmethod
    def expected_score(rating_a: float, rating_b: float) -> float:
        """Probability team A beats team B, given the two (adjusted) ratings."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / config.ELO_DIVISOR))

    def win_probability(self, home_team: str, away_team: str) -> float:
        """Pre-adjustment win probability for the home team, including HFA."""
        home_rating = self.get_rating(home_team) + config.HOME_ADVANTAGE
        away_rating = self.get_rating(away_team)
        return self.expected_score(home_rating, away_rating)

    def update_game(
        self,
        home_team: str,
        away_team: str,
        home_runs: int,
        away_runs: int,
        k: float = config.K_FACTOR,
    ) -> tuple[float, float]:
        """Apply one final game result and return the (new_home, new_away) ratings.

        `home_runs`/`away_runs` are final scores; ties are not possible in MLB
        (extra innings resolve every game), so exactly one side wins.
        """
        if home_runs == away_runs:
            raise ValueError("MLB games cannot end in a tie")

        home_rating = self.get_rating(home_team)
        away_rating = self.get_rating(away_team)

        expected_home = self.expected_score(home_rating + config.HOME_ADVANTAGE, away_rating)
        run_diff = abs(home_runs - away_runs)
        home_won = home_runs > away_runs

        elo_diff = (home_rating + config.HOME_ADVANTAGE - away_rating) if home_won else (
            away_rating - (home_rating + config.HOME_ADVANTAGE)
        )
        mov_multiplier = math.log(run_diff + 1) * (
            config.MOV_CONST / (elo_diff * 0.001 + config.MOV_CONST)
        )

        actual_home = 1.0 if home_won else 0.0
        shift = k * mov_multiplier * (actual_home - expected_home)

        new_home = home_rating + shift
        new_away = away_rating - shift
        self.set_rating(home_team, new_home)
        self.set_rating(away_team, new_away)
        return new_home, new_away

    def regress_to_mean(self, fraction: float = config.SEASON_REGRESSION) -> None:
        """Pull every team's rating a fraction of the way back to base_elo.

        Call once between seasons so last year's extremes don't persist
        at full strength into a new year with roster turnover.
        """
        for team, rating in list(self._ratings.items()):
            self._ratings[team] = rating + (self.base_elo - rating) * fraction
