"""Persistence for Elo ratings between CLI invocations."""

import json
import os

from mlb_predictor import config
from mlb_predictor.models.elo import EloRatingSystem
from mlb_predictor.teams import TEAMS


def load_elo(path: str = config.DEFAULT_RATINGS_PATH) -> EloRatingSystem:
    elo = EloRatingSystem()
    if os.path.exists(path):
        with open(path) as f:
            elo.load(json.load(f))
    else:
        elo.load({team.abbreviation: config.BASE_ELO for team in TEAMS})
    return elo


def save_elo(elo: EloRatingSystem, path: str = config.DEFAULT_RATINGS_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(elo.all_ratings(), f, indent=2, sort_keys=True)
