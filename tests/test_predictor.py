from mlb_predictor.models.elo import EloRatingSystem
from mlb_predictor.models.predictor import GamePredictor


def make_predictor():
    elo = EloRatingSystem()
    elo.set_rating("HOME", 1500)
    elo.set_rating("AWAY", 1500)
    return GamePredictor(elo)


def test_probabilities_sum_to_one():
    prediction = make_predictor().predict("HOME", "AWAY")
    assert abs(prediction.home_win_prob + prediction.away_win_prob - 1.0) < 1e-9


def test_equal_teams_no_pitchers_favors_home():
    prediction = make_predictor().predict("HOME", "AWAY")
    assert prediction.home_win_prob > 0.5


def test_better_home_starter_increases_home_win_prob():
    predictor = make_predictor()
    baseline = predictor.predict("HOME", "AWAY")
    boosted = predictor.predict(
        "HOME", "AWAY", home_pitcher_era=2.00, home_pitcher_ip=120
    )
    assert boosted.home_win_prob > baseline.home_win_prob


def test_better_away_starter_decreases_home_win_prob():
    predictor = make_predictor()
    baseline = predictor.predict("HOME", "AWAY")
    countered = predictor.predict(
        "HOME", "AWAY", away_pitcher_era=2.00, away_pitcher_ip=120
    )
    assert countered.home_win_prob < baseline.home_win_prob
