from mlb_predictor.backtest import evaluate, replay_games
from mlb_predictor.data.mlb_stats import ScheduledGame


def make_final_game(pk, home_name, away_name, home_score, away_score):
    return ScheduledGame(
        game_pk=pk,
        game_date=f"2025-04-{pk:02d}T23:00:00Z",
        status="Final",
        home_team_id=1,
        home_team_name=home_name,
        away_team_id=2,
        away_team_name=away_name,
        home_score=home_score,
        away_score=away_score,
    )


def test_replay_games_produces_one_prediction_per_final_game():
    games = [
        make_final_game(1, "New York Yankees", "Boston Red Sox", 5, 2),
        make_final_game(2, "New York Yankees", "Boston Red Sox", 3, 6),
    ]
    elo, predictions = replay_games(games)
    assert len(predictions) == 2
    # both games' predictions were probabilities in (0, 1)
    for prob, _ in predictions:
        assert 0.0 < prob < 1.0


def test_replay_games_skips_unresolved_games():
    scheduled = ScheduledGame(
        game_pk=3,
        game_date="2025-04-03T23:00:00Z",
        status="Scheduled",
        home_team_id=1,
        home_team_name="New York Yankees",
        away_team_id=2,
        away_team_name="Boston Red Sox",
    )
    _, predictions = replay_games([scheduled])
    assert predictions == []


def test_replay_games_skips_unrecognized_teams():
    game = make_final_game(4, "Some Minor League Team", "Another Team", 4, 1)
    _, predictions = replay_games([game])
    assert predictions == []


def test_evaluate_perfect_predictions_gives_zero_brier():
    result = evaluate([(1.0, 1), (0.0, 0)])
    assert result.brier_score == 0.0
    assert result.n_games == 2


def test_evaluate_empty_predictions():
    result = evaluate([])
    assert result.n_games == 0


def test_evaluate_calibration_buckets_cover_all_predictions():
    predictions = [(0.55, 1), (0.62, 0), (0.3, 0), (0.91, 1)]
    result = evaluate(predictions)
    assert sum(b.n for b in result.calibration) == len(predictions)
