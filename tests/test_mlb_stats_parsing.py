from mlb_predictor.data.mlb_stats import MLBStatsClient


def make_raw_game():
    return {
        "gamePk": 999,
        "gameDate": "2026-07-04T23:10:00Z",
        "status": {"detailedState": "Final"},
        "teams": {
            "home": {
                "team": {"id": 147, "name": "New York Yankees"},
                "score": 6,
                "probablePitcher": {"id": 1, "fullName": "Home Ace"},
            },
            "away": {
                "team": {"id": 111, "name": "Boston Red Sox"},
                "score": 3,
                "probablePitcher": {"id": 2, "fullName": "Away Starter"},
            },
        },
    }


def test_parse_game_extracts_teams_scores_and_pitchers():
    client = MLBStatsClient()
    game = client._parse_game(make_raw_game())
    assert game.game_pk == 999
    assert game.is_final
    assert game.home_team_name == "New York Yankees"
    assert game.away_team_name == "Boston Red Sox"
    assert game.home_score == 6
    assert game.away_score == 3
    assert game.home_probable_pitcher.full_name == "Home Ace"
    assert game.away_probable_pitcher.full_name == "Away Starter"


def test_parse_game_handles_missing_probable_pitcher():
    raw = make_raw_game()
    del raw["teams"]["home"]["probablePitcher"]
    client = MLBStatsClient()
    game = client._parse_game(raw)
    assert game.home_probable_pitcher is None
