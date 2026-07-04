from mlb_predictor.models.elo import EloRatingSystem


def test_expected_score_symmetric():
    assert EloRatingSystem.expected_score(1500, 1500) == 0.5
    p = EloRatingSystem.expected_score(1600, 1500)
    q = EloRatingSystem.expected_score(1500, 1600)
    assert abs(p + q - 1.0) < 1e-9
    assert p > 0.5


def test_stronger_team_favored():
    elo = EloRatingSystem()
    elo.set_rating("STRONG", 1650)
    elo.set_rating("WEAK", 1400)
    assert elo.win_probability("STRONG", "WEAK") > 0.5
    assert elo.win_probability("WEAK", "STRONG") < 0.5


def test_home_advantage_matters_between_equal_teams():
    elo = EloRatingSystem()
    elo.set_rating("A", 1500)
    elo.set_rating("B", 1500)
    assert elo.win_probability("A", "B") > 0.5


def test_update_game_moves_winner_up_and_loser_down():
    elo = EloRatingSystem()
    elo.set_rating("HOME", 1500)
    elo.set_rating("AWAY", 1500)
    new_home, new_away = elo.update_game("HOME", "AWAY", home_runs=5, away_runs=2)
    assert new_home > 1500
    assert new_away < 1500
    # zero-sum: the rating gained by the winner equals the rating lost by the loser
    assert abs((new_home - 1500) - (1500 - new_away)) < 1e-9


def test_update_game_rejects_ties():
    elo = EloRatingSystem()
    try:
        elo.update_game("A", "B", home_runs=3, away_runs=3)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_upset_moves_rating_more_than_expected_win():
    elo_upset = EloRatingSystem()
    elo_upset.set_rating("UNDERDOG", 1400)
    elo_upset.set_rating("FAVORITE", 1650)
    new_underdog, _ = elo_upset.update_game("UNDERDOG", "FAVORITE", home_runs=4, away_runs=3)

    elo_expected = EloRatingSystem()
    elo_expected.set_rating("UNDERDOG", 1400)
    elo_expected.set_rating("FAVORITE", 1650)
    new_favorite, _ = elo_expected.update_game("FAVORITE", "UNDERDOG", home_runs=4, away_runs=3)

    # the underdog winning at home should gain more rating than the favorite
    # would for the same margin win at home
    assert (new_underdog - 1400) > (new_favorite - 1650)


def test_regress_to_mean_pulls_toward_base():
    elo = EloRatingSystem()
    elo.set_rating("A", 1700)
    elo.regress_to_mean(fraction=1 / 3)
    assert 1500 < elo.get_rating("A") < 1700
