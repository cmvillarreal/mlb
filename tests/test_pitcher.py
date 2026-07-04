from mlb_predictor import config
from mlb_predictor.models.pitcher import pitcher_elo_adjustment


def test_none_stats_give_no_adjustment():
    assert pitcher_elo_adjustment(None, None) == 0.0
    assert pitcher_elo_adjustment(3.0, None) == 0.0
    assert pitcher_elo_adjustment(None, 80) == 0.0


def test_zero_innings_gives_no_adjustment():
    assert pitcher_elo_adjustment(3.0, 0) == 0.0


def test_ace_with_full_sample_gets_positive_adjustment():
    adj = pitcher_elo_adjustment(2.50, config.PITCHER_FULL_CONFIDENCE_IP)
    assert adj > 0


def test_bad_pitcher_gets_negative_adjustment():
    adj = pitcher_elo_adjustment(6.00, config.PITCHER_FULL_CONFIDENCE_IP)
    assert adj < 0


def test_small_sample_shrinks_toward_zero():
    full_sample = pitcher_elo_adjustment(2.00, config.PITCHER_FULL_CONFIDENCE_IP)
    small_sample = pitcher_elo_adjustment(2.00, config.PITCHER_FULL_CONFIDENCE_IP / 10)
    assert 0 < small_sample < full_sample


def test_adjustment_is_clamped():
    extreme = pitcher_elo_adjustment(0.01, 500)
    assert extreme == config.PITCHER_MAX_ADJUSTMENT
