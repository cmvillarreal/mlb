from mlb_predictor.analysis import compute_edges, filter_value_bets, kelly_fraction
from mlb_predictor.data.polymarket import MarketOutcome, PolymarketMarket
from mlb_predictor.models.predictor import GamePrediction
from mlb_predictor.teams import BY_ABBR


def test_kelly_fraction_zero_when_no_edge():
    # market price exactly matches model probability -> no edge -> 0 stake
    assert kelly_fraction(0.5, 0.5) == 0.0


def test_kelly_fraction_positive_when_model_more_confident():
    assert kelly_fraction(0.65, 0.50) > 0.0


def test_kelly_fraction_bounds():
    assert kelly_fraction(0.9, 0.0) == 0.0
    assert kelly_fraction(0.9, 1.0) == 0.0


def test_compute_edges_and_filter():
    home = BY_ABBR["NYY"]
    away = BY_ABBR["BOS"]
    prediction = GamePrediction(
        home_team="NYY",
        away_team="BOS",
        home_win_prob=0.65,
        away_win_prob=0.35,
        home_effective_elo=1550,
        away_effective_elo=1470,
    )
    market = PolymarketMarket(
        id="1",
        question="MLB: Yankees vs. Red Sox",
        slug="mlb-nyy-bos",
        end_date=None,
        closed=False,
        outcomes=[
            MarketOutcome(name="Yankees", price=0.55),  # model sees 10pp more value here
            MarketOutcome(name="Red Sox", price=0.45),
        ],
    )

    edges = compute_edges(prediction, market, home, away, bankroll=1000)
    assert len(edges) == 2

    yankees_edge = next(e for e in edges if e.side == "Yankees")
    assert abs(yankees_edge.edge - 0.10) < 1e-9
    assert yankees_edge.suggested_stake > 0

    value_bets = filter_value_bets(edges, min_edge=0.05)
    assert len(value_bets) == 1
    assert value_bets[0].side == "Yankees"


def test_filter_value_bets_excludes_small_edges():
    home = BY_ABBR["NYY"]
    away = BY_ABBR["BOS"]
    prediction = GamePrediction(
        home_team="NYY",
        away_team="BOS",
        home_win_prob=0.51,
        away_win_prob=0.49,
        home_effective_elo=1505,
        away_effective_elo=1495,
    )
    market = PolymarketMarket(
        id="1",
        question="MLB: Yankees vs. Red Sox",
        slug="mlb-nyy-bos",
        end_date=None,
        closed=False,
        outcomes=[MarketOutcome(name="Yankees", price=0.50), MarketOutcome(name="Red Sox", price=0.50)],
    )
    edges = compute_edges(prediction, market, home, away, bankroll=1000)
    assert filter_value_bets(edges, min_edge=0.03) == []
