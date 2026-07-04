from mlb_predictor.data.mlb_stats import ScheduledGame
from mlb_predictor.data.polymarket import MarketOutcome, PolymarketMarket
from mlb_predictor.matching import match_game_to_market, match_games_to_markets, team_for_game_side
from mlb_predictor.teams import find_team_in_text


def make_game():
    return ScheduledGame(
        game_pk=1,
        game_date="2026-07-04T23:00:00Z",
        status="Scheduled",
        home_team_id=147,
        home_team_name="New York Yankees",
        away_team_id=111,
        away_team_name="Boston Red Sox",
    )


def test_team_for_game_side():
    game = make_game()
    assert team_for_game_side(game, "home").abbreviation == "NYY"
    assert team_for_game_side(game, "away").abbreviation == "BOS"


def test_match_categorical_market():
    game = make_game()
    market = PolymarketMarket(
        id="1",
        question="MLB: Yankees vs. Red Sox",
        slug="mlb-nyy-bos",
        end_date=None,
        closed=False,
        outcomes=[
            MarketOutcome(name="Yankees", price=0.62),
            MarketOutcome(name="Red Sox", price=0.38),
        ],
    )
    matched = match_game_to_market(game, [market])
    assert matched is market


def test_match_yes_no_market():
    game = make_game()
    market = PolymarketMarket(
        id="2",
        question="Will the Yankees beat the Red Sox on July 4?",
        slug="yankees-beat-red-sox",
        end_date=None,
        closed=False,
        outcomes=[MarketOutcome(name="Yes", price=0.6), MarketOutcome(name="No", price=0.4)],
    )
    matched = match_game_to_market(game, [market])
    assert matched is market
    probs = matched.team_probabilities()
    yankees = team_for_game_side(game, "home")
    assert probs[yankees] == 0.6


def test_no_match_returns_none():
    game = make_game()
    unrelated_market = PolymarketMarket(
        id="3",
        question="MLB: Dodgers vs. Giants",
        slug="mlb-lad-sf",
        end_date=None,
        closed=False,
        outcomes=[MarketOutcome(name="Dodgers", price=0.55), MarketOutcome(name="Giants", price=0.45)],
    )
    assert match_game_to_market(game, [unrelated_market]) is None


def test_match_games_to_markets_batch():
    game = make_game()
    market = PolymarketMarket(
        id="1",
        question="MLB: Yankees vs. Red Sox",
        slug="mlb-nyy-bos",
        end_date=None,
        closed=False,
        outcomes=[MarketOutcome(name="Yankees", price=0.62), MarketOutcome(name="Red Sox", price=0.38)],
    )
    results = match_games_to_markets([game], [market])
    assert results == [(game, market)]


# Regression tests for false positives observed against live Polymarket data:
# naive substring search matched short abbreviations inside unrelated words
# (e.g. "AZ" inside "Brazil", "MIN" inside "nomination"). These must all
# return None now that matching is whole-word/whole-phrase only.
NON_MLB_TEXTS = [
    "Will Brazil win the 2026 FIFA World Cup?",           # "az" inside "Brazil" (AZ = Diamondbacks)
    "Will Gavin Newsom win the 2028 Democratic presidential nomination?",  # "min" inside "nomination" (MIN = Twins)
    "Will Kylian Mbappe win the 2026 Ballon d'Or?",         # "bal" inside "Ballon" (BAL = Orioles)
    "Opensea FDV above $500M one day after launch?",        # "sea" inside "Opensea" (SEA = Mariners)
    "Will the Democratic Party control the House after the 2026 Midterm elections?",  # "hou" inside "House" (HOU = Astros)
    "Will the Democrats win the Texas governor race in 2026?",  # "tex" inside "Texas" (TEX = Rangers)
    "Will Colombia win the 2026 FIFA World Cup?",           # "col" inside "Colombia" (COL = Rockies)
    "Trump out as President before GTA VI?",                # bare "as" (former OAK alias, now removed)
]


def test_find_team_in_text_rejects_known_false_positives():
    for text in NON_MLB_TEXTS:
        assert find_team_in_text(text) is None, f"false positive on: {text!r}"
