import json

from mlb_predictor.data.polymarket import PolymarketClient
from mlb_predictor.teams import BY_ABBR


def test_parse_market_handles_json_string_fields():
    raw = {
        "id": "123",
        "question": "MLB: Dodgers vs. Giants",
        "slug": "mlb-lad-sf-2026-07-04",
        "endDate": "2026-07-05T02:00:00Z",
        "closed": False,
        "outcomes": json.dumps(["Dodgers", "Giants"]),
        "outcomePrices": json.dumps(["0.7123", "0.2877"]),
        "clobTokenIds": json.dumps(["tok-lad", "tok-sf"]),
    }
    market = PolymarketClient().parse_market(raw)
    assert market.question == "MLB: Dodgers vs. Giants"
    assert len(market.outcomes) == 2
    assert market.outcomes[0].name == "Dodgers"
    assert abs(market.outcomes[0].price - 0.7123) < 1e-9
    assert market.outcomes[0].token_id == "tok-lad"


def test_parse_market_handles_native_list_fields():
    raw = {
        "id": "456",
        "question": "Will the Braves beat the Mets?",
        "slug": "braves-mets",
        "endDate": None,
        "closed": False,
        "outcomes": ["Yes", "No"],
        "outcomePrices": [0.44, 0.56],
        "clobTokenIds": ["tok-yes", "tok-no"],
    }
    market = PolymarketClient().parse_market(raw)
    assert market.outcomes[0].price == 0.44


def test_team_probabilities_categorical_market():
    raw = {
        "id": "1",
        "question": "MLB: Dodgers vs. Giants",
        "slug": "s",
        "endDate": None,
        "closed": False,
        "outcomes": ["Dodgers", "Giants"],
        "outcomePrices": [0.71, 0.29],
        "clobTokenIds": ["a", "b"],
    }
    market = PolymarketClient().parse_market(raw)
    probs = market.team_probabilities()
    assert probs[BY_ABBR["LAD"]] == 0.71
    assert probs[BY_ABBR["SF"]] == 0.29


def test_team_probabilities_yes_no_market():
    raw = {
        "id": "2",
        "question": "Will the Braves beat the Mets on July 4?",
        "slug": "s",
        "endDate": None,
        "closed": False,
        "outcomes": ["Yes", "No"],
        "outcomePrices": [0.44, 0.56],
        "clobTokenIds": ["a", "b"],
    }
    market = PolymarketClient().parse_market(raw)
    probs = market.team_probabilities()
    assert probs[BY_ABBR["ATL"]] == 0.44
    assert BY_ABBR["NYM"] not in probs


def _moneyline_market(slug, home, away, home_price, away_price):
    return {
        "id": slug,
        "question": f"{away} vs. {home}",
        "slug": slug,
        "endDate": None,
        "closed": False,
        "outcomes": [home, away],
        "outcomePrices": [str(home_price), str(away_price)],
        "clobTokenIds": ["tok-home", "tok-away"],
        "sportsMarketType": "moneyline",
    }


def _spread_market(slug):
    return {
        "id": slug + "-spread",
        "question": "Spread market",
        "slug": slug + "-spread",
        "outcomes": ["A", "B"],
        "outcomePrices": ["0.5", "0.5"],
        "sportsMarketType": "spreads",
    }


def test_get_mlb_markets_uses_league_events_endpoint(monkeypatch):
    # Mirrors the real polymarket.com/api/sports/league-events response shape:
    # pregame game -> included; live/ended game -> excluded; a game with no
    # moneyline market (only spreads/totals) -> skipped.
    raw_response = {
        "sections": {
            "expanded": {
                "2026-07-04": {
                    "events": ["mlb-det-tex-2026-07-04", "mlb-nyy-bos-2026-07-04", "mlb-lad-sf-2026-07-04"]
                }
            }
        },
        "events": {
            "mlb-det-tex-2026-07-04": {
                "live": False,
                "ended": False,
                "markets": [
                    _moneyline_market("mlb-det-tex-2026-07-04", "Texas Rangers", "Detroit Tigers", 0.6, 0.4),
                    _spread_market("mlb-det-tex-2026-07-04"),
                ],
            },
            "mlb-nyy-bos-2026-07-04": {
                "live": True,
                "ended": False,
                "markets": [
                    _moneyline_market("mlb-nyy-bos-2026-07-04", "New York Yankees", "Boston Red Sox", 0.91, 0.09),
                ],
            },
            "mlb-lad-sf-2026-07-04": {
                "live": False,
                "ended": False,
                "markets": [_spread_market("mlb-lad-sf-2026-07-04")],
            },
        },
    }

    def fake_get(self, path, params=None):
        assert path == "/league-events"
        return raw_response

    monkeypatch.setattr(PolymarketClient, "_get", fake_get)

    client = PolymarketClient()
    markets = client.get_mlb_markets("2026-07-04")

    assert len(markets) == 1
    assert markets[0].question == "Detroit Tigers vs. Texas Rangers"
    probs = markets[0].team_probabilities()
    assert probs[BY_ABBR["TEX"]] == 0.6
    assert probs[BY_ABBR["DET"]] == 0.4
