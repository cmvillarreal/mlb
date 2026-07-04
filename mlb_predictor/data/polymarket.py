"""Thin client for Polymarket's public Gamma API.

Gamma (https://gamma-api.polymarket.com) is Polymarket's read-only market
metadata API and needs no API key for the endpoints used here. Prices on
a binary/categorical prediction market are already probabilities in
[0, 1] (a $1-payout share priced at $0.65 implies ~65% market-assessed
win probability), so no further conversion is needed once we've located
the right market and outcome.

Some fields in the Gamma API are returned as JSON-encoded strings rather
than native arrays (an API quirk, not a bug in this client) — `_maybe_json`
below normalizes both shapes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import requests

from mlb_predictor import config
from mlb_predictor.teams import Team, find_team_in_text


def _maybe_json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    return value


@dataclass
class MarketOutcome:
    name: str
    price: float
    token_id: str | None = None


@dataclass
class PolymarketMarket:
    id: str
    question: str
    slug: str
    end_date: str | None
    closed: bool
    outcomes: list[MarketOutcome]

    def team_probabilities(self) -> dict[Team, float]:
        """Best-effort map of MLB Team -> market-implied win probability.

        Handles both market shapes seen for MLB on Polymarket:
          * categorical, one outcome per team ("Yankees" / "Red Sox")
          * binary Yes/No on a question naming one team ("Will the
            Yankees beat the Red Sox?"), where "Yes" maps to that team.
        """
        result: dict[Team, float] = {}
        question_team = find_team_in_text(self.question)

        for outcome in self.outcomes:
            team = find_team_in_text(outcome.name)
            if team is not None:
                result[team] = outcome.price
                continue
            if outcome.name.strip().lower() == "yes" and question_team is not None:
                result[question_team] = outcome.price

        return result


class PolymarketClient:
    def __init__(self, base_url: str = config.POLYMARKET_GAMMA_BASE_URL, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()

    def _get(self, path: str, params: dict | None = None):
        resp = self._session.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def parse_market(self, raw: dict) -> PolymarketMarket:
        names = _maybe_json(raw.get("outcomes", "[]")) or []
        prices = _maybe_json(raw.get("outcomePrices", "[]")) or []
        token_ids = _maybe_json(raw.get("clobTokenIds", "[]")) or []

        outcomes = []
        for i, name in enumerate(names):
            price = float(prices[i]) if i < len(prices) else 0.0
            token_id = token_ids[i] if i < len(token_ids) else None
            outcomes.append(MarketOutcome(name=name, price=price, token_id=token_id))

        return PolymarketMarket(
            id=str(raw.get("id", "")),
            question=raw.get("question", ""),
            slug=raw.get("slug", ""),
            end_date=raw.get("endDate"),
            closed=bool(raw.get("closed", False)),
            outcomes=outcomes,
        )

    def get_mlb_markets(self, closed: bool = False, limit: int = 200) -> list[PolymarketMarket]:
        """Fetch open MLB markets, paging through the Gamma API's `offset`.

        Polymarket tags MLB markets/events with the "mlb" tag slug; we also
        keep only markets whose question text resolves to a recognized
        MLB team, to filter out any unrelated results the tag search returns.
        """
        markets: list[PolymarketMarket] = []
        offset = 0
        page_size = 100
        while len(markets) < limit:
            raw_page = self._get(
                "/markets",
                params={
                    "tag": "mlb",
                    "closed": str(closed).lower(),
                    "limit": page_size,
                    "offset": offset,
                },
            )
            if not raw_page:
                break
            for raw in raw_page:
                market = self.parse_market(raw)
                if find_team_in_text(market.question) is not None:
                    markets.append(market)
            if len(raw_page) < page_size:
                break
            offset += page_size
        return markets[:limit]
