"""Client for Polymarket's sports data API.

Individual MLB games are NOT covered by the Gamma API's "mlb" tag search
(gamma-api.polymarket.com) — that tag only covers season-long futures
(World Series champion, MVP, Cy Young, etc.). Confirmed by inspecting
live responses: `/events?tag_slug=mlb` returns exclusively futures, and
a keyword scan of live markets found zero individual games. Day-to-day
games instead live under a separate "series" (id 3, slug "mlb") and are
served by the same endpoint that powers polymarket.com/sports/mlb/games:
`polymarket.com/api/sports/league-events`. Each returned event bundles
several markets (moneyline, spread, totals, NRFI, extra innings, ...)
distinguished by a `sportsMarketType` field; we want the "moneyline" one.

Prices on a binary/categorical prediction market are already probabilities
in [0, 1] (a $1-payout share priced at $0.65 implies ~65% market-assessed
win probability), so no further conversion is needed once we've located
the right market and outcome.

Some fields are returned as JSON-encoded strings rather than native
arrays in places (an API quirk, not a bug in this client) — `_maybe_json`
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
    def __init__(self, base_url: str = config.POLYMARKET_SPORTS_BASE_URL, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        # This host serves the polymarket.com web app's own API and has been
        # observed to require a browser-like User-Agent/Referer; harmless to
        # send unconditionally.
        self._session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                ),
                "Referer": "https://polymarket.com/sports/mlb/games",
            }
        )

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

    def get_mlb_markets(self, date: str) -> list[PolymarketMarket]:
        """Fetch pre-game MLB moneyline markets scheduled for one date (YYYY-MM-DD).

        Games already underway or finished are excluded: this model only
        produces a pre-game win probability, so comparing it against a
        live, in-play price would be comparing two different things, not
        a real edge.
        """
        raw = self._get(
            "/league-events",
            params={
                "seriesId": config.POLYMARKET_MLB_SERIES_ID,
                "sportSlug": config.POLYMARKET_MLB_SPORT_SLUG,
            },
        )
        slugs = raw.get("sections", {}).get("expanded", {}).get(date, {}).get("events", [])
        events = raw.get("events", {})

        markets = []
        for slug in slugs:
            event = events.get(slug)
            if event is None or event.get("live") or event.get("ended"):
                continue
            moneyline = next(
                (m for m in event.get("markets", []) if m.get("sportsMarketType") == "moneyline"),
                None,
            )
            if moneyline is not None:
                markets.append(self.parse_market(moneyline))
        return markets
