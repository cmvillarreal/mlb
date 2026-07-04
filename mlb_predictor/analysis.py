"""Compares model win probabilities against Polymarket-implied probabilities
to surface value bets, with Kelly-criterion stake sizing."""

from __future__ import annotations

from dataclasses import dataclass

from mlb_predictor import config
from mlb_predictor.data.polymarket import PolymarketMarket
from mlb_predictor.models.predictor import GamePrediction
from mlb_predictor.teams import Team


@dataclass
class EdgeResult:
    matchup: str
    side: str            # team nickname the model favors relative to market price
    model_prob: float
    market_prob: float
    edge: float           # model_prob - market_prob
    kelly_fraction: float
    suggested_stake: float


def kelly_fraction(model_prob: float, market_price: float) -> float:
    """Fraction of bankroll to stake per full Kelly, for a share that costs
    `market_price` and pays out $1 if it wins.

    Returns 0 when Kelly says there's no edge (fraction would be negative).
    """
    if not (0.0 < market_price < 1.0):
        return 0.0
    net_odds = (1.0 - market_price) / market_price  # profit per $1 staked, if it wins
    edge_numerator = model_prob * (net_odds + 1) - 1
    fraction = edge_numerator / net_odds
    return max(0.0, fraction)


def _edge_for_side(
    side_label: str,
    model_prob: float,
    market_prob: float,
    matchup: str,
    bankroll: float,
) -> EdgeResult:
    edge = model_prob - market_prob
    full_kelly = kelly_fraction(model_prob, market_prob)
    applied_kelly = min(full_kelly * config.KELLY_MULTIPLIER, config.KELLY_FRACTION_CAP)
    return EdgeResult(
        matchup=matchup,
        side=side_label,
        model_prob=model_prob,
        market_prob=market_prob,
        edge=edge,
        kelly_fraction=applied_kelly,
        suggested_stake=round(bankroll * applied_kelly, 2),
    )


def compute_edges(
    prediction: GamePrediction,
    market: PolymarketMarket,
    home_team: Team,
    away_team: Team,
    bankroll: float = 1000.0,
) -> list[EdgeResult]:
    """Compute the edge for both sides of a matched game/market pair.

    Only sides with a market price are returned (a market may only quote
    one side, e.g. a Yes/No market naming a single team).
    """
    matchup = f"{away_team.nickname} @ {home_team.nickname}"
    probs = market.team_probabilities()
    results = []

    if home_team in probs:
        results.append(
            _edge_for_side(
                home_team.nickname, prediction.home_win_prob, probs[home_team], matchup, bankroll
            )
        )
    if away_team in probs:
        results.append(
            _edge_for_side(
                away_team.nickname, prediction.away_win_prob, probs[away_team], matchup, bankroll
            )
        )
    return results


def filter_value_bets(
    edges: list[EdgeResult], min_edge: float = config.MIN_EDGE_DEFAULT
) -> list[EdgeResult]:
    value_bets = [e for e in edges if e.edge >= min_edge]
    return sorted(value_bets, key=lambda e: e.edge, reverse=True)
