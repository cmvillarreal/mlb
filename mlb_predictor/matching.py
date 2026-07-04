"""Reconciles MLB Stats API games with Polymarket markets."""

from __future__ import annotations

from mlb_predictor.data.mlb_stats import ScheduledGame
from mlb_predictor.data.polymarket import PolymarketMarket
from mlb_predictor.teams import Team, find_team_in_text, team_mentioned_in_text


def match_game_to_market(
    game: ScheduledGame, markets: list[PolymarketMarket]
) -> PolymarketMarket | None:
    """Find the Polymarket market (if any) that covers this game's matchup.

    A market "covers" the matchup if its question names both teams —
    true for both market shapes seen for MLB (categorical team-vs-team,
    and binary Yes/No naming one team against an implied opponent that
    still appears in the question text).
    """
    home_team = find_team_in_text(game.home_team_name)
    away_team = find_team_in_text(game.away_team_name)
    if home_team is None or away_team is None:
        return None

    for market in markets:
        if team_mentioned_in_text(home_team, market.question) and team_mentioned_in_text(
            away_team, market.question
        ):
            return market
    return None


def match_games_to_markets(
    games: list[ScheduledGame], markets: list[PolymarketMarket]
) -> list[tuple[ScheduledGame, PolymarketMarket | None]]:
    return [(game, match_game_to_market(game, markets)) for game in games]


def team_for_game_side(game: ScheduledGame, side: str) -> Team | None:
    name = game.home_team_name if side == "home" else game.away_team_name
    return find_team_in_text(name)
