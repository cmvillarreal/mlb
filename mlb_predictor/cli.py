"""Command-line entrypoint.

    python -m mlb_predictor.cli bootstrap-elo --season 2025
    python -m mlb_predictor.cli predict --date 2026-07-04
    python -m mlb_predictor.cli market-edges --date 2026-07-04 --bankroll 1000
    python -m mlb_predictor.cli backtest --season 2025
"""

from __future__ import annotations

import argparse
import sys
from datetime import date as date_cls

from mlb_predictor import config
from mlb_predictor.analysis import compute_edges, filter_value_bets
from mlb_predictor.backtest import replay_games, evaluate
from mlb_predictor.data.mlb_stats import MLBStatsClient
from mlb_predictor.data.polymarket import PolymarketClient
from mlb_predictor.matching import match_games_to_markets, team_for_game_side
from mlb_predictor.models.predictor import GamePredictor
from mlb_predictor.ratings_store import load_elo, save_elo


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def fmt_row(cells):
        return "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))

    lines = [fmt_row(headers), fmt_row(["-" * w for w in widths])]
    lines += [fmt_row(row) for row in rows]
    return "\n".join(lines)


def cmd_bootstrap_elo(args):
    client = MLBStatsClient()
    print(f"Fetching {args.season} regular-season schedule/results...", file=sys.stderr)
    games = client.get_season_games(args.season)
    elo, predictions = replay_games(games)
    save_elo(elo, args.ratings_path)
    print(f"Processed {len(predictions)} completed games.")
    print(f"Ratings written to {args.ratings_path}")


def _get_pitcher_stats(client: MLBStatsClient, pitcher, season: int):
    if pitcher is None:
        return None, None
    stats = client.get_pitcher_season_stats(pitcher.id, season)
    return stats.era, stats.innings_pitched


def cmd_predict(args):
    mlb = MLBStatsClient()
    elo = load_elo(args.ratings_path)
    predictor = GamePredictor(elo)

    games = mlb.get_schedule(args.date)
    if not games:
        print(f"No MLB games scheduled for {args.date}.")
        return

    rows = []
    for game in games:
        home_team = team_for_game_side(game, "home")
        away_team = team_for_game_side(game, "away")
        if home_team is None or away_team is None:
            continue

        season = int(args.date[:4])
        home_era, home_ip = _get_pitcher_stats(mlb, game.home_probable_pitcher, season)
        away_era, away_ip = _get_pitcher_stats(mlb, game.away_probable_pitcher, season)

        prediction = predictor.predict(
            home_team.abbreviation,
            away_team.abbreviation,
            home_pitcher_era=home_era,
            home_pitcher_ip=home_ip,
            away_pitcher_era=away_era,
            away_pitcher_ip=away_ip,
        )
        rows.append(
            [
                f"{away_team.nickname} @ {home_team.nickname}",
                f"{prediction.away_win_prob:.1%}",
                f"{prediction.home_win_prob:.1%}",
            ]
        )

    print(_format_table(["Matchup", "Away Win%", "Home Win%"], rows))


def cmd_market_edges(args):
    mlb = MLBStatsClient()
    poly = PolymarketClient()
    elo = load_elo(args.ratings_path)
    predictor = GamePredictor(elo)

    games = mlb.get_schedule(args.date)
    markets = poly.get_mlb_markets(args.date)
    matched = match_games_to_markets(games, markets)

    all_edges = []
    season = int(args.date[:4])
    for game, market in matched:
        if market is None:
            continue
        home_team = team_for_game_side(game, "home")
        away_team = team_for_game_side(game, "away")
        if home_team is None or away_team is None:
            continue

        home_era, home_ip = _get_pitcher_stats(mlb, game.home_probable_pitcher, season)
        away_era, away_ip = _get_pitcher_stats(mlb, game.away_probable_pitcher, season)

        prediction = predictor.predict(
            home_team.abbreviation,
            away_team.abbreviation,
            home_pitcher_era=home_era,
            home_pitcher_ip=home_ip,
            away_pitcher_era=away_era,
            away_pitcher_ip=away_ip,
        )
        all_edges.extend(compute_edges(prediction, market, home_team, away_team, args.bankroll))

    value_bets = filter_value_bets(all_edges, args.min_edge)
    if not value_bets:
        print("No value bets found at or above the minimum edge threshold.")
        return

    rows = [
        [
            e.matchup,
            e.side,
            f"{e.model_prob:.1%}",
            f"{e.market_prob:.1%}",
            f"+{e.edge:.1%}",
            f"${e.suggested_stake:.2f}",
        ]
        for e in value_bets
    ]
    print(
        _format_table(
            ["Matchup", "Bet", "Model%", "Market%", "Edge", "Stake"],
            rows,
        )
    )


def cmd_backtest(args):
    client = MLBStatsClient()
    print(f"Fetching {args.season} regular-season schedule/results...", file=sys.stderr)
    games = client.get_season_games(args.season)
    _, predictions = replay_games(games)
    result = evaluate(predictions)

    print(f"Games evaluated: {result.n_games}")
    print(f"Brier score:     {result.brier_score:.4f}  (lower is better; 0.25 = coin flip)")
    print(f"Log loss:        {result.log_loss:.4f}")
    print()
    rows = [
        [f"{b.low:.0%}-{b.high:.0%}", b.n, f"{b.actual_rate:.1%}" if b.actual_rate is not None else "n/a"]
        for b in result.calibration
    ]
    print(_format_table(["Predicted home win%", "Games", "Actual home win%"], rows))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlb_predictor", description=__doc__)
    parser.add_argument(
        "--ratings-path", default=config.DEFAULT_RATINGS_PATH, help="Path to Elo ratings JSON."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bootstrap = sub.add_parser("bootstrap-elo", help="Build Elo ratings from a season's results.")
    p_bootstrap.add_argument("--season", type=int, required=True)
    p_bootstrap.set_defaults(func=cmd_bootstrap_elo)

    p_predict = sub.add_parser("predict", help="Predict win probabilities for a date's games.")
    p_predict.add_argument("--date", default=date_cls.today().isoformat())
    p_predict.set_defaults(func=cmd_predict)

    p_edges = sub.add_parser("market-edges", help="Find value bets vs. Polymarket MLB markets.")
    p_edges.add_argument("--date", default=date_cls.today().isoformat())
    p_edges.add_argument("--bankroll", type=float, default=1000.0)
    p_edges.add_argument("--min-edge", type=float, default=config.MIN_EDGE_DEFAULT)
    p_edges.set_defaults(func=cmd_market_edges)

    p_backtest = sub.add_parser("backtest", help="Validate Elo calibration on a past season.")
    p_backtest.add_argument("--season", type=int, required=True)
    p_backtest.set_defaults(func=cmd_backtest)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
