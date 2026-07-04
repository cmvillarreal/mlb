# MLB Predictive Analytics for Polymarket

Predicts MLB game winners with an Elo-based rating model (adjusted for
starting pitcher quality), then compares those predictions against live
Polymarket MLB market prices to surface value bets — sides where the
model's win probability is meaningfully higher than what the market is
pricing in.

Data sources are both free and require no API key:

- **[MLB Stats API](https://statsapi.mlb.com)** — schedule, results, probable pitchers, pitcher stats.
- **[Polymarket Gamma API](https://gamma-api.polymarket.com)** — MLB market questions and outcome prices.

## How it works

1. **Elo ratings** (`mlb_predictor/models/elo.py`) — every team starts at
   1500. After each completed game, ratings update based on the margin of
   victory and how surprising the result was (an upset moves ratings more
   than a expected win), with a fixed home-field bump. Ratings regress a
   third of the way to the mean between seasons to account for roster
   turnover.
2. **Starting pitcher adjustment** (`mlb_predictor/models/pitcher.py`) — a
   team's effective rating for one game is nudged up or down based on how
   its probable starter's ERA compares to league average, shrunk toward
   zero for pitchers with limited innings (so a couple of early-season
   starts can't swing the model).
3. **Prediction** (`mlb_predictor/models/predictor.py`) — combines the two
   into a single home-team win probability via the standard Elo logistic
   formula.
4. **Market matching** (`mlb_predictor/matching.py`) — matches each
   scheduled game to its Polymarket market by team name, handling both
   market shapes seen for MLB (categorical "Team A vs. Team B" and binary
   "Will Team A beat Team B?").
5. **Edge detection** (`mlb_predictor/analysis.py`) — computes
   `model_probability - market_probability` for each side, and sizes a
   suggested stake with a half-Kelly criterion (capped) to keep variance in
   check.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

All commands are run as a module so relative imports work:

```bash
# Build Elo ratings from a season's completed games (run this first)
python -m mlb_predictor.cli bootstrap-elo --season 2025

# Win probabilities for today's (or any date's) games
python -m mlb_predictor.cli predict --date 2026-07-04

# Value bets vs. live Polymarket MLB markets
python -m mlb_predictor.cli market-edges --date 2026-07-04 --bankroll 1000 --min-edge 0.03

# Validate calibration against a past season (Brier score, log loss,
# predicted-vs-actual win-rate buckets)
python -m mlb_predictor.cli backtest --season 2025
```

Ratings persist to `data/elo_ratings.json` (30 teams seeded at 1500;
run `bootstrap-elo` to replace that with ratings learned from real
results before relying on `predict` or `market-edges`).

## Testing

```bash
python -m pytest
```

The test suite (`tests/`) covers the Elo math, pitcher adjustment,
matching, and edge/Kelly logic entirely against in-memory fixtures — it
does not hit either live API, so it runs offline.

## Limitations / notes

- **This was built in a sandboxed environment with no outbound network
  access to `statsapi.mlb.com` or `polymarket.com`**, so the live data
  clients (`mlb_predictor/data/mlb_stats.py`,
  `mlb_predictor/data/polymarket.py`) could not be exercised end-to-end
  against the real APIs here. Their request/response handling is written
  against each API's documented/observed schema and is covered by unit
  tests using representative fixture payloads, but you should do a live
  smoke test (`predict`/`market-edges` for today's slate) before trusting
  it for real decisions.
- The Elo model is a reasonable baseline, not a finished quant model — it
  doesn't yet account for bullpen quality, park factors, weather, travel/
  rest days, or lineup-level batter matchups. Treat `market-edges` output
  as a screening tool, not a guarantee: back it with your own judgment,
  and validate calibration with `backtest` before sizing real stakes.
- Polymarket MLB market coverage varies game to game; `market-edges` will
  simply skip games with no matching, open market.
- This is not financial advice, and betting/prediction markets carry real
  risk of loss — check the legal status of prediction markets in your
  jurisdiction before trading.
