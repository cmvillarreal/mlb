"""Tunable constants for the rating and edge-detection models."""

# --- Elo rating model ---
BASE_ELO = 1500.0
ELO_DIVISOR = 400.0          # standard logistic scale
K_FACTOR = 4.0                # conservative K for a 162-game season
HOME_ADVANTAGE = 24.0         # elo points added to the home team pre-game
MOV_CONST = 2.2               # margin-of-victory dampening constant
SEASON_REGRESSION = 1.0 / 3.0 # fraction each team's elo regresses to BASE_ELO between seasons

# --- Starting pitcher adjustment ---
LEAGUE_AVG_ERA = 4.30
PITCHER_ELO_PER_EARNED_RUN = 45.0  # elo points per 1.00 ERA better/worse than league average
PITCHER_MAX_ADJUSTMENT = 90.0      # clamp so one small-sample start can't dominate
PITCHER_FULL_CONFIDENCE_IP = 60.0  # innings pitched at which we trust the ERA fully

# --- Edge detection ---
MIN_EDGE_DEFAULT = 0.03    # minimum (model_prob - market_prob) to flag as a value bet
KELLY_FRACTION_CAP = 0.25  # cap suggested stake at this fraction of bankroll (quarter Kelly max)
KELLY_MULTIPLIER = 0.5     # apply half-Kelly by default to reduce variance

DEFAULT_RATINGS_PATH = "data/elo_ratings.json"

MLB_STATS_BASE_URL = "https://statsapi.mlb.com/api/v1"

# Powers polymarket.com/sports/mlb/games; the Gamma API's "mlb" tag only
# covers season-long futures, not individual games (see data/polymarket.py).
POLYMARKET_SPORTS_BASE_URL = "https://polymarket.com/api/sports"
POLYMARKET_MLB_SERIES_ID = 3
POLYMARKET_MLB_SPORT_SLUG = "mlb"
