"""Starting-pitcher quality adjustment.

Starting pitcher has an outsized effect on a single MLB game's outcome
relative to a team's overall roster strength, so we nudge the team's Elo
rating up or down for this game only, based on how the starter's ERA
compares to league average. The adjustment is shrunk toward zero for
pitchers with a small innings-pitched sample (early season, recent call-up)
so a couple of unlucky/lucky starts can't swing the model.
"""

from __future__ import annotations

from mlb_predictor import config


def pitcher_elo_adjustment(era: float | None, innings_pitched: float | None) -> float:
    """Elo points to add to a team's rating for this start.

    A better-than-average ERA (lower than league average) returns a
    positive adjustment; a worse-than-average ERA returns negative.
    """
    if era is None or innings_pitched is None or innings_pitched <= 0:
        return 0.0

    raw_adjustment = (config.LEAGUE_AVG_ERA - era) * config.PITCHER_ELO_PER_EARNED_RUN
    confidence = min(1.0, innings_pitched / config.PITCHER_FULL_CONFIDENCE_IP)
    adjustment = raw_adjustment * confidence

    cap = config.PITCHER_MAX_ADJUSTMENT
    return max(-cap, min(cap, adjustment))
