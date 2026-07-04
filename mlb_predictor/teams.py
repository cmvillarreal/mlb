"""Canonical MLB team reference data.

Used to reconcile team identities between the MLB Stats API (which keys
games by numeric team id) and Polymarket market text (free-form English
in market questions/outcome names).
"""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Team:
    id: int              # MLB Stats API team id
    abbreviation: str
    name: str             # full club name, e.g. "Los Angeles Dodgers"
    nickname: str         # e.g. "Dodgers"
    aliases: tuple = field(default_factory=tuple)


TEAMS = [
    Team(108, "LAA", "Los Angeles Angels", "Angels", ("Anaheim Angels", "LA Angels")),
    Team(109, "AZ", "Arizona Diamondbacks", "Diamondbacks", ("D-backs", "Dbacks")),
    Team(110, "BAL", "Baltimore Orioles", "Orioles", ()),
    Team(111, "BOS", "Boston Red Sox", "Red Sox", ()),
    Team(112, "CHC", "Chicago Cubs", "Cubs", ()),
    Team(113, "CIN", "Cincinnati Reds", "Reds", ()),
    Team(114, "CLE", "Cleveland Guardians", "Guardians", ("Indians",)),
    Team(115, "COL", "Colorado Rockies", "Rockies", ()),
    Team(116, "DET", "Detroit Tigers", "Tigers", ()),
    Team(117, "HOU", "Houston Astros", "Astros", ()),
    Team(118, "KC", "Kansas City Royals", "Royals", ()),
    Team(119, "LAD", "Los Angeles Dodgers", "Dodgers", ("LA Dodgers",)),
    Team(120, "WSH", "Washington Nationals", "Nationals", ("Nats",)),
    Team(121, "NYM", "New York Mets", "Mets", ()),
    Team(133, "OAK", "Athletics", "Athletics", ("Oakland Athletics", "A's")),
    Team(134, "PIT", "Pittsburgh Pirates", "Pirates", ()),
    Team(135, "SD", "San Diego Padres", "Padres", ()),
    Team(136, "SEA", "Seattle Mariners", "Mariners", ()),
    Team(137, "SF", "San Francisco Giants", "Giants", ("SF Giants",)),
    Team(138, "STL", "St. Louis Cardinals", "Cardinals", ("St Louis Cardinals",)),
    Team(139, "TB", "Tampa Bay Rays", "Rays", ()),
    Team(140, "TEX", "Texas Rangers", "Rangers", ()),
    Team(141, "TOR", "Toronto Blue Jays", "Blue Jays", ()),
    Team(142, "MIN", "Minnesota Twins", "Twins", ()),
    Team(143, "PHI", "Philadelphia Phillies", "Phillies", ()),
    Team(144, "ATL", "Atlanta Braves", "Braves", ()),
    Team(145, "CWS", "Chicago White Sox", "White Sox", ("Chicago White Sox",)),
    Team(146, "MIA", "Miami Marlins", "Marlins", ()),
    Team(147, "NYY", "New York Yankees", "Yankees", ()),
    Team(158, "MIL", "Milwaukee Brewers", "Brewers", ()),
]

BY_ID = {t.id: t for t in TEAMS}
BY_ABBR = {t.abbreviation: t for t in TEAMS}


def _all_names(team: Team):
    yield team.name
    yield team.nickname
    yield team.abbreviation
    yield from team.aliases


def _word_boundary_pattern(candidate: str) -> re.Pattern:
    # \b requires a transition between a word char and a non-word char, so
    # short abbreviations like "MIN" or "AZ" won't match mid-word substrings
    # (e.g. "no-MIN-ation", "Br-AZ-il") the way plain substring search would.
    return re.compile(r"\b" + re.escape(candidate) + r"\b", re.IGNORECASE)


def team_mentioned_in_text(team: Team, text: str) -> bool:
    """Whether any of `team`'s name forms appears in `text` as a whole word/phrase."""
    if not text:
        return False
    return any(_word_boundary_pattern(candidate).search(text) for candidate in _all_names(team))


def find_team_in_text(text: str):
    """Return the Team whose name/nickname/alias appears earliest in `text`.

    Picking the earliest match (rather than e.g. the longest) matters for
    questions like "Will the Yankees beat the Red Sox?" — both teams are
    named, and the subject of the sentence (the team "Yes" resolves for)
    is whichever is mentioned first. Ties at the same position favor the
    longer name so a full name beats an abbreviation that happens to be
    a substring of it. Matching is whole-word/whole-phrase only, so short
    abbreviations ("MIN", "AZ", "SEA", ...) don't fire on unrelated text
    that merely contains those letters mid-word.
    """
    if not text:
        return None
    best = None
    best_pos = None
    best_len = 0
    for team in TEAMS:
        for candidate in _all_names(team):
            match = _word_boundary_pattern(candidate).search(text)
            if match is None:
                continue
            pos = match.start()
            if best_pos is None or pos < best_pos or (pos == best_pos and len(candidate) > best_len):
                best = team
                best_pos = pos
                best_len = len(candidate)
    return best
