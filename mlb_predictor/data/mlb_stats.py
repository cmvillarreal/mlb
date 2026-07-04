"""Thin client for the free, public MLB Stats API (statsapi.mlb.com).

No API key is required. This client only depends on `requests` and does
no caching of its own — callers (e.g. the CLI) decide how often to hit
the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import requests

from mlb_predictor import config


@dataclass
class ProbablePitcher:
    id: int
    full_name: str


@dataclass
class ScheduledGame:
    game_pk: int
    game_date: str
    status: str
    home_team_id: int
    home_team_name: str
    away_team_id: int
    away_team_name: str
    home_score: int | None = None
    away_score: int | None = None
    home_probable_pitcher: ProbablePitcher | None = None
    away_probable_pitcher: ProbablePitcher | None = None

    @property
    def is_final(self) -> bool:
        return self.status == "Final"


@dataclass
class PitcherSeasonStats:
    pitcher_id: int
    era: float | None
    innings_pitched: float | None


class MLBStatsClient:
    def __init__(self, base_url: str = config.MLB_STATS_BASE_URL, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()

    def _get(self, path: str, params: dict | None = None) -> dict:
        resp = self._session.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _parse_probable_pitcher(team_block: dict) -> ProbablePitcher | None:
        pitcher = team_block.get("probablePitcher")
        if not pitcher:
            return None
        return ProbablePitcher(id=pitcher["id"], full_name=pitcher.get("fullName", ""))

    def _parse_game(self, raw: dict) -> ScheduledGame:
        teams = raw["teams"]
        home, away = teams["home"], teams["away"]
        return ScheduledGame(
            game_pk=raw["gamePk"],
            game_date=raw.get("gameDate", ""),
            status=raw.get("status", {}).get("detailedState", ""),
            home_team_id=home["team"]["id"],
            home_team_name=home["team"]["name"],
            away_team_id=away["team"]["id"],
            away_team_name=away["team"]["name"],
            home_score=home.get("score"),
            away_score=away.get("score"),
            home_probable_pitcher=self._parse_probable_pitcher(home),
            away_probable_pitcher=self._parse_probable_pitcher(away),
        )

    def get_schedule(self, date: str) -> list[ScheduledGame]:
        """Fetch scheduled/completed games for one date (YYYY-MM-DD)."""
        raw = self._get(
            "/schedule",
            params={
                "sportId": 1,
                "date": date,
                "hydrate": "probablePitcher,linescore",
            },
        )
        games = []
        for date_block in raw.get("dates", []):
            for game in date_block.get("games", []):
                games.append(self._parse_game(game))
        return games

    def get_season_games(
        self, season: int, start_date: str | None = None, end_date: str | None = None
    ) -> list[ScheduledGame]:
        """Fetch every regular-season game for a season, in chronological order.

        Useful for bootstrapping Elo ratings or backtesting. Only games
        with `status == "Final"` have scores and should be used to update
        ratings.
        """
        params = {
            "sportId": 1,
            "season": season,
            "gameType": "R",
        }
        if start_date:
            params["startDate"] = start_date
        if end_date:
            params["endDate"] = end_date
        raw = self._get("/schedule", params=params)

        games = []
        for date_block in sorted(raw.get("dates", []), key=lambda d: d.get("date", "")):
            for game in date_block.get("games", []):
                games.append(self._parse_game(game))
        return games

    def get_pitcher_season_stats(self, pitcher_id: int, season: int) -> PitcherSeasonStats:
        raw = self._get(
            f"/people/{pitcher_id}/stats",
            params={"stats": "season", "group": "pitching", "season": season},
        )
        stats = raw.get("stats", [])
        splits = stats[0].get("splits", []) if stats else []
        if not splits:
            return PitcherSeasonStats(pitcher_id=pitcher_id, era=None, innings_pitched=None)

        stat = splits[0]["stat"]
        era = float(stat["era"]) if stat.get("era") not in (None, "-.--") else None
        ip = float(stat["inningsPitched"]) if stat.get("inningsPitched") is not None else None
        return PitcherSeasonStats(pitcher_id=pitcher_id, era=era, innings_pitched=ip)

    def get_teams(self) -> list[dict]:
        raw = self._get("/teams", params={"sportId": 1})
        return raw.get("teams", [])
