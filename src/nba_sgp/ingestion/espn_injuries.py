"""Free public ESPN NBA injury feed fetcher and active-roster resolver.

Fixes both pre-tip injury blind spots (0 extra Odds API credits):
1. Same-day scratches: players who played last game but are listed 'Out' on ESPN today.
2. Returning players: players who missed last game for rest/illness but are NOT listed 'Out' today.
"""

from __future__ import annotations

import logging
import re
import unicodedata

import pandas as pd
import requests

logger = logging.getLogger(__name__)

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

ESPN_TEAM_TO_TRICODE: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def normalize_player_name(name: str) -> str:
    """Normalize player name (strip accents, punctuation, Jr./III) for cross-API matching."""
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()
    ascii_str = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", ascii_str)
    return re.sub(r"[^a-z0-9]+", " ", ascii_str).strip()


def fetch_espn_injuries(timeout: int = 15) -> dict[str, list[dict[str, str]]]:
    """Fetch public ESPN NBA injury report keyed by NBA 3-letter tricode (safe offline fallback)."""
    try:
        resp = requests.get(ESPN_INJURIES_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning("ESPN injuries fetch failed (%s); falling back to last-game heuristic.", exc)
        return {}

    by_team: dict[str, list[dict[str, str]]] = {}
    for team_obj in payload.get("injuries", []):
        tricode = ESPN_TEAM_TO_TRICODE.get(str(team_obj.get("displayName", "")).strip())
        if not tricode:
            continue
        entries: list[dict[str, str]] = []
        for inj in team_obj.get("injuries", []):
            athlete = inj.get("athlete") or {}
            name = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            status = str(inj.get("status") or "").strip()
            if not name or not status:
                continue

            details = inj.get("details") or {}
            side = str(details.get("side") or "").strip()
            inj_type = str(details.get("type") or "").strip()
            detail = str(details.get("detail") or "").strip()
            parts = [p for p in (side, inj_type, detail) if p and p.lower() != "not specified"]
            reason = " ".join(parts).strip()
            if not reason:
                reason = str(inj.get("shortComment") or status).strip()

            entries.append({"name": name, "status": status, "reason": reason})
        by_team[tricode] = entries
    return by_team


def resolve_inactive_player_ids(
    roster_df: pd.DataFrame,
    tricode: str,
    espn_injuries: dict[str, list[dict[str, str]]] | None,
    stale_absence_days: int = 14,
) -> set[int]:
    """Determine pre-tip inactive player IDs using live ESPN 'Out' status (with safe fallback).

    - When ESPN feed is available: marks a player inactive if ESPN lists them 'Out' OR
      if they haven't played in > stale_absence_days (long-term/G-League absence).
      Players who missed only last game for rest/illness and are NOT 'Out' on ESPN
      are treated as ACTIVE (returning tonight).
    - When ESPN feed is unavailable (empty dict / None): falls back to ~played_last_game.
    """
    if not espn_injuries:
        if "played_last_game" in roster_df.columns:
            return set(roster_df.loc[~roster_df["played_last_game"], "player_id"].astype(int))
        return set()

    team_inj = espn_injuries.get(tricode.upper(), [])
    out_names = {
        normalize_player_name(inj["name"])
        for inj in team_inj
        if inj["status"].strip().lower() == "out"
    }

    latest_dt = pd.to_datetime(roster_df["game_date"]).max()
    inactive: set[int] = set()
    for _, r in roster_df.iterrows():
        pid = int(r["player_id"])
        pname = normalize_player_name(str(r["player_name"]))
        days_since = int((latest_dt - pd.to_datetime(r["game_date"])).days)
        if pname in out_names or days_since > stale_absence_days:
            inactive.add(pid)
    return inactive
