"""Free-tier daily NBA spreads & player-prop closing-line logger (The Odds API).

Designed to run via GitHub Actions once per day before tip-off (2026-27 season)
while staying well within The Odds API's 500 free credits/month budget.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from nba_sgp.schemas.data_models import PropLineRecord

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
SPORT_KEY = "basketball_nba"
MARKETS = ("player_points", "player_assists")


def devig_two_way_multiplicative(over_decimal: float, under_decimal: float) -> float:
    """Return de-vigged Over probability from two-way decimal odds."""
    if over_decimal <= 1.0 or under_decimal <= 1.0:
        raise ValueError("Decimal odds must be > 1.0.")
    raw_over = 1.0 / over_decimal
    raw_under = 1.0 / under_decimal
    return raw_over / (raw_over + raw_under)


def parse_prop_event_payload(
    event_payload: dict[str, Any],
    snapshot_ts: datetime,
) -> list[PropLineRecord]:
    """Parse a single The Odds API event odds payload into validated PropLineRecords."""
    event_id = str(event_payload["id"])
    commence_time = datetime.fromisoformat(
        str(event_payload["commence_time"]).replace("Z", "+00:00")
    )
    records: list[PropLineRecord] = []

    for book in event_payload.get("bookmakers", []):
        book_key = str(book["key"])
        for market_obj in book.get("markets", []):
            market_key = str(market_obj["key"])
            if market_key not in MARKETS:
                continue

            grouped: dict[tuple[str, float], dict[str, float]] = {}
            for outcome in market_obj.get("outcomes", []):
                player_name = str(outcome.get("description", "")).strip()
                side = str(outcome.get("name", "")).strip().lower()
                point = outcome.get("point")
                price = outcome.get("price")
                if not player_name or point is None or price is None or side not in ("over", "under"):
                    continue
                grouped.setdefault((player_name, float(point)), {})[side] = float(price)

            for (player_name, line), sides in grouped.items():
                if "over" in sides and "under" in sides:
                    over_odds = sides["over"]
                    under_odds = sides["under"]
                    if over_odds > 1.0 and under_odds > 1.0:
                        records.append(
                            PropLineRecord(
                                event_id=event_id,
                                commence_time=commence_time,
                                player_name=player_name,
                                market=market_key,  # type: ignore[arg-type]
                                sportsbook=book_key,
                                line=line,
                                over_odds=over_odds,
                                under_odds=under_odds,
                                devig_over_prob=devig_two_way_multiplicative(over_odds, under_odds),
                                snapshot_ts=snapshot_ts,
                            )
                        )
    return records


def run_daily_odds_snapshot(
    api_key: str,
    output_dir: Path = Path("data/raw/odds"),
    max_events: int = 12,
) -> Path | None:
    """Fetch today's NBA events and log player_points + player_assists lines to Parquet."""
    snapshot_ts = datetime.now(UTC)
    events_resp = requests.get(
        f"{ODDS_API_BASE}/sports/{SPORT_KEY}/events",
        params={"apiKey": api_key},
        timeout=20,
    )
    events_resp.raise_for_status()
    events = events_resp.json()[:max_events]

    all_records: list[PropLineRecord] = []
    for ev in events:
        ev_id = ev["id"]
        odds_resp = requests.get(
            f"{ODDS_API_BASE}/sports/{SPORT_KEY}/events/{ev_id}/odds",
            params={
                "apiKey": api_key,
                "regions": "us",
                "markets": ",".join(MARKETS),
                "oddsFormat": "decimal",
            },
            timeout=20,
        )
        odds_resp.raise_for_status()
        all_records.extend(parse_prop_event_payload(odds_resp.json(), snapshot_ts))

    if not all_records:
        print("No NBA player prop lines returned for current slate.")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"prop_lines_{snapshot_ts.strftime('%Y-%m-%d_%H%M')}.parquet"
    df = pd.DataFrame([r.model_dump() for r in all_records])
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df)} prop line rows to {out_path}")
    return out_path


def main() -> None:
    api_key = os.getenv("THE_ODDS_API_KEY", "").strip()
    if not api_key:
        print("THE_ODDS_API_KEY is not set. Add it to .env or GitHub Secrets to log live odds.")
        return
    run_daily_odds_snapshot(api_key=api_key)


if __name__ == "__main__":
    main()
