"""CLI entrypoint: Automated pre-tip paper-bet scanner using The Odds API (free tier).

Pulls tonight's NBA player_points & player_assists lines (default --max-events 6 to stay
well under The Odds API's 500 free credits/month budget), runs Stage B + Stage C, and logs
all +EV bets above --min-ev-pct into data/paper_trading/ledger.parquet.
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests
import torch
from dotenv import load_dotenv
from scipy.stats import nbinom

from nba_sgp.api.main import EngineState
from nba_sgp.evaluation.metrics import nb_params_from_mean_alpha
from nba_sgp.ingestion.odds_logger import (
    MARKETS,
    ODDS_API_BASE,
    SPORT_KEY,
    parse_prop_event_payload,
)
from nba_sgp.paper_trading.ledger import (
    DEFAULT_LEDGER_PATH,
    PaperBetRecord,
    append_paper_bets,
    compute_ev_pct,
    fractional_kelly_units,
)

# Map The Odds API full team names to NBA tricodes
TEAM_NAME_TO_TRICODE: dict[str, str] = {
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
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated pre-tip NBA prop paper-betting scanner")
    parser.add_argument("--max-events", type=int, default=6, help="Max games to query (2 credits/game; default: 6)")
    parser.add_argument("--min-ev-pct", type=float, default=3.0, help="Minimum +EV%% threshold to log (default: 3.0)")
    parser.add_argument("--book", type=str, default="draftkings", help="Preferred sportsbook key (default: draftkings)")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    load_dotenv()
    torch.set_num_threads(1)
    args = parse_args()

    api_key = os.getenv("THE_ODDS_API_KEY", "").strip()
    if not api_key:
        print(
            "THE_ODDS_API_KEY is not set. Add it to .env (free key at https://the-odds-api.com) "
            "or use the 1-Click Paper Bet Logger inside Streamlit (`make app`)."
        )
        return

    eng = EngineState(Path("data/processed"))
    snapshot_ts = datetime.now(UTC)

    ev_resp = requests.get(f"{ODDS_API_BASE}/sports/{SPORT_KEY}/events", params={"apiKey": api_key}, timeout=20)
    ev_resp.raise_for_status()
    events = ev_resp.json()[: args.max_events]
    logging.info("Scanning %d NBA events (~%d API credits)...", len(events), len(events) * len(MARKETS))

    new_bets: list[PaperBetRecord] = []
    for ev in events:
        home_tri = TEAM_NAME_TO_TRICODE.get(str(ev.get("home_team", "")))
        away_tri = TEAM_NAME_TO_TRICODE.get(str(ev.get("away_team", "")))
        if not home_tri or not away_tri:
            continue

        odds_resp = requests.get(
            f"{ODDS_API_BASE}/sports/{SPORT_KEY}/events/{ev['id']}/odds",
            params={
                "apiKey": api_key,
                "regions": "us",
                "markets": ",".join(MARKETS),
                "oddsFormat": "decimal",
            },
            timeout=20,
        )
        odds_resp.raise_for_status()
        prop_lines = parse_prop_event_payload(odds_resp.json(), snapshot_ts)
        if not prop_lines:
            continue

        # Prefer requested sportsbook (fallback to first available book per player/market)
        book_lines = [p for p in prop_lines if p.sportsbook == args.book] or prop_lines

        # Simulate matchup using each team's last-game active lineup
        h_ros = eng.get_team_roster(home_tri)
        a_ros = eng.get_team_roster(away_tri)
        inactive = set(h_ros.loc[~h_ros["played_last_game"], "player_id"].astype(int)) | set(
            a_ros.loc[~a_ros["played_last_game"], "player_id"].astype(int)
        )
        sim_h = eng.simulate_team(home_tri, away_tri, True, inactive)
        sim_a = eng.simulate_team(away_tri, home_tri, False, inactive)
        sim_all = {str(r["player_name"]).lower(): r for _, r in sim_h.iterrows()}
        sim_all.update({str(r["player_name"]).lower(): r for _, r in sim_a.iterrows()})

        game_dt = datetime.fromisoformat(str(ev["commence_time"]).replace("Z", "+00:00")).date()

        for pl in book_lines:
            prow = sim_all.get(pl.player_name.lower())
            if prow is None:
                continue
            stat = "pts" if pl.market == "player_points" else "ast"
            r_nb, p_nb = nb_params_from_mean_alpha(
                np.array([float(prow[f"mu_{stat}"])]), np.array([float(prow[f"alpha_{stat}"])])
            )
            p_over = float(np.clip(1.0 - nbinom.cdf(np.floor(pl.line), r_nb[0], p_nb[0]), 1e-4, 1.0 - 1e-4))
            p_under = 1.0 - p_over

            for side, mod_p, dec_odds, book_p in (
                ("over", p_over, pl.over_odds, pl.devig_over_prob),
                ("under", p_under, pl.under_odds, 1.0 - pl.devig_over_prob),
            ):
                ev_pct = compute_ev_pct(mod_p, dec_odds)
                if ev_pct >= args.min_ev_pct:
                    new_bets.append(
                        PaperBetRecord(
                            game_date=game_dt,
                            source="auto_odds_api",
                            bet_type="single",
                            sportsbook=pl.sportsbook,
                            player_a_id=int(prow["player_id"]),
                            player_a_name=str(prow["player_name"]),
                            team_a=str(prow["team_tricode"]),
                            stat_a=stat,
                            side_a=side,  # type: ignore[arg-type]
                            line_a=pl.line,
                            decimal_odds=dec_odds,
                            model_prob=round(mod_p, 4),
                            book_implied_prob=round(book_p, 4),
                            ev_pct=ev_pct,
                            kelly_stake_units=fractional_kelly_units(mod_p, dec_odds),
                        )
                    )

    added = append_paper_bets(new_bets, ledger_path=args.ledger)
    logging.info("Logged %d new +EV paper bets to %s", added, args.ledger)


if __name__ == "__main__":
    main()
