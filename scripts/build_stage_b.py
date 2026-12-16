"""CLI entrypoint to run Stage B (240-min distributional allocator) and print split benchmarks."""

from __future__ import annotations

import logging
from pathlib import Path

from nba_sgp.minutes.allocator import run_stage_b_pipeline


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    _, metrics = run_stage_b_pipeline(processed_dir=Path("data/processed"))

    print("\n=== Stage B: Constrained 240-Minute Allocator Benchmarks ===")
    print(
        f"{'Split':<22} {'Rows':>7} {'MAE (B)':>8} {'MAE (EB)':>9} "
        f"{'InjMAE(B)':>10} {'InjMAE(EB)':>11} {'P10-90 Cov':>11} {'MaxSumErr':>10}"
    )
    print("-" * 96)
    for m in metrics:
        print(
            f"{m.split:<22} {m.n_rows:>7,} {m.mae_stage_b:>8.3f} {m.mae_eb_baseline:>9.3f} "
            f"{m.mae_injury_swap_stage_b:>10.3f} {m.mae_injury_swap_baseline:>11.3f} "
            f"{m.p10_p90_coverage:>10.1%} {m.max_team_sum_err:>10.2e}"
        )


if __name__ == "__main__":
    main()
