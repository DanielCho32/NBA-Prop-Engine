"""CLI entrypoint: Fit Stage D Lineup-Conditioned Copula (2025-26 Val) & evaluate on 2026-27 Test."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from nba_sgp.copula.sgp_copula import (
    LineupConditionedCopula,
    build_oos_pair_dataset,
    evaluate_copula_pairs,
)

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    processed_dir = Path("data/processed")
    preds_df = pd.read_parquet(processed_dir / "stage_c_predictions.parquet")

    val_df = preds_df[preds_df["season"] == "2025-26"].reset_index(drop=True)
    test_df = preds_df[preds_df["season"] == "2026-27"].reset_index(drop=True)

    logger.info("Building OOS pair datasets (Val 2025-26 & Test 2026-27)...")
    val_pairs = build_oos_pair_dataset(val_df, seed=42)
    test_pairs = build_oos_pair_dataset(test_df, seed=99)
    logger.info("Val pairs: %d | Test pairs: %d", len(val_pairs), len(test_pairs))

    copula = LineupConditionedCopula(alpha_ridge=500.0).fit(val_pairs)
    logger.info("Fitted Student-t Copula degrees of freedom nu = %.2f", copula.student_t_nu)

    artifacts_dir = processed_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(copula, artifacts_dir / "stage_d_copula.joblib")

    print("\n=== Learned Latent Residual Correlations by Pair Category (Fit on 2025-26 Val) ===")
    for cat, val in sorted(copula.category_means.items()):
        print(f"  {cat:<24} rho = {val:+.4f}")

    all_metrics = []
    for group_name, sub_df in (
        ("All Pairs", test_pairs),
        ("Same-Player Pts-Ast", test_pairs[test_pairs["category"] == "same_player_pts_ast"]),
        ("Teammate Pts-Pts", test_pairs[test_pairs["category"] == "same_team_pts_pts"]),
        ("Teammate Pts-Ast", test_pairs[test_pairs["category"] == "same_team_pts_ast"]),
    ):
        if sub_df.empty:
            continue
        res = evaluate_copula_pairs(sub_df, copula, split_name="Test (2026-27)", pair_group=group_name)
        all_metrics.extend(res)

    mlflow.set_experiment("stage_d_copula")
    for m in all_metrics:
        with mlflow.start_run(run_name=f"{m.model_name}_{m.pair_group}"):
            mlflow.log_params({"model": m.model_name, "pair_group": m.pair_group, "split": m.split})
            mlflow.log_metrics(
                {
                    "joint_brier": m.joint_brier,
                    "joint_logloss": m.joint_logloss,
                    "mean_pred_rho": m.mean_pred_rho,
                    "empirical_event_rho": m.empirical_event_rho,
                }
            )

    out_path = processed_dir / "stage_d_benchmarks.json"
    out_path.write_text(
        json.dumps(
            {
                "student_t_nu": round(copula.student_t_nu, 2),
                "category_rhos_val": {k: round(v, 4) for k, v in copula.category_means.items()},
                "test_metrics": [m.to_dict() for m in all_metrics],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Stage D: Out-of-Sample 2026-27 Joint SGP Evaluation (Lower Brier/LogLoss = Better) ===")
    print(
        f"{'Pair Group':<22} {'Model':<26} {'Pairs':>6} {'JointBrier':>11} {'JointLogLoss':>13} {'PredRho':>8} {'EmpRho':>8}"
    )
    print("-" * 100)
    for m in all_metrics:
        print(
            f"{m.pair_group:<22} {m.model_name:<26} {m.n_pairs:>6,} {m.joint_brier:>11.5f} "
            f"{m.joint_logloss:>13.5f} {m.mean_pred_rho:>+8.4f} {m.empirical_event_rho:>+8.4f}"
        )


if __name__ == "__main__":
    main()
