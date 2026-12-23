"""CLI entrypoint: Stage C 3-Tier MLflow Benchmark Ladder + Optical Gravity Ablation.

Trains on 2022-25, validates on 2025-26, tests strictly out-of-sample on 2026-27
using Stage B OOF predicted minutes for all evaluation and saves Stage C marginal
predictions for Stage D Copula fitting.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import torch

from nba_sgp.evaluation.metrics import DistributionalMetrics, evaluate_nb_predictions
from nba_sgp.features.empirical_bayes import TRAIN_SEASONS
from nba_sgp.models.baseline import Tier1RateBaseline, fit_nb_dispersion_mle
from nba_sgp.models.lgbm_model import LGBM_BASE_FEATURES, Tier2LightGBMModel
from nba_sgp.models.pytorch_structural import Tier3PyTorchStructuralModel

logger = logging.getLogger(__name__)


def _log_metrics_to_mlflow(m: DistributionalMetrics, experiment_name: str, run_name: str) -> None:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({"model": m.model_name, "target": m.target, "split": m.split})
        mlflow.log_metrics(
            {
                "mae": m.mae,
                "rmse": m.rmse,
                "crps": m.crps,
                "pinball_mean": m.pinball_mean,
                "p10_p90_coverage": m.p10_p90_coverage,
                "pit_ks_stat": m.pit_ks_stat,
            }
        )


def run_stage_c_ladder(processed_dir: Path = Path("data/processed")) -> list[DistributionalMetrics]:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    df = pd.read_parquet(processed_dir / "player_game_features.parquet")

    train_df = df[df["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val_df = df[df["season"] == "2025-26"].reset_index(drop=True)
    test_df = df[df["season"] == "2026-27"].reset_index(drop=True)

    artifacts_dir = processed_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: list[DistributionalMetrics] = []

    # ------------------------------------------------------------------
    # Tier 1: Empirical Bayes + Linear RAPM-style Rate Baseline
    # ------------------------------------------------------------------
    logger.info("Training Tier 1 (EB + Ridge Rate Baseline)...")
    t1_pts = Tier1RateBaseline(target="actual_pts").fit(train_df)
    t1_ast = Tier1RateBaseline(target="actual_ast").fit(train_df)

    for split_name, sdf in (("Val (2025-26)", val_df), ("Test (2026-27)", test_df)):
        for target, model, max_k in (("actual_pts", t1_pts, 80), ("actual_ast", t1_ast, 30)):
            mu, alpha = model.predict_nb(sdf)
            m = evaluate_nb_predictions(
                sdf[target].to_numpy(),
                mu,
                alpha,
                model_name="Tier1_EB_Ridge",
                target=target,
                split=split_name,
                max_k=max_k,
            )
            all_metrics.append(m)
            _log_metrics_to_mlflow(m, "stage_c_marginals", f"tier1_{target}_{split_name}")

    # ------------------------------------------------------------------
    # Tier 2: LightGBM Poisson + NB Dispersion (+ SHAP artifacts)
    # ------------------------------------------------------------------
    logger.info("Training Tier 2 (LightGBM Distributional)...")
    t2_pts = Tier2LightGBMModel(target="actual_pts").fit(train_df, val_df=val_df)
    t2_ast = Tier2LightGBMModel(target="actual_ast").fit(train_df, val_df=val_df)
    joblib.dump(t2_pts, artifacts_dir / "tier2_lgbm_pts.joblib")
    joblib.dump(t2_ast, artifacts_dir / "tier2_lgbm_ast.joblib")

    for split_name, sdf in (("Val (2025-26)", val_df), ("Test (2026-27)", test_df)):
        for target, model, max_k in (("actual_pts", t2_pts, 80), ("actual_ast", t2_ast, 30)):
            mu, alpha = model.predict_nb(sdf)
            m = evaluate_nb_predictions(
                sdf[target].to_numpy(),
                mu,
                alpha,
                model_name="Tier2_LightGBM",
                target=target,
                split=split_name,
                max_k=max_k,
            )
            all_metrics.append(m)
            _log_metrics_to_mlflow(m, "stage_c_marginals", f"tier2_{target}_{split_name}")

    # ------------------------------------------------------------------
    # Tier 3: Differentiable PyTorch Structural Equation (One Basketball)
    # ------------------------------------------------------------------
    logger.info("Training Tier 3 (Differentiable PyTorch Structural Equation)...")
    t3 = Tier3PyTorchStructuralModel(hidden_dim=32, lr=3e-3, epochs=25, batch_size=128).fit(
        train_df, val_df=val_df
    )
    torch.save(t3.net.state_dict(), artifacts_dir / "tier3_pytorch_structural.pt")
    joblib.dump(
        {"player_scaler": t3.player_scaler, "team_scaler": t3.team_scaler},
        artifacts_dir / "tier3_scalers.joblib",
    )

    # Calibrate ensemble NB dispersion via MLE specifically on prop-eligible rotation players
    # (pred_min_mean >= 20) in Val (2025-26) so low-minute 0-pt bench players do not inflate alpha_pts.
    t3_val = t3.predict_nb(val_df)
    t2_val_pts, _ = t2_pts.predict_nb(val_df)
    t2_val_ast, _ = t2_ast.predict_nb(val_df)
    ens_val_pts = 0.5 * (t3_val["mu_pts"] + t2_val_pts)
    ens_val_ast = 0.5 * (t3_val["mu_ast"] + t2_val_ast)
    rot_mask = (val_df["pred_min_mean"] >= 20.0).to_numpy()
    cal_alpha_pts = fit_nb_dispersion_mle(val_df["actual_pts"].to_numpy()[rot_mask], ens_val_pts[rot_mask])
    cal_alpha_ast = fit_nb_dispersion_mle(val_df["actual_ast"].to_numpy()[rot_mask], ens_val_ast[rot_mask])
    (artifacts_dir / "ensemble_calibration.json").write_text(
        json.dumps(
            {
                "ens_alpha_pts": round(cal_alpha_pts, 5),
                "ens_alpha_ast": round(cal_alpha_ast, 5),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Calibrated Ensemble NB dispersions on Val (2025-26): alpha_pts=%.4f, alpha_ast=%.4f",
        cal_alpha_pts,
        cal_alpha_ast,
    )

    stage_c_pred_frames: list[pd.DataFrame] = []
    for split_name, sdf in (("Val (2025-26)", val_df), ("Test (2026-27)", test_df)):
        t3_out = t3.predict_nb(sdf)
        t2_mu_pts, t2_alpha_pts = t2_pts.predict_nb(sdf)
        t2_mu_ast, t2_alpha_ast = t2_ast.predict_nb(sdf)

        for target, mu_key, alpha_key, max_k in (
            ("actual_pts", "mu_pts", "alpha_pts", 80),
            ("actual_ast", "mu_ast", "alpha_ast", 30),
        ):
            m = evaluate_nb_predictions(
                sdf[target].to_numpy(),
                t3_out[mu_key],
                t3_out[alpha_key],
                model_name="Tier3_PyTorch_Struct",
                target=target,
                split=split_name,
                max_k=max_k,
            )
            all_metrics.append(m)
            _log_metrics_to_mlflow(m, "stage_c_marginals", f"tier3_{target}_{split_name}")

        # Save out-of-sample Stage C marginals (Tier 2 + Tier 3 + calibrated ensemble)
        pred_frame = sdf[
            [
                "game_id",
                "season",
                "game_date",
                "player_id",
                "player_name",
                "team_id",
                "team_tricode",
                "opp_team_id",
                "actual_min",
                "actual_pts",
                "actual_ast",
                "pred_min_mean",
                "pred_min_std",
                "eb_min",
                "playmaking_load",
                "self_creation_idx",
                "shooting_luck_l5",
                "actual_pts_l5",
                "eb_xpts_l5",
            ]
        ].copy()
        pred_frame["t3_mu_pts"] = t3_out["mu_pts"]
        pred_frame["t3_alpha_pts"] = t3_out["alpha_pts"]
        pred_frame["t3_mu_ast"] = t3_out["mu_ast"]
        pred_frame["t3_alpha_ast"] = t3_out["alpha_ast"]
        pred_frame["t3_usage_share"] = t3_out["usage_share"]
        pred_frame["t2_mu_pts"] = t2_mu_pts
        pred_frame["t2_alpha_pts"] = t2_alpha_pts
        pred_frame["t2_mu_ast"] = t2_mu_ast
        pred_frame["t2_alpha_ast"] = t2_alpha_ast
        pred_frame["ens_mu_pts"] = 0.5 * (t3_out["mu_pts"] + t2_mu_pts)
        pred_frame["ens_alpha_pts"] = cal_alpha_pts
        pred_frame["ens_mu_ast"] = 0.5 * (t3_out["mu_ast"] + t2_mu_ast)
        pred_frame["ens_alpha_ast"] = cal_alpha_ast
        stage_c_pred_frames.append(pred_frame)

        for target, mu_col, a_col, max_k in (
            ("actual_pts", "ens_mu_pts", "ens_alpha_pts", 80),
            ("actual_ast", "ens_mu_ast", "ens_alpha_ast", 30),
        ):
            m = evaluate_nb_predictions(
                sdf[target].to_numpy(),
                pred_frame[mu_col].to_numpy(),
                pred_frame[a_col].to_numpy(),
                model_name="Tier3+2_Ensemble",
                target=target,
                split=split_name,
                max_k=max_k,
            )
            all_metrics.append(m)
            _log_metrics_to_mlflow(m, "stage_c_marginals", f"ens_{target}_{split_name}")

    # Persist Stage C OOS marginals for Stage D Copula
    preds_all = pd.concat(stage_c_pred_frames, ignore_index=True)
    preds_all.to_parquet(processed_dir / "stage_c_predictions.parquet", index=False)

    # ------------------------------------------------------------------
    # Dedicated Optical Gravity Ablation (Train: 2025-26 -> Test: 2026-27)
    # ------------------------------------------------------------------
    logger.info("Running Optical Gravity Ablation (Train 2025-26 -> Test 2026-27)...")
    ablation_train = val_df.copy()
    ablation_test = test_df.copy()
    # Use season-level GravityLeaders in 2025-26 train and strictly prior-season (2025-26) Gravity in 2026-27 test
    ablation_train["opt_gravity_feat"] = ablation_train["nba_gravity_overall"].fillna(0.0)
    ablation_test["opt_gravity_feat"] = ablation_test["prior_season_nba_gravity"].fillna(0.0)

    for label, feat_cols in (
        ("Ablation_ProxyOnly", LGBM_BASE_FEATURES),
        ("Ablation_Proxy+OptGravity", LGBM_BASE_FEATURES + ("opt_gravity_feat",)),
    ):
        for target, max_k in (("actual_pts", 80), ("actual_ast", 30)):
            mod = Tier2LightGBMModel(target=target, feature_cols=feat_cols, n_estimators=250).fit(
                ablation_train
            )
            mu, alpha = mod.predict_nb(ablation_test)
            m = evaluate_nb_predictions(
                ablation_test[target].to_numpy(),
                mu,
                alpha,
                model_name=label,
                target=target,
                split="Ablation Test (2026-27)",
                max_k=max_k,
            )
            all_metrics.append(m)
            _log_metrics_to_mlflow(m, "stage_c_gravity_ablation", f"{label}_{target}")

    # Save JSON benchmark table
    out_json = processed_dir / "stage_c_benchmarks.json"
    out_json.write_text(json.dumps([m.to_dict() for m in all_metrics], indent=2), encoding="utf-8")
    return all_metrics


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    metrics = run_stage_c_ladder()

    print("\n=== Stage C: 3-Tier MLflow Benchmark Ladder & Optical Gravity Ablation ===")
    print(
        f"{'Model':<26} {'Target':<11} {'Split':<23} {'MAE':>6} {'CRPS':>6} "
        f"{'Pinball':>8} {'P10-90':>7} {'PIT KS':>7}"
    )
    print("-" * 102)
    for m in metrics:
        print(
            f"{m.model_name:<26} {m.target:<11} {m.split:<23} {m.mae:>6.3f} {m.crps:>6.3f} "
            f"{m.pinball_mean:>8.3f} {m.p10_p90_coverage:>6.1%} {m.pit_ks_stat:>7.4f}"
        )


if __name__ == "__main__":
    main()
