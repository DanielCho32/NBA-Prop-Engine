"""Stage C Tier 2: LightGBM Distributional + Quantile Model with SHAP Waterfall support.

Trains Poisson-objective LightGBM on all Stage A custom factors + Stage B OOF minutes,
fits Negative Binomial dispersion alpha_eff on validation residuals, and provides exact
SHAP TreeExplainer attributions for the Stage D interactive Streamlit UI.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from nba_sgp.models.baseline import fit_nb_dispersion_mle

LGBM_BASE_FEATURES: tuple[str, ...] = (
    "eb_expected_pts",
    "eb_expected_ast",
    "pred_min_mean",
    "pred_min_std",
    "eb_min",
    "vacated_min_w",
    "eb_pts_36",
    "eb_fga_36",
    "eb_fg3a_36",
    "eb_fta_36",
    "eb_ast_36",
    "eb_pf_36",
    "eb_tov_36",
    "eb_fg2_pct",
    "eb_3p_pct",
    "eb_ft_pct",
    "eb_ts_pct",
    "shooting_luck_l5",
    "shooting_luck_l10",
    "spacing_gravity_proxy",
    "teammate_gravity_weighted",
    "self_creation_idx",
    "fg3_rate",
    "ft_draw_rate",
    "team_eb_pace",
    "opp_eb_pace",
    "matchup_pace_avg",
    "opp_eb_pts_allowed",
    "opp_eb_def_rtg",
    "opp_rim_deterrence",
    "playmaking_load",
    "teammate_cs_efg",
    "foul_trouble_exposure",
    "days_rest",
    "is_b2b",
    "is_3in4",
    "is_altitude",
    "is_home",
    "expected_margin",
    "blowout_risk",
    "prior_games_played",
)


class Tier2LightGBMModel:
    """LightGBM Poisson mean + NB dispersion (+ optional SHAP explanations) for Points or Assists."""

    def __init__(
        self,
        target: str = "actual_pts",
        feature_cols: tuple[str, ...] = LGBM_BASE_FEATURES,
        n_estimators: int = 350,
        learning_rate: float = 0.04,
        num_leaves: int = 31,
        random_state: int = 42,
    ) -> None:
        if target not in ("actual_pts", "actual_ast"):
            raise ValueError("target must be 'actual_pts' or 'actual_ast'")
        self.target = target
        self.feature_cols = list(feature_cols)
        self.model = lgb.LGBMRegressor(
            objective="poisson",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        )
        self.alpha_eff: float = 0.12

    def _prep_X(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        if "eb_expected_pts" not in work.columns:
            work["eb_expected_pts"] = (
                work["pred_min_mean"].astype(float) * work["eb_pts_36"].astype(float) / 36.0
            )
        if "eb_expected_ast" not in work.columns:
            work["eb_expected_ast"] = (
                work["pred_min_mean"].astype(float) * work["eb_ast_36"].astype(float) / 36.0
            )
        X = work[self.feature_cols].copy()
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        return X

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> Tier2LightGBMModel:
        X_tr = self._prep_X(train_df)
        y_tr = train_df[self.target].astype(float).to_numpy()

        if val_df is not None and not val_df.empty:
            X_va = self._prep_X(val_df)
            y_va = val_df[self.target].astype(float).to_numpy()
            self.model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            mu_cal = np.clip(self.model.predict(X_va), 0.05, 100.0)
            self.alpha_eff = fit_nb_dispersion_mle(y_va, mu_cal)
        else:
            self.model.fit(X_tr, y_tr)
            mu_tr = np.clip(self.model.predict(X_tr), 0.05, 100.0)
            self.alpha_eff = fit_nb_dispersion_mle(y_tr, mu_tr)
        return self

    def predict_nb(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = self._prep_X(df)
        mu = np.clip(self.model.predict(X), 0.05, 100.0)
        alpha = np.full(len(mu), self.alpha_eff, dtype=np.float64)
        return mu, alpha

    def explain_row(self, row_df: pd.DataFrame) -> dict[str, float]:
        """Compute exact TreeSHAP feature attributions via LightGBM's native pred_contrib."""
        X = self._prep_X(row_df.iloc[[0]])
        # LightGBM pred_contrib returns [shap_f1, ..., shap_fK, base_value]
        contribs = self.model.predict(X, pred_contrib=True)[0][:-1]
        return {col: float(v) for col, v in zip(self.feature_cols, contribs, strict=True)}
