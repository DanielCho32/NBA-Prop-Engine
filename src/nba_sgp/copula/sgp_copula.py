"""Stage D: Lineup-Conditioned Gaussian vs. Student-t Copula for Correlated SGP Pricing.

Fits residual correlations on out-of-sample Stage C PIT uniforms (Val 2025-26) as a
structured function of:
- Pair category: same_team vs. opponent
- Stat pair type: (pts, pts), (pts, ast), (ast, ast)
- Shared-floor minute product & usage/playmaking role interaction

Evaluates Gaussian Copula vs. Student-t Copula vs. Independence (p_A * p_B) strictly
out-of-sample on 2026-27 teammate & cross-team 2-leg SGP events via Joint Brier Score
and Joint Log-Loss.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import multivariate_normal, nbinom, norm
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge

from nba_sgp.evaluation.metrics import nb_params_from_mean_alpha, nb_randomized_pit

PAIR_CATEGORIES = (
    "same_team_pts_pts",
    "same_team_pts_ast",
    "same_team_ast_ast",
    "same_player_pts_ast",
    "opp_pts_pts",
    "opp_pts_ast",
    "opp_ast_ast",
)


@dataclass(frozen=True)
class CopulaEvalMetrics:
    model_name: str
    split: str
    pair_group: str
    n_pairs: int
    joint_brier: float
    joint_logloss: float
    mean_pred_rho: float
    empirical_event_rho: float

    def to_dict(self) -> dict:
        return asdict(self)


def _pair_category(same_player: bool, same_team: bool, stat_a: str, stat_b: str) -> str:
    if same_player:
        return "same_player_pts_ast"
    s_pair = tuple(sorted((stat_a, stat_b)))
    if s_pair == ("pts", "pts"):
        suffix = "pts_pts"
    elif s_pair == ("ast", "ast"):
        suffix = "ast_ast"
    else:
        suffix = "pts_ast"
    prefix = "same_team" if same_team else "opp"
    return f"{prefix}_{suffix}"


def _encode_pair_features(
    category: str,
    min_prod_norm: float,
    role_prod: float,
) -> np.ndarray:
    one_hot = [1.0 if category == c else 0.0 for c in PAIR_CATEGORIES]
    # Include category-specific slopes on minute overlap and role product
    return np.array(
        one_hot
        + [min_prod_norm, role_prod]
        + [min_prod_norm if category == c else 0.0 for c in PAIR_CATEGORIES[:4]]
        + [role_prod if category == c else 0.0 for c in PAIR_CATEGORIES[:4]],
        dtype=np.float64,
    )


def build_oos_pair_dataset(
    stage_c_df: pd.DataFrame,
    min_eb_threshold: float = 20.0,
    max_players_per_team: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """Construct all rotation-player 2-leg SGP pairs from Stage C OOS predictions.

    Each row represents a 2-leg Over prop pair at each player's fair median line
    (threshold = floor(mu) + 0.5) so leg probabilities are realistic (~0.40-0.60).
    """
    df = stage_c_df[stage_c_df["pred_min_mean"] >= min_eb_threshold].copy()
    if df.empty:
        return pd.DataFrame()

    # Compute Czado randomized PIT uniforms and Gaussian latent scores
    u_pts = nb_randomized_pit(
        df["actual_pts"].to_numpy(dtype=np.int64),
        df["ens_mu_pts"].to_numpy(),
        df["ens_alpha_pts"].to_numpy(),
        seed=seed,
    )
    u_ast = nb_randomized_pit(
        df["actual_ast"].to_numpy(dtype=np.int64),
        df["ens_mu_ast"].to_numpy(),
        df["ens_alpha_ast"].to_numpy(),
        seed=seed + 1,
    )
    df["z_pts"] = norm.ppf(u_pts)
    df["z_ast"] = norm.ppf(u_ast)

    # Compute realistic Over lines (floor(mu) + 0.5) and exact NB Over probabilities
    r_p, p_p = nb_params_from_mean_alpha(df["ens_mu_pts"].to_numpy(), df["ens_alpha_pts"].to_numpy())
    r_a, p_a = nb_params_from_mean_alpha(df["ens_mu_ast"].to_numpy(), df["ens_alpha_ast"].to_numpy())

    df["line_pts"] = np.floor(df["ens_mu_pts"].to_numpy()) + 0.5
    df["line_ast"] = np.floor(df["ens_mu_ast"].to_numpy()) + 0.5
    df["p_over_pts"] = np.clip(1.0 - nbinom.cdf(np.floor(df["line_pts"]), r_p, p_p), 0.05, 0.95)
    df["p_over_ast"] = np.clip(1.0 - nbinom.cdf(np.floor(df["line_ast"]), r_a, p_a), 0.05, 0.95)
    df["hit_over_pts"] = (df["actual_pts"] > df["line_pts"]).astype(int)
    df["hit_over_ast"] = (df["actual_ast"] > df["line_ast"]).astype(int)

    rows: list[dict] = []
    for gid, gdf in df.groupby("game_id", sort=False):
        # Keep top rotation players per team (where SGP props actually exist!)
        top = (
            gdf.sort_values("pred_min_mean", ascending=False)
            .groupby("team_id", sort=False)
            .head(max_players_per_team)
            .reset_index(drop=True)
        )
        n = len(top)
        if n < 2:
            continue

        tids = top["team_id"].to_numpy()
        mins = top["pred_min_mean"].to_numpy()
        usg = top["t3_usage_share"].to_numpy()
        pm = top["playmaking_load"].to_numpy()
        z_pts_arr = top["z_pts"].to_numpy()
        z_ast_arr = top["z_ast"].to_numpy()
        p_pts_arr = top["p_over_pts"].to_numpy()
        p_ast_arr = top["p_over_ast"].to_numpy()
        h_pts_arr = top["hit_over_pts"].to_numpy()
        h_ast_arr = top["hit_over_ast"].to_numpy()

        # 1. Same-player Pts + Ast pairs
        for i in range(n):
            rows.append(
                {
                    "game_id": gid,
                    "category": "same_player_pts_ast",
                    "same_team": True,
                    "min_prod_norm": float((mins[i] * mins[i]) / (36.0 * 36.0)),
                    "role_prod": float(usg[i] * pm[i] * 10.0),
                    "z_a": float(z_pts_arr[i]),
                    "z_b": float(z_ast_arr[i]),
                    "p_a": float(p_pts_arr[i]),
                    "p_b": float(p_ast_arr[i]),
                    "hit_a": int(h_pts_arr[i]),
                    "hit_b": int(h_ast_arr[i]),
                }
            )

        # 2. Distinct player pairs (same-team and cross-team)
        for i in range(n):
            for j in range(i + 1, n):
                same_team = bool(tids[i] == tids[j])
                min_prod = float((mins[i] * mins[j]) / (36.0 * 36.0))
                role_pts_pts = float(usg[i] * usg[j] * 25.0)
                role_pts_ast = float(max(usg[i] * pm[j], usg[j] * pm[i]) * 10.0)
                role_ast_ast = float(pm[i] * pm[j] * 10.0)

                for stat_a, stat_b, za, zb, pa, pb, ha, hb, rprod in (
                    ("pts", "pts", z_pts_arr[i], z_pts_arr[j], p_pts_arr[i], p_pts_arr[j], h_pts_arr[i], h_pts_arr[j], role_pts_pts),
                    ("pts", "ast", z_pts_arr[i], z_ast_arr[j], p_pts_arr[i], p_ast_arr[j], h_pts_arr[i], h_ast_arr[j], role_pts_ast),
                    ("ast", "pts", z_ast_arr[i], z_pts_arr[j], p_ast_arr[i], p_pts_arr[j], h_ast_arr[i], h_pts_arr[j], role_pts_ast),
                    ("ast", "ast", z_ast_arr[i], z_ast_arr[j], p_ast_arr[i], p_ast_arr[j], h_ast_arr[i], h_ast_arr[j], role_ast_ast),
                ):
                    cat = _pair_category(False, same_team, stat_a, stat_b)
                    rows.append(
                        {
                            "game_id": gid,
                            "category": cat,
                            "same_team": same_team,
                            "min_prod_norm": min_prod,
                            "role_prod": rprod,
                            "z_a": float(za),
                            "z_b": float(zb),
                            "p_a": float(pa),
                            "p_b": float(pb),
                            "hit_a": int(ha),
                            "hit_b": int(hb),
                        }
                    )

    return pd.DataFrame(rows)


def gaussian_copula_joint_over_prob(p_a: float, p_b: float, rho: float) -> float:
    """Exact bivariate Gaussian Copula probability P(Over A, Over B) = P(Z_a > t_a, Z_b > t_b)."""
    rho_c = float(np.clip(rho, -0.95, 0.95))
    t_a = float(norm.ppf(1.0 - np.clip(p_a, 1e-6, 1.0 - 1e-6)))
    t_b = float(norm.ppf(1.0 - np.clip(p_b, 1e-6, 1.0 - 1e-6)))
    # By symmetry of bivariate normal: P(Z_a > t_a, Z_b > t_b) = P(Z_a <= -t_a, Z_b <= -t_b)
    prob = float(multivariate_normal.cdf([-t_a, -t_b], mean=[0.0, 0.0], cov=[[1.0, rho_c], [rho_c, 1.0]]))
    return float(np.clip(prob, 1e-6, min(p_a, p_b)))


def student_t_copula_joint_over_prob(
    p_a: float,
    p_b: float,
    rho: float,
    df_nu: float = 8.0,
    n_mc: int = 8000,
    seed: int = 42,
) -> float:
    """Bivariate Student-t Copula probability P(Over A, Over B) via quasi-reproducible MC."""
    rho_c = float(np.clip(rho, -0.95, 0.95))
    nu = max(float(df_nu), 2.5)
    t_a = float(student_t.ppf(1.0 - np.clip(p_a, 1e-6, 1.0 - 1e-6), df=nu))
    t_b = float(student_t.ppf(1.0 - np.clip(p_b, 1e-6, 1.0 - 1e-6), df=nu))

    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal(n_mc)
    z2 = rho_c * z1 + math.sqrt(max(1.0 - rho_c**2, 1e-8)) * rng.standard_normal(n_mc)
    chi2_draws = rng.chisquare(df=nu, size=n_mc)
    scale = np.sqrt(nu / chi2_draws)
    x1 = z1 * scale
    x2 = z2 * scale
    prob = float(np.mean((x1 > t_a) & (x2 > t_b)))
    return float(np.clip(prob, 1e-6, min(p_a, p_b)))


def _bivariate_t_copula_nll(z_a: np.ndarray, z_b: np.ndarray, rho: np.ndarray, nu: float) -> float:
    """Negative log-likelihood of bivariate Student-t copula density for estimating df nu."""
    u_a = np.clip(norm.cdf(z_a), 1e-5, 1.0 - 1e-5)
    u_b = np.clip(norm.cdf(z_b), 1e-5, 1.0 - 1e-5)
    x_a = student_t.ppf(u_a, df=nu)
    x_b = student_t.ppf(u_b, df=nu)
    r = np.clip(rho, -0.90, 0.90)
    one_m_r2 = np.maximum(1.0 - r**2, 1e-6)
    quad = (x_a**2 - 2.0 * r * x_a * x_b + x_b**2) / one_m_r2

    # Log copula density = log f_2t(x_a, x_b; r, nu) - log f_t(x_a; nu) - log f_t(x_b; nu)
    log_c = (
        gammaln((nu + 2.0) / 2.0)
        + gammaln(nu / 2.0)
        - 2.0 * gammaln((nu + 1.0) / 2.0)
        - 0.5 * np.log(one_m_r2)
        - ((nu + 2.0) / 2.0) * np.log1p(quad / nu)
        + ((nu + 1.0) / 2.0) * (np.log1p(x_a**2 / nu) + np.log1p(x_b**2 / nu))
    )
    return float(-np.mean(log_c))


class LineupConditionedCopula:
    """Predicts structured teammate/opponent latent correlation rho_hat + Student-t df nu."""

    def __init__(self, alpha_ridge: float = 500.0) -> None:
        self.rho_model = Ridge(alpha=alpha_ridge)
        self.student_t_nu: float = 12.0
        self.category_means: dict[str, float] = {}

    def _design_matrix(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return np.vstack(
            [
                _encode_pair_features(cat, mp, rp)
                for cat, mp, rp in zip(
                    pairs_df["category"],
                    pairs_df["min_prod_norm"],
                    pairs_df["role_prod"],
                    strict=True,
                )
            ]
        )

    def fit(self, val_pairs_df: pd.DataFrame) -> LineupConditionedCopula:
        X = self._design_matrix(val_pairs_df)
        # E[Z_a * Z_b] = rho for standard normal PIT scores!
        y_prod = (val_pairs_df["z_a"] * val_pairs_df["z_b"]).to_numpy(dtype=np.float64)
        self.rho_model.fit(X, y_prod)

        for cat, grp in val_pairs_df.groupby("category"):
            self.category_means[str(cat)] = float(
                np.clip(np.corrcoef(grp["z_a"], grp["z_b"])[0, 1], -0.8, 0.8)
            )

        # Fit Student-t degrees of freedom nu via MLE on a subsample (fast & stable)
        sub = val_pairs_df.sample(n=min(len(val_pairs_df), 15000), random_state=42)
        rho_sub = self.predict_rho_batch(sub)
        res = minimize_scalar(
            lambda nu: _bivariate_t_copula_nll(
                sub["z_a"].to_numpy(), sub["z_b"].to_numpy(), rho_sub, nu
            ),
            bounds=(3.0, 50.0),
            method="bounded",
        )
        self.student_t_nu = float(res.x)
        return self

    def predict_rho_batch(self, pairs_df: pd.DataFrame) -> np.ndarray:
        X = self._design_matrix(pairs_df)
        return np.clip(self.rho_model.predict(X), -0.60, 0.70)

    def predict_pair_rho(
        self,
        *,
        same_player: bool,
        same_team: bool,
        stat_a: str,
        stat_b: str,
        min_a: float,
        min_b: float,
        usage_a: float,
        usage_b: float,
        playmaking_a: float,
        playmaking_b: float,
    ) -> float:
        cat = _pair_category(same_player, same_team, stat_a, stat_b)
        min_prod = float((min_a * min_b) / (36.0 * 36.0))
        if same_player or (stat_a != stat_b):
            role_prod = float(max(usage_a * playmaking_b, usage_b * playmaking_a) * 10.0)
        elif stat_a == "pts":
            role_prod = float(usage_a * usage_b * 25.0)
        else:
            role_prod = float(playmaking_a * playmaking_b * 10.0)
        x = _encode_pair_features(cat, min_prod, role_prod)[None, :]
        return float(np.clip(self.rho_model.predict(x)[0], -0.60, 0.70))

    def price_2leg_sgp(
        self,
        *,
        p_a: float,
        p_b: float,
        rho: float,
        copula_type: str = "student_t",
    ) -> float:
        if copula_type == "gaussian":
            return gaussian_copula_joint_over_prob(p_a, p_b, rho)
        return student_t_copula_joint_over_prob(p_a, p_b, rho, df_nu=self.student_t_nu)


def evaluate_copula_pairs(
    test_pairs_df: pd.DataFrame,
    copula: LineupConditionedCopula,
    split_name: str = "Test (2026-27)",
    pair_group: str = "All Pairs",
) -> list[CopulaEvalMetrics]:
    """Compare Independence vs. Gaussian Copula vs. Student-t Copula on Joint Brier & Log-Loss."""
    sub = test_pairs_df.copy()
    if len(sub) > 12000:
        sub = sub.sample(n=12000, random_state=42).reset_index(drop=True)

    y_joint = (sub["hit_a"].to_numpy() * sub["hit_b"].to_numpy()).astype(np.float64)
    p_a = sub["p_a"].to_numpy(dtype=np.float64)
    p_b = sub["p_b"].to_numpy(dtype=np.float64)
    rho_hat = copula.predict_rho_batch(sub)

    emp_rho = float(np.corrcoef(sub["hit_a"].to_numpy(), sub["hit_b"].to_numpy())[0, 1])

    # 1. Independence baseline
    p_indep = np.clip(p_a * p_b, 1e-6, 1.0 - 1e-6)

    # 2. Gaussian Copula (exact bivariate normal CDF)
    p_gauss = np.array(
        [
            gaussian_copula_joint_over_prob(float(a), float(b), float(r))
            for a, b, r in zip(p_a, p_b, rho_hat, strict=True)
        ],
        dtype=np.float64,
    )

    # 3. Student-t Copula (vectorized shared-draw MC for fast & accurate evaluation)
    nu = max(copula.student_t_nu, 2.5)
    t_a = student_t.ppf(1.0 - np.clip(p_a, 1e-6, 1.0 - 1e-6), df=nu)[:, None]
    t_b = student_t.ppf(1.0 - np.clip(p_b, 1e-6, 1.0 - 1e-6), df=nu)[:, None]
    rng = np.random.default_rng(42)
    n_mc = 4000
    z1 = rng.standard_normal((1, n_mc))
    z2_ind = rng.standard_normal((1, n_mc))
    chi2 = rng.chisquare(df=nu, size=(1, n_mc))
    scale = np.sqrt(nu / chi2)

    p_stud = np.empty(len(sub), dtype=np.float64)
    chunk = 1000
    for start in range(0, len(sub), chunk):
        end = min(start + chunk, len(sub))
        r_c = rho_hat[start:end, None]
        x1 = z1 * scale
        x2 = (r_c * z1 + np.sqrt(np.maximum(1.0 - r_c**2, 1e-8)) * z2_ind) * scale
        probs = np.mean((x1 > t_a[start:end]) & (x2 > t_b[start:end]), axis=1)
        p_stud[start:end] = np.clip(probs, 1e-6, 1.0 - 1e-6)

    results: list[CopulaEvalMetrics] = []
    for name, pred_p, mean_r in (
        ("Independence_Baseline", p_indep, 0.0),
        ("Gaussian_Copula", p_gauss, float(np.mean(rho_hat))),
        (f"StudentT_Copula(nu={copula.student_t_nu:.1f})", p_stud, float(np.mean(rho_hat))),
    ):
        brier = float(np.mean((y_joint - pred_p) ** 2))
        ll = float(-np.mean(y_joint * np.log(pred_p) + (1.0 - y_joint) * np.log(1.0 - pred_p)))
        results.append(
            CopulaEvalMetrics(
                model_name=name,
                split=split_name,
                pair_group=pair_group,
                n_pairs=len(sub),
                joint_brier=round(brier, 5),
                joint_logloss=round(ll, 5),
                mean_pred_rho=round(mean_r, 4),
                empirical_event_rho=round(emp_rho, 4),
            )
        )
    return results
