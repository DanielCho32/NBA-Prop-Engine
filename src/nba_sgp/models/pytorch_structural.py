"""Stage C Tier 3: Differentiable PyTorch Structural Equation (Points + Assists, NB NLL).

Directly embeds the 'One Basketball' possession & playmaking conservation laws into a
custom PyTorch module operating over entire team rosters per game:

    usage_share_i  = (M_i * exp(u_i)) / sum_{k in Active} (M_k * exp(u_k))     [sums to 1]
    mu_pts_i       = TeamPoss_g * usage_share_i * PPP_i(Skill_i, Gravity_-i, Def_opp)

    ast_share_i    = (M_i * exp(a_i)) / sum_{k in Active} (M_k * exp(a_k))     [sums to 1]
    mu_ast_i       = TeamAstPool_g * ast_share_i * Conv_i(Playmaking_i, TeammateShoot_-i, Def_opp)

Trained end-to-end with Negative Binomial NLL on actual minutes so the structural equation
learns true on-court basketball mechanics, then evaluated strictly using Stage B OOF
predicted minutes (pred_min_mean, pred_min_std) with minutes variance propagated into alpha_eff.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from nba_sgp.evaluation.metrics import propagate_minutes_variance_to_nb_alpha

logger = logging.getLogger(__name__)

MAX_ROSTER_SIZE = 15

PLAYER_STRUCT_FEATURES: tuple[str, ...] = (
    "eb_pts_36",
    "eb_fga_36",
    "eb_fg3a_36",
    "eb_fta_36",
    "eb_ast_36",
    "eb_tov_36",
    "eb_fg2_pct",
    "eb_3p_pct",
    "eb_ft_pct",
    "eb_ts_pct",
    "shooting_luck_l5",
    "spacing_gravity_proxy",
    "teammate_gravity_weighted",
    "self_creation_idx",
    "fg3_rate",
    "ft_draw_rate",
    "playmaking_load",
    "teammate_cs_efg",
    "vacated_min_w",
    "prior_games_played",
)

TEAM_CONTEXT_FEATURES: tuple[str, ...] = (
    "team_eb_pace",
    "opp_eb_pace",
    "matchup_pace_avg",
    "opp_eb_pts_allowed",
    "opp_eb_def_rtg",
    "opp_rim_deterrence",
    "is_home",
    "is_b2b",
    "is_3in4",
    "is_altitude",
    "expected_margin",
    "blowout_risk",
)


def negative_binomial_nll(
    y: torch.Tensor,
    mu: torch.Tensor,
    alpha: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked Negative Binomial negative log-likelihood where Var(Y) = mu + alpha * mu^2."""
    mu_safe = mu.clamp(min=1e-4, max=150.0)
    alpha_safe = alpha.clamp(min=1e-4, max=5.0)
    r = 1.0 / alpha_safe
    ll = (
        torch.lgamma(y + r)
        - torch.lgamma(r)
        - torch.lgamma(y + 1.0)
        + r * torch.log(r / (r + mu_safe))
        + y * torch.log(mu_safe / (r + mu_safe))
    )
    masked_nll = (-ll) * mask.float()
    return masked_nll.sum() / mask.float().sum().clamp(min=1.0)


class StructuralNBAEquationNet(nn.Module):
    """Differentiable PyTorch Structural Equation enforcing One-Basketball conservation."""

    def __init__(self, n_player_feats: int, n_team_feats: int, hidden_dim: int = 32) -> None:
        super().__init__()
        # Team-level possession/scoring & assist-pool predictors
        self.team_poss_net = nn.Sequential(
            nn.Linear(n_team_feats + n_player_feats, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # [team_scoring_pool, team_assist_pool]
        )
        # Player-level usage logit u_i and efficiency PPP_i (Points head)
        self.usage_net = nn.Sequential(
            nn.Linear(n_player_feats, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.ppp_net = nn.Sequential(
            nn.Linear(n_player_feats + n_team_feats, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Player-level assist-share logit a_i and conversion Conv_i (Assists head)
        self.ast_share_net = nn.Sequential(
            nn.Linear(n_player_feats, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.ast_conv_net = nn.Sequential(
            nn.Linear(n_player_feats + n_team_feats, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Learnable log-dispersion parameters (pts, ast)
        self.log_alpha_pts = nn.Parameter(torch.tensor(-2.5))  # ~0.08
        self.log_alpha_ast = nn.Parameter(torch.tensor(-1.8))  # ~0.16

    def forward(
        self,
        x_player: torch.Tensor,  # (B, P, F_p)
        x_team: torch.Tensor,  # (B, F_t)
        minutes: torch.Tensor,  # (B, P)
        mask: torch.Tensor,  # (B, P) bool
    ) -> dict[str, torch.Tensor]:
        B, P, _ = x_player.shape
        m_safe = minutes.clamp(min=0.0) * mask.float()
        m_weight = m_safe / m_safe.sum(dim=1, keepdim=True).clamp(min=1e-4)

        # Minute-weighted team aggregate player embedding
        team_player_agg = torch.sum(x_player * m_weight.unsqueeze(-1), dim=1)  # (B, F_p)
        team_in = torch.cat([x_team, team_player_agg], dim=-1)
        pools = self.team_poss_net(team_in)  # (B, 2)
        # Anchor team scoring pool around ~112 pts and assist pool around ~26 asts
        team_pts_pool = 112.0 * F.softplus(pools[:, 0] + 0.55)  # (B,)
        team_ast_pool = 26.0 * F.softplus(pools[:, 1] + 0.55)  # (B,)

        # Minute-weighted masked softmax enforcing sum(usage_share) == 1.0 across active roster
        u_logits = self.usage_net(x_player).squeeze(-1)  # (B, P)
        log_m = torch.log(m_safe.clamp(min=1e-4))
        u_masked = torch.where(mask, u_logits + log_m, torch.full_like(u_logits, -1e9))
        usage_share = F.softmax(u_masked, dim=1) * mask.float()
        usage_share = usage_share / usage_share.sum(dim=1, keepdim=True).clamp(min=1e-6)

        a_logits = self.ast_share_net(x_player).squeeze(-1)
        a_masked = torch.where(mask, a_logits + log_m, torch.full_like(a_logits, -1e9))
        ast_share = F.softmax(a_masked, dim=1) * mask.float()
        ast_share = ast_share / ast_share.sum(dim=1, keepdim=True).clamp(min=1e-6)

        # Matchup efficiency multipliers centered around 1.0
        x_team_exp = x_team.unsqueeze(1).expand(B, P, -1)
        matchup_in = torch.cat([x_player, x_team_exp], dim=-1)
        ppp_mult = 0.5 + F.softplus(self.ppp_net(matchup_in).squeeze(-1))
        conv_mult = 0.5 + F.softplus(self.ast_conv_net(matchup_in).squeeze(-1))

        mu_pts = (team_pts_pool.unsqueeze(1) * usage_share * ppp_mult).clamp(min=1e-3)
        mu_ast = (team_ast_pool.unsqueeze(1) * ast_share * conv_mult).clamp(min=1e-3)

        alpha_pts = torch.exp(self.log_alpha_pts).clamp(min=1e-3, max=2.0)
        alpha_ast = torch.exp(self.log_alpha_ast).clamp(min=1e-3, max=2.0)

        return {
            "mu_pts": mu_pts,
            "mu_ast": mu_ast,
            "usage_share": usage_share,
            "ast_share": ast_share,
            "alpha_pts": alpha_pts,
            "alpha_ast": alpha_ast,
        }


@dataclass
class RosterBatchTensors:
    x_player: torch.Tensor
    x_team: torch.Tensor
    minutes: torch.Tensor
    y_pts: torch.Tensor
    y_ast: torch.Tensor
    mask: torch.Tensor
    row_indices: list[np.ndarray]


class Tier3PyTorchStructuralModel:
    """Training, zero-leakage minutes propagation, and inference wrapper for Tier 3."""

    def __init__(
        self,
        hidden_dim: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        epochs: int = 25,
        batch_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.player_scaler = StandardScaler()
        self.team_scaler = StandardScaler()
        self.net = StructuralNBAEquationNet(
            n_player_feats=len(PLAYER_STRUCT_FEATURES),
            n_team_feats=len(TEAM_CONTEXT_FEATURES),
            hidden_dim=hidden_dim,
        )

    def _build_team_tensors(
        self,
        df: pd.DataFrame,
        minutes_col: str,
        fit_scalers: bool = False,
    ) -> RosterBatchTensors:
        xp_raw = df[list(PLAYER_STRUCT_FEATURES)].fillna(0.0).astype(float).to_numpy()
        xt_raw = df[list(TEAM_CONTEXT_FEATURES)].fillna(0.0).astype(float).to_numpy()

        if fit_scalers:
            xp_scaled = self.player_scaler.fit_transform(xp_raw)
            xt_scaled = self.team_scaler.fit_transform(xt_raw)
        else:
            xp_scaled = self.player_scaler.transform(xp_raw)
            xt_scaled = self.team_scaler.transform(xt_raw)

        # Group by (game_id, team_id) into padded roster tensors (N_team_games, MAX_ROSTER_SIZE, F)
        df_pos = pd.DataFrame(
            {
                "game_id": df["game_id"].to_numpy(),
                "team_id": df["team_id"].to_numpy(),
                "_pos": np.arange(len(df)),
            }
        )
        groups = [grp["_pos"].to_numpy() for _, grp in df_pos.groupby(["game_id", "team_id"], sort=False)]
        n_groups = len(groups)

        F_p = len(PLAYER_STRUCT_FEATURES)
        F_t = len(TEAM_CONTEXT_FEATURES)
        x_player = np.zeros((n_groups, MAX_ROSTER_SIZE, F_p), dtype=np.float32)
        x_team = np.zeros((n_groups, F_t), dtype=np.float32)
        minutes = np.zeros((n_groups, MAX_ROSTER_SIZE), dtype=np.float32)
        y_pts = np.zeros((n_groups, MAX_ROSTER_SIZE), dtype=np.float32)
        y_ast = np.zeros((n_groups, MAX_ROSTER_SIZE), dtype=np.float32)
        mask = np.zeros((n_groups, MAX_ROSTER_SIZE), dtype=bool)
        row_indices: list[np.ndarray] = []

        mins_all = df[minutes_col].astype(float).to_numpy()
        pts_all = df["actual_pts"].fillna(0.0).astype(float).to_numpy()
        ast_all = df["actual_ast"].fillna(0.0).astype(float).to_numpy()

        for g_idx, pos in enumerate(groups):
            # Cap at MAX_ROSTER_SIZE sorted by minutes descending if a blowout played 16+ guys
            if len(pos) > MAX_ROSTER_SIZE:
                order = np.argsort(-mins_all[pos])[:MAX_ROSTER_SIZE]
                pos = pos[order]
            k = len(pos)
            x_player[g_idx, :k] = xp_scaled[pos]
            x_team[g_idx] = xt_scaled[pos[0]]
            minutes[g_idx, :k] = mins_all[pos]
            y_pts[g_idx, :k] = pts_all[pos]
            y_ast[g_idx, :k] = ast_all[pos]
            mask[g_idx, :k] = True
            row_indices.append(pos)

        return RosterBatchTensors(
            x_player=torch.from_numpy(x_player),
            x_team=torch.from_numpy(x_team),
            minutes=torch.from_numpy(minutes),
            y_pts=torch.from_numpy(y_pts),
            y_ast=torch.from_numpy(y_ast),
            mask=torch.from_numpy(mask),
            row_indices=row_indices,
        )

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> Tier3PyTorchStructuralModel:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Train per-minute structural mechanics on actual_min (zero-leakage protocol)
        tr_batch = self._build_team_tensors(train_df, minutes_col="actual_min", fit_scalers=True)
        va_batch = (
            self._build_team_tensors(val_df, minutes_col="pred_min_mean", fit_scalers=False)
            if val_df is not None and not val_df.empty
            else None
        )

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        n_groups = len(tr_batch.row_indices)
        best_val_loss = float("inf")
        best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        for epoch in range(1, self.epochs + 1):
            self.net.train()
            perm = torch.randperm(n_groups)
            total_loss = 0.0
            steps = 0
            for start in range(0, n_groups, self.batch_size):
                idx = perm[start : start + self.batch_size]
                out = self.net(
                    tr_batch.x_player[idx],
                    tr_batch.x_team[idx],
                    tr_batch.minutes[idx],
                    tr_batch.mask[idx],
                )
                loss_pts = negative_binomial_nll(
                    tr_batch.y_pts[idx], out["mu_pts"], out["alpha_pts"], tr_batch.mask[idx]
                )
                loss_ast = negative_binomial_nll(
                    tr_batch.y_ast[idx], out["mu_ast"], out["alpha_ast"], tr_batch.mask[idx]
                )
                loss = loss_pts + loss_ast
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=2.0)
                opt.step()
                total_loss += float(loss.item())
                steps += 1

            if va_batch is not None:
                self.net.eval()
                with torch.no_grad():
                    v_out = self.net(va_batch.x_player, va_batch.x_team, va_batch.minutes, va_batch.mask)
                    v_loss = float(
                        (
                            negative_binomial_nll(va_batch.y_pts, v_out["mu_pts"], v_out["alpha_pts"], va_batch.mask)
                            + negative_binomial_nll(va_batch.y_ast, v_out["mu_ast"], v_out["alpha_ast"], va_batch.mask)
                        ).item()
                    )
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            elif epoch == self.epochs:
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        self.net.load_state_dict(best_state)
        return self

    def predict_nb(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Predict Points & Assists NB (mu, alpha_eff) strictly using Stage B OOF predicted minutes."""
        batch = self._build_team_tensors(df, minutes_col="pred_min_mean", fit_scalers=False)
        self.net.eval()
        with torch.no_grad():
            out = self.net(batch.x_player, batch.x_team, batch.minutes, batch.mask)

        n_rows = len(df)
        mu_pts = np.full(n_rows, 0.5, dtype=np.float64)
        mu_ast = np.full(n_rows, 0.2, dtype=np.float64)
        usage_share = np.zeros(n_rows, dtype=np.float64)

        out_pts = out["mu_pts"].numpy()
        out_ast = out["mu_ast"].numpy()
        out_usg = out["usage_share"].numpy()

        for g_idx, pos in enumerate(batch.row_indices):
            k = len(pos)
            mu_pts[pos] = out_pts[g_idx, :k]
            mu_ast[pos] = out_ast[g_idx, :k]
            usage_share[pos] = out_usg[g_idx, :k]

        pred_min = df["pred_min_mean"].astype(float).to_numpy()
        pred_std = df["pred_min_std"].astype(float).to_numpy()

        alpha_pts_eff = propagate_minutes_variance_to_nb_alpha(
            mu=mu_pts,
            base_alpha=float(out["alpha_pts"].item()),
            pred_min_mean=pred_min,
            pred_min_std=pred_std,
        )
        alpha_ast_eff = propagate_minutes_variance_to_nb_alpha(
            mu=mu_ast,
            base_alpha=float(out["alpha_ast"].item()),
            pred_min_mean=pred_min,
            pred_min_std=pred_std,
        )
        return {
            "mu_pts": mu_pts,
            "alpha_pts": alpha_pts_eff,
            "mu_ast": mu_ast,
            "alpha_ast": alpha_ast_eff,
            "usage_share": usage_share,
        }
