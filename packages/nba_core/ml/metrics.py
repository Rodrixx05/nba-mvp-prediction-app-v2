"""Real MVP ranking and regression evaluation metrics (fixes legacy MAE**0.5 bug)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (  # type: ignore[import-untyped]
    mean_absolute_error,
    ndcg_score,
    r2_score,
    root_mean_squared_error,
)

from nba_core.contracts.constants import (
    CBA_ELIGIBILITY_GAMES_PCT,
    DEFAULT_MAX_VOTES,
    DEFAULT_NUM_CONTENDERS,
    TOTAL_MVP_SHARE,
)
from nba_core.postprocessing.mvp import postprocess_mvp_predictions


@dataclass(frozen=True)
class MvpEvaluationMetrics:
    """Canonical evaluation metrics logged to ``nba_mvp.ml_experiment_runs``."""

    top1_hit_rate: float
    ndcg_at_5: float
    spearman_contenders: float
    mae_share_adj: float
    mae_no_contenders: float
    rmse_share: float
    r2_share: float

    def to_dict(self) -> dict[str, float]:
        """Serialize metrics to a plain dictionary."""
        return {
            "top1_hit_rate": self.top1_hit_rate,
            "ndcg_at_5": self.ndcg_at_5,
            "spearman_contenders": self.spearman_contenders,
            "mae_share_adj": self.mae_share_adj,
            "mae_no_contenders": self.mae_no_contenders,
            "rmse_share": self.rmse_share,
            "r2_share": self.r2_share,
        }


def compute_mvp_metrics(
    df_eval: pd.DataFrame,
    *,
    season_col: str = "season",
    actual_col: str = "share",
    pred_col: str = "pred_share_raw",
    games_pct_col: str = "games_pct",
    num_contenders: int = DEFAULT_NUM_CONTENDERS,
    total_share: float = TOTAL_MVP_SHARE,
    max_votes: int = DEFAULT_MAX_VOTES,
    eligibility_threshold: float = CBA_ELIGIBILITY_GAMES_PCT,
) -> MvpEvaluationMetrics:
    """Compute ranking and calibration metrics across seasons in ``df_eval``."""
    required = {season_col, actual_col, pred_col, games_pct_col}
    missing = sorted(required - set(df_eval.columns))
    if missing:
        raise ValueError(f"compute_mvp_metrics missing required columns: {missing}")
    if df_eval.empty:
        raise ValueError("compute_mvp_metrics received an empty DataFrame")

    hits: list[float] = []
    ndcg_values: list[float] = []
    spearman_values: list[float] = []
    adj_frames: list[pd.DataFrame] = []

    for _, season_df in df_eval.groupby(season_col, sort=True):
        post = postprocess_mvp_predictions(
            season_df,
            pred_col=pred_col,
            games_pct_col=games_pct_col,
            num_contenders=num_contenders,
            total_share=total_share,
            max_votes=max_votes,
            eligibility_threshold=eligibility_threshold,
        )
        adj_frames.append(post)

        y_true = (
            pd.to_numeric(post[actual_col], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
        )
        y_pred = post["pred_share_raw"].to_numpy(dtype="float64")

        # Top-1 Hit Rate: predicted rank #1 player matches actual highest share player
        actual_top_idx = int(np.argmax(y_true))
        pred_top_idx = int(np.argmax(y_pred))
        hits.append(1.0 if actual_top_idx == pred_top_idx else 0.0)

        # NDCG@5 (requires >= 2 items and non-zero relevance)
        if len(y_true) >= 2 and float(y_true.sum()) > 0.0:
            k_eff = min(5, len(y_true))
            ndcg_values.append(float(ndcg_score([y_true], [y_pred], k=k_eff)))
        else:
            ndcg_values.append(0.0)

        # Spearman rank correlation strictly on true contenders (share > 0)
        contender_mask = y_true > 0.0
        if int(contender_mask.sum()) >= 2:
            true_c = y_true[contender_mask]
            pred_c = y_pred[contender_mask]
            if float(np.std(true_c)) == 0.0 or float(np.std(pred_c)) == 0.0:
                spearman_values.append(0.0)
            else:
                corr = spearmanr(true_c, pred_c).statistic
                spearman_values.append(0.0 if np.isnan(corr) else float(corr))

    combined = pd.concat(adj_frames, ignore_index=True)
    y_all = (
        pd.to_numeric(combined[actual_col], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
    )
    y_pred_raw = combined["pred_share_raw"].to_numpy(dtype="float64")
    y_pred_adj = combined["pred_share_adj"].to_numpy(dtype="float64")

    # True MAE on non-contenders (eliminates legacy `MAE ** 0.5` bug)
    non_contender_mask = y_all == 0.0
    if bool(non_contender_mask.any()):
        mae_no_contenders = float(
            mean_absolute_error(y_all[non_contender_mask], y_pred_raw[non_contender_mask])
        )
    else:
        mae_no_contenders = 0.0

    r2_val = (
        float(r2_score(y_all, y_pred_raw)) if len(y_all) > 1 and float(np.std(y_all)) > 0 else 0.0
    )

    return MvpEvaluationMetrics(
        top1_hit_rate=float(np.mean(hits)) if hits else 0.0,
        ndcg_at_5=float(np.mean(ndcg_values)) if ndcg_values else 0.0,
        spearman_contenders=float(np.mean(spearman_values)) if spearman_values else 0.0,
        mae_share_adj=float(mean_absolute_error(y_all, y_pred_adj)),
        mae_no_contenders=mae_no_contenders,
        rmse_share=float(root_mean_squared_error(y_all, y_pred_raw)),
        r2_share=r2_val,
    )
