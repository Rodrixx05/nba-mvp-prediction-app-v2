"""Marimo workbench demonstrating `nba_core` end-to-end without leakage."""

from __future__ import annotations

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _() -> tuple[object, ...]:
    import marimo as mo
    import numpy as np
    import pandas as pd

    from nba_core.contracts.constants import ACTIVE_MODEL_FAMILIES, FEATURE_COLUMNS
    from nba_core.ml import (
        build_training_pipeline,
        compute_mvp_metrics,
        evaluate_quality_gates,
        split_train_val_seasons,
    )
    from nba_core.postprocessing import postprocess_mvp_predictions

    return (
        ACTIVE_MODEL_FAMILIES,
        FEATURE_COLUMNS,
        build_training_pipeline,
        compute_mvp_metrics,
        evaluate_quality_gates,
        mo,
        np,
        pd,
        postprocess_mvp_predictions,
        split_train_val_seasons,
    )


@app.cell
def _(mo: object) -> None:
    mo.md(  # type: ignore[attr-defined]
        """
        # NBA MVP Prediction V2 — Core Workbench

        Interactive local workbench running directly on `packages/nba_core` with `uv`.
        Replace the synthetic preview cell below with your local Parquet historical snapshot
        (e.g. `pd.read_parquet("data/historical_mvp_1982_2026.parquet")`).
        """
    )


@app.cell
def _(ACTIVE_MODEL_FAMILIES: tuple[str, ...], mo: object) -> object:
    model_selector = mo.ui.dropdown(  # type: ignore[attr-defined]
        options=list(ACTIVE_MODEL_FAMILIES),
        value="LGBMV2",
        label="Model Family",
    )
    return (model_selector,)


@app.cell
def _(FEATURE_COLUMNS: tuple[str, ...], np: object, pd: object) -> object:
    rng = np.random.default_rng(23)  # type: ignore[attr-defined]
    rows: list[dict[str, object]] = []
    for season in range(2015, 2026):
        for idx in range(25):
            is_star = idx < 4
            pts = float(rng.uniform(25.0, 34.0) if is_star else rng.uniform(7.0, 19.0))
            ws = float(rng.uniform(11.0, 17.0) if is_star else rng.uniform(0.5, 6.0))
            bpm = float(rng.uniform(6.5, 12.5) if is_star else rng.uniform(-3.0, 2.5))
            row: dict[str, object] = {
                "season": season,
                "player_id": f"sim_{season}_{idx:02d}",
                "pts_pg": pts,
                "mp_pg": float(rng.uniform(32.0, 37.0) if is_star else rng.uniform(12.0, 29.0)),
                "fg_pg": round(pts * 0.36, 1),
                "fg2_pg": round(pts * 0.27, 1),
                "ft_pg": round(pts * 0.18, 1),
                "fta_pg": round(pts * 0.22, 1),
                "trb_pg": float(rng.uniform(5.0, 12.5) if is_star else rng.uniform(2.0, 6.5)),
                "ast_pg": float(rng.uniform(5.0, 10.0) if is_star else rng.uniform(1.0, 4.5)),
                "stl_pg": float(rng.uniform(1.0, 2.0) if is_star else rng.uniform(0.3, 1.1)),
                "blk_pg": float(rng.uniform(0.4, 1.8) if is_star else rng.uniform(0.1, 0.9)),
                "tov_pg": float(rng.uniform(2.0, 3.6) if is_star else rng.uniform(0.8, 2.4)),
                "gs_pct": float(rng.uniform(0.95, 1.0) if is_star else rng.uniform(0.0, 0.9)),
                "per": float(rng.uniform(25.0, 32.0) if is_star else rng.uniform(10.0, 18.0)),
                "usg_pct": float(rng.uniform(0.28, 0.35) if is_star else rng.uniform(0.12, 0.24)),
                "ows": round(ws * 0.65, 1),
                "dws": round(ws * 0.35, 1),
                "ws": ws,
                "ws_per_48": float(rng.uniform(0.22, 0.31) if is_star else rng.uniform(0.03, 0.13)),
                "bpm": bpm,
                "obpm": bpm * 0.75,
                "vorp": float(rng.uniform(5.0, 9.5) if is_star else rng.uniform(-0.5, 2.5)),
                "win_pct": float(rng.uniform(0.58, 0.78) if is_star else rng.uniform(0.28, 0.60)),
                "games_pct": float(rng.uniform(0.82, 0.98) if is_star else rng.uniform(0.30, 0.95)),
                "share": [0.90, 0.68, 0.42, 0.18][idx] if is_star else 0.0,
            }
            rows.append(row)
    dataset_df = pd.DataFrame(rows)  # type: ignore[attr-defined]
    assert all(col in dataset_df.columns for col in FEATURE_COLUMNS)
    return (dataset_df,)


@app.cell
def _(
    build_training_pipeline: object,
    compute_mvp_metrics: object,
    dataset_df: object,
    evaluate_quality_gates: object,
    model_selector: object,
    postprocess_mvp_predictions: object,
    split_train_val_seasons: object,
) -> tuple[object, object, object]:
    train_df, val_df, val_seasons = split_train_val_seasons(  # type: ignore[operator]
        dataset_df, val_seasons_count=6
    )
    pipeline = build_training_pipeline(  # type: ignore[operator]
        model_selector.value,  # type: ignore[attr-defined]
        hyperparams={"n_estimators": 40},
    )
    pipeline.fit(train_df, train_df["share"])

    eval_df = val_df.copy()
    eval_df["pred_share_raw"] = pipeline.predict(val_df)
    metrics = compute_mvp_metrics(eval_df)  # type: ignore[operator]
    gate_report = evaluate_quality_gates(  # type: ignore[operator]
        metrics, artifact_checks_ok=True
    )
    latest_season = val_seasons[-1]
    latest_board = postprocess_mvp_predictions(  # type: ignore[operator]
        eval_df.loc[eval_df["season"] == latest_season]
    ).sort_values("pred_rank")
    return gate_report, latest_board, metrics


if __name__ == "__main__":
    app.run()
