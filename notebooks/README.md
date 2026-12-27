# Local MLOps Workbench (`notebooks/`)

Reactive local workbench powered by [Marimo](https://marimo.io/) and `uv` (`Python 3.12`), importing `packages/nba_core` directly with zero Google Colab or Drive dependencies.

## Quick start

```bash
uv run --extra ml --extra scraping --extra notebooks marimo edit notebooks/01_nba_core_workbench.py
```

Or run read-only as a local app:

```bash
uv run --extra ml --extra scraping --extra notebooks marimo run notebooks/01_nba_core_workbench.py
```

## Notes

- Historical datasets live locally as Parquet snapshots exported from `gs://nba-mvp-prediction-v2-bucket/`.
- All preprocessing (`AdjustCols`), oversampling (`ContenderRandomOverSampler`), cross-validation (`GroupKFold(groups=season)`), metrics, and safe serialization (`.txt` / `.skops` / `.ubj`) come exclusively from `nba_core`.
