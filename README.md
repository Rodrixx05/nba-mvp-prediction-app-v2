# NBA MVP Prediction (V2)

Serverless monorepo for daily NBA MVP race tracking, historical analytics (`2023–present`), and automated post-season ML model retraining on Google Cloud Platform (`us-east1`).

- **Live site:** [nba-mvp-prediction.xyz](https://nba-mvp-prediction.xyz)
- **Architecture & ADRs:** [ARQUITECTURA_OBJETIVO.md](./ARQUITECTURA_OBJETIVO.md)

## Overview

Version 2 consolidates the legacy multi-repo VM setup into a single **scale-to-zero serverless** architecture designed for near-zero monthly cost within GCP's Always-Free Tier (`us-east1`):

- **Shared Domain Core (`packages/nba_core`):**
  - `contracts`: Frozen Pydantic v2 + Pandera schemas for the 5 canonical BigQuery tables (`nba_mvp` dataset), GCS Option A1 read-models (`seasons_index.json`, `season_{YYYY}.json` `< 1.5 MB` gzip), declarative `metric_catalog[]`, and `models/registry.json`.
  - `scraping`: Resilient Basketball Reference HTML client extracting canonical `bref_player_id`, vectorized multi-team `\dTM → TOT` consolidation by `(player_id, season)`, typed HTTP retries/backoff, `bronze_html/` gzip archiving, and offline HTML fixture tests.
  - `features`: Pure, non-mutating scikit-learn transformers (`DropPlayersMultiTeams`, fixed `AdjustCols` learning `games_pct_q25_` in `fit()`, `FeatureSelector` for the exact 22 ML features, and `season >= 1982` cutoff).
  - `postprocessing`: Deterministic MVP voting rules (clipping `[0.0, 1.0]`, CBA 65-game eligibility `games_pct >= 0.793`, top `15` contenders, `sum_share == 0` guard, `total_share = 2.6`, `max_votes = 1000`, and `pred_rank`).
  - `ml`: Leakage-free `imblearn.pipeline.Pipeline` (`ContenderRandomOverSampler` inside `GroupKFold(groups=season)`), uniform 6-season validation window, MVP ranking metrics (`Top-1 Hit Rate`, `NDCG@5`, `Spearman`, `MAE Share_Adj`), 3 promotion quality gates, and safe serialization (`.txt`, `.skops`, `.ubj` + `SHA-256`, zero `pickle.loads`).
- **Batch Pipelines (`jobs/`, Phase 4):** Cloud Run Jobs triggered by Cloud Scheduler for daily regular-season ingestion/inference (`daily_pipeline`) and automatic post-season retraining once official MVP ballots are published (`annual_retrain`).
- **Web & API (`apps/`, Phase 5):** React + TypeScript + Vite SPA on Firebase Hosting behind Cloudflare CDN/Analytics, paired with a lightweight FastAPI service on Cloud Run.
- **Infrastructure & Keyless CI/CD (`infra/`, `.github/workflows/`, `docker/`):** Terraform/OpenTofu (`us-east1`), hardened non-root `python:3.12-slim` Dockerfiles, and GitHub Actions authenticating via Workload Identity Federation (OIDC, zero static JSON keys, restricted to `refs/heads/main`).

## Monorepo Layout

```text
.
├── .github/workflows/          # ci.yml (PRs), deploy-web-api.yml & deploy-jobs-infra.yml (WIF OIDC on main)
├── docker/                     # Hardened non-root Python 3.12 + uv base Dockerfiles (base, api, job)
├── packages/nba_core/          # Shared Python 3.12 domain, contracts, scraping, features, postprocessing & ML
├── notebooks/                  # Local reactive Marimo workbench importing nba_core directly
├── tests/
│   ├── fixtures/bref_html/     # Offline Basketball Reference HTML fixtures
│   └── nba_core/               # Contract, scraping, features, postprocessing & ML unit tests
├── pyproject.toml              # Unified uv project (Python 3.12) + ruff / mypy / pytest tooling
├── uv.lock                     # Deterministic dependency lockfile
├── .dockerignore               # Strict Docker context exclusions (.git, _legacy, .env*, credentials)
└── ARQUITECTURA_OBJETIVO.md    # Target architecture, transition plan & ADRs 001–008
```

*(Upcoming directories: `infra/` and `scripts/` in Phase 3; `jobs/` in Phase 4; `apps/` in Phase 5.)*

## Local Development (`uv` + Python 3.12)

Install the locked development environment (Python `3.12` + `ruff`, `mypy`, `pytest`):

```bash
uv sync --locked --extra ml --extra scraping --dev
```

Run static checks and offline unit tests:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy packages tests
uv run pytest tests/nba_core -v --cov=packages/nba_core
```

### Local MLOps Workbench (Marimo)

Launch the reactive local workbench over `packages/nba_core` without Google Colab or Drive:

```bash
uv run --extra ml --extra scraping --extra notebooks marimo edit notebooks/01_nba_core_workbench.py
```

### Hardened Docker Base Validation

Build and verify the non-root `python:3.12-slim` base image:

```bash
docker build -f docker/base.Dockerfile -t nba-core-base:local .
docker run --rm nba-core-base:local sh -c "id -u && python -c 'import nba_core; print(nba_core.__version__)'"
```

## CI/CD & Branching Flow

1. Work on feature branches (`feature/*`) and open a Pull Request to `main`.
2. `.github/workflows/ci.yml` runs on every PR: `ruff`, `mypy --strict`, `pytest`, anti-`pickle` verification, `docker/base.Dockerfile` non-root validation, and (starting in Phase 5) the `apps/web` Vite build.
3. On merge to `main`, path-filtered workflows (`deploy-web-api.yml`, `deploy-jobs-infra.yml`) authenticate to GCP (`nba-mvp-prediction-app-v2`, `us-east1`) exclusively via **Workload Identity Federation (OIDC)** (`refs/heads/main`, zero JSON Service Account keys).

## Transition Roadmap

1. **Phase 1 (Completed):** Legacy GCP FinOps decommissioning (`mvpdb-20260627.sql` preserved, legacy buckets archived).
2. **Phase 2 (In Progress — Gate G2):** Monorepo foundation (`uv`, keyless OIDC CI/CD, hardened base Dockerfiles) and `packages/nba_core` with offline tests & Marimo workbench.
3. **Phase 3:** Serverless infrastructure (`infra/` Terraform in `us-east1`, WIF Pool/Provider) and historical `2023–2026` migration (`292,127` stats / `876,381` LONG predictions).
4. **Phase 4:** Leakage-free V2 models (`1982–2026`, `LGBMV2`/`RFV2`/`XGBV2`) and Cloud Run Jobs deployment (`daily_pipeline`, `annual_retrain`).
5. **Phase 5:** React SPA + FastAPI launch, Cloudflare DNS/Analytics cutover, and legacy repository archival.
