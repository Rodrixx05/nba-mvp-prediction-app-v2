# NBA MVP Prediction (V2)

Serverless monorepo for daily NBA MVP race tracking, historical analytics (`2023–present`), and automated post-season ML model retraining on Google Cloud Platform.

- **Live site:** [nba-mvp-prediction.xyz](https://nba-mvp-prediction.xyz)
- **Architecture & ADRs:** [ARQUITECTURA_OBJETIVO.md](./ARQUITECTURA_OBJETIVO.md)

## Overview

Version 2 consolidates the legacy multi-repo VM setup into a single **scale-to-zero serverless** architecture designed for near-zero monthly cost within GCP's Always-Free Tier (`us-east1`):

- **Shared Domain Core (`packages/nba_core`):** Basketball Reference scraping (`bref_player_id` canonical identity), pure scikit-learn feature transformers (22 features), leakage-free `imblearn` training pipelines (`GroupKFold` by season), safe model serialization (`.ubj`, `.txt`, `.skops` + `SHA-256` manifest), and NBA CBA 65-game eligibility postprocessing.
- **Batch Pipelines (`jobs/`):** Cloud Run Jobs triggered by Cloud Scheduler for daily regular-season ingestion/inference (`daily_pipeline`) and automatic post-season retraining once official MVP ballots are published (`annual_retrain`).
- **Lakehouse & Read-Model:** BigQuery (`nba_mvp` dataset with normalized *LONG* predictions) + versioned Cloud Storage snapshots (`public_views/season_YYYY.json` & Parquet).
- **Web & API (`apps/`):** React + TypeScript + Vite SPA on Firebase Hosting behind Cloudflare CDN/Analytics, paired with a lightweight FastAPI service on Cloud Run.
- **Infrastructure & CI/CD (`infra/`, `.github/workflows/`):** Terraform/OpenTofu and keyless GitHub Actions via Workload Identity Federation (OIDC).

## Planned Monorepo Layout

```text
.
├── .github/workflows/       # CI checks & path-filtered keyless OIDC deploys
├── packages/nba_core/       # Shared Python 3.12 domain, ML & contract package
├── jobs/                    # Cloud Run Jobs (daily_pipeline, annual_retrain)
├── apps/
│   ├── api/                 # FastAPI service (Cloud Run)
│   └── web/                 # React + TypeScript + Vite SPA (Firebase Hosting)
├── notebooks/               # Local experimentation workbench
├── scripts/                 # One-off migration utilities
├── infra/                   # Terraform / OpenTofu IaC (GCP us-east1)
└── ARQUITECTURA_OBJETIVO.md # Target architecture, transition plan & ADRs 001–008
```

## Transition Roadmap

1. **Phase 1:** Legacy GCP FinOps decommissioning.
2. **Phase 2:** Monorepo foundation (`uv`, CI/CD OIDC WIF) and `packages/nba_core`.
3. **Phase 3:** Serverless infrastructure (`us-east1`) and historical `2023–2026` migration.
4. **Phase 4:** Leakage-free V2 models and Cloud Run Jobs deployment.
5. **Phase 5:** React SPA + FastAPI launch, Cloudflare DNS/Analytics cutover, and legacy repository archival.
