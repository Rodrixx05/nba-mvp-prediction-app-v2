# Arquitectura Definitiva V2 y Plan de Transición — NBA MVP Prediction

> **Estado del documento:** Arquitectura V2 validada y aprobada (documento objetivo de referencia; ADRs 001–008 aceptadas).  
> **Fuentes base:** auditoría técnica de los 4 repositorios legacy (`app-gcp`, `data-getter`, `modelling`, `cloud-run-db-backup`) y el respaldo histórico de base de datos (`2023–2026`).

---

## 1. Diagnóstico Global y Mapa Cross-Repo del Sistema Legacy (*As-Is*)

### 1.1 Radiografía cuantitativa y estado operativo

El sistema legacy dividía un flujo batch diario + visualización web entre **4 repositorios desconectados**, **1 máquina virtual 24/7 con 5 contenedores**, **2 servicios en Cloud Run**, **3 buckets de Google Cloud Storage (GCS)** y **Google Colab + Google Drive**. Actualmente **el sistema legacy se encuentra fuera de servicio**, conservándose el respaldo histórico completo (`2023–2026`) en `mvpdb-20260627.sql`.

| Repositorio Legacy | Rol que cumplía | Stack original | Destino en V2 |
| :--- | :--- | :--- | :--- |
| `nba-mvp-prediction-app-gcp` | Dashboard Dash (`dash-app`), proxy TLS (`nginx` + `certbot`), BD principal (`postgres-nba`) y servidor `mlflow` + `postgres_mlflow` en VM Compute Engine. | Python `3.8.6` (EOL), Dash `2.13`, Postgres `13.12`, MLflow `2.7.1`, Docker Compose | **Retirado.** Sustituido por `apps/web` (React/TS en Firebase Hosting), `apps/api` (FastAPI en Cloud Run) y BigQuery + GCS. |
| `nba-mvp-prediction-data-getter` | Scraping diario de Basketball Reference, inferencia con `.pkl` de GCS, `append` en Postgres y llamada HTTP OIDC al backup. | Python `3.10`, `functions-framework 3.0`, `cloudscraper`, `sklearn 1.5.2`, `xgboost 2.1.1`, `lightgbm 4.5.0` | **Consolidado en monorepo** como `packages/nba_core` + `jobs/daily_pipeline` (Cloud Run Job). |
| `nba-mvp-prediction-modelling` | 12 notebooks en Colab + Drive para recolección histórica (`1982–2025`), EDA y entrenamiento de modelos. | Python `3.12` (Colab), `imblearn`, `mlflow-skinny 2.7.1` | **Consolidado en monorepo** como `packages/nba_core/ml`, `jobs/annual_retrain` (Cloud Run Job) y `notebooks/` locales. |
| `cloud-run-db-backup` | Servicio HTTP en Cloud Run que ejecutaba `pg_dump` plano (172 MiB) contra la VM y lo subía a GCS. | Python `3.11`, `pg_dump 17.10`, Cloud Build | **Eliminado definitivamente.** Sustituido por BigQuery Time Travel + snapshots Parquet versionados en GCS. |

> [!IMPORTANT]
> **Volumetría real verificada para el dimensionamiento V2 (`mvpdb-20260627.sql`):**  
> Las 4 temporadas respaldadas suman exactamente **292.127 filas** (`76.843` en 2023, `70.104` en 2024, `63.996` en 2025 y `81.184` en 2026), creciendo a razón de **~530 filas una vez al día** durante los ~175 días de temporada regular (`0` escrituras entre mediados de abril y octubre).  
> Comprimido en formato columnar **Parquet**, todo el histórico diario de las 4 temporadas ocupa **~10–15 MB en total (~2,5–3,5 MB por temporada)** y el dataset histórico de entrenamiento (`1982–2026`, ~24.000 filas jugador-temporada) ocupa **< 4 MB**.

---

### 1.2 Mapa de acoplamientos y contratos heredados a resolver en V2

```mermaid
flowchart TB
    subgraph EXT["Fuentes Externas"]
        BR["Basketball Reference (HTML + comentarios HTML)"]
        CF["Cloudflare DNS (nba-mvp-prediction.xyz)"]
    end

    subgraph COLAB["Legacy: modelling (Colab + Drive)"]
        NB["12 Notebooks Jupyter"] <--> DRV["Google Drive (custom_modules/*, *.pkl)"]
    end

    subgraph SERVERLESS["Legacy: Cloud Run / Scheduler"]
        SCH["Cloud Scheduler -> Pub/Sub"] --> DG["data-getter (Python 3.10)"]
        DG -->|"POST OIDC"| BKP["cloud-run-db-backup (pg_dump 17.10)"]
    end

    subgraph GCS_LEG["Legacy: 3 Buckets GCS"]
        B_MOD["GCP_BUCKET_MODELS (model_*.pkl)"]
        B_MLF["mlflow-artifacts"]
        B_SQL["app-backups (mvpdb-YYYYMMDD.sql)"]
    end

    subgraph VM["Legacy: app-gcp (VM Compute Engine)"]
        NGX["Nginx + Certbot"] --> DASH["dash-app (Python 3.8)"] & MLF["mlflow (API sin auth)"]
        DASH --> PG_NBA[("postgres-nba :5432")]
        MLF --> PG_MLF[("postgres_mlflow :5433")]
    end

    CF --> NGX
    BR --> DG & NB
    NB -->|"Tracking"| NGX
    MLF <--> B_MLF
    DRV -.->|"Copia manual"| B_MOD
    B_MOD -->|"pickle.loads()"| DG
    DG -->|"to_sql(append)"| PG_NBA
    PG_NBA --> BKP --> B_SQL
```

Los puntos de acoplamiento y deuda técnica detectados en las auditorías que la **Arquitectura V2 elimina de raíz** son:

1. **Deriva de esquemas en tablas anchas por temporada (`stats_predictions_2023..2026`):**
   - `2023` y `2024` (`148` cols) tenían `SEASON`, `RK` y modelos v1 (`RF`, `ENS`, `XGB`) sin restricción `UNIQUE`.
   - `2025` (`148` cols) eliminó `SEASON`/`RK`, añadió `TRP-DBL`/`TRP-DBL_RANK` y cambió a modelos v2 (`LGBMV2`, `RFV2`, `XGBV2`).
   - `2026` (`146` cols) eliminó `TRP-DBL*` y añadió manualmente `UNIQUE ("PLAYER", "DATETIME")`, provocando `UniqueViolation` en re-ejecuciones al seguir usando `to_sql(if_exists='append')`.
   - La migración desde `mvpdb-20260627.sql` deberá reconciliar estas diferencias históricas hacia un único esquema normalizado.
2. **Contratos implícitos frágiles entre ETL y UI:**
   - Renombrado `UPPER` + `%` → `#` (`format_column_name`) acoplado rígidamente a `cols_translator` (`KeyError` si Basketball Reference añade columnas) y formateo visual por presencia de `#`.
   - Descubrimiento de modelos por nombre de fichero (`model_<M>.pkl` → `PREDVOTES_<M>`) que prohibía `_` en `<M>`, filtraba por subcadena (`model in x`) y exigía editar `models_translator` y redesplegar la web.
   - **Skew Train/Serving:** entrenamiento v2 ejecutaba `AdjustCols` (con bug `['OBPM, BPM']`), mientras producción (`data-getter`) lo omitía.
   - **Identidad por texto `"PLAYER"` sin ID único:** causaba 36 filas duplicadas y 4 colisiones homónimo + `TOT` en el dataset histórico (`1982–2022`).
   - **Silenciamiento total de fallos:** `data-getter` capturaba toda excepción devolviendo siempre `HTTP 204 OK`.
3. **Código triplicado con divergencia activa y duplicación UI:**
   - `preprocessing_lib_rodrixx.py` y `postprocessing_lib_rodrixx.py` estaban clonados entre `data-getter` y `modelling` (más una 3ª copia no versionada `custom_modules` en Google Drive), mientras `basketball_reference_rodrixx.py` ya había divergido en cabeceras HTTP anti-caché y borrado de `Trp-Dbl`.
   - En `app-gcp`, `season_2023..2026.py` duplicaban `1.500` líneas con consultas SQL interpoladas por f-strings (vulnerables a SQL Injection).
4. **Fuga de datos (*Data Leakage*) y acoplamiento binario `pickle`:**
   - Aplicar oversampling (`ROS`/`SMOTENC`) antes de `cv=10` aleatorio inflaba el R² de validación cruzada entre `+0,16` y `+0,27` puntos, y `pickle.loads` acoplaba versiones exactas de Python (`3.8` / `3.10` / `3.12`) y librerías ML.

---

## 2. Arquitectura Definitiva V2 (*Serverless Lakehouse & Modern Web*)

### 2.1 Visión general y topología en Google Cloud + Cloudflare

La arquitectura elegida consolida todo el sistema en **un único Monorepo** desplegado sobre servicios **100% Serverless *Scale-to-Zero* en Google Cloud (región `us-east1`)**, combinando **Firebase Hosting + Cloudflare** en el borde, **Cloud Run** para la API, **Cloud Run Jobs + Cloud Scheduler** para procesos batch, y **BigQuery + Cloud Storage** como capa unificada de datos, modelos, tracking de experimentos y respaldo.

```mermaid
flowchart TB
    subgraph EDGE["Capa de Borde, Dominio y Analítica Web"]
        USR["Visitantes (nba-mvp-prediction.xyz)"] --> CF["Cloudflare (DNS + Proxy CDN + WAF + Web Analytics)"]
        CF --> FBH["Firebase Hosting (CDN Global + SSL automático) — SPA React + TypeScript + Vite"]
    end

    subgraph SERVING["Capa de API Serverless (GCP us-east1)"]
        FBH -->|"/api/* (Cache-Control público)"| API["Cloud Run Service: nba-api (FastAPI, min-instances=0, max=2)"]
    end

    subgraph DATA["Capa Serverless Data & MLOps (GCP us-east1)"]
        GCS[("Cloud Storage (us-east1, Object Versioning ON): public_views/*.json, parquet/*, bronze_html/*, models/*")]
        BQ[("BigQuery (Always-Free): dim_players, fact_daily_player_stats, fact_daily_predictions LONG, fact_historical_mvp_awards, ml_experiment_runs")]
    end

    subgraph BATCH["Ingesta Diaria y Reentrenamiento Automático (GCP us-east1)"]
        SCH1["Cloud Scheduler 1 (Diario Oct-Abr 09:30 UTC)"] -->|"IAM OIDC"| J_DAY["Cloud Run Job: daily-pipeline"]
        SCH2["Cloud Scheduler 2 (Semanal May-Jun)"] -->|"IAM OIDC"| J_RET["Cloud Run Job: annual-retrain"]
        BR["Basketball Reference"] --> J_DAY & J_RET
    end

    subgraph DEV_OBS["CI/CD, Observabilidad y Workbench Local"]
        GHA["GitHub Actions (PR Checks + Deploy vía Workload Identity Federation)"]
        ERR["Cloud Logging + Cloud Error Reporting (Alertas email)"]
        LS["Looker Studio (Salud ETL + Métricas ML + Costes + Tráfico)"]
        LOC["Workbench Local (uv + Notebooks sobre packages/nba_core)"]
    end

    API -->|"Lectura rápida snapshot (<300 KB)"| GCS
    API -.->|"Consultas ad-hoc parametrizadas"| BQ
    J_DAY -->|"MERGE idempotente"| BQ
    J_DAY -->|"Materializa season_YYYY.json + HTML crudo"| GCS
    GCS -->|"Lee registry.json + modelos firmados"| J_DAY
    J_RET <-->|"Dataset 1982..YYYY + Log métricas"| BQ
    J_RET -->|"Promueve modelos si superan Quality Gates"| GCS
    J_DAY & J_RET & API --> ERR
    BQ --> LS
    LOC <-->|"Parquet histórico / registro experimentos"| BQ & GCS
    GHA -->|"Despliegue selectivo por paths"| FBH & API & J_DAY & J_RET
```

---

### 2.2 Estructura del Monorepo Único (`nba-project-v2`) y Flujo CI/CD

Todo el código vive en un solo repositorio Git con flujo sencillo para un único desarrollador (**ramas `feature/*` → Pull Request con validaciones automáticas → merge a `main` → despliegue automático selectivo**):

```text
nba-project-v2/
├── .github/
│   └── workflows/
│       ├── ci.yml                     # PR check: Ruff, Mypy, Pytest (fixtures HTML + contratos), build frontend
│       ├── deploy-web-api.yml         # Push a main (paths: apps/**, packages/nba_core/contracts/**)
│       └── deploy-jobs-infra.yml      # Push a main (paths: jobs/**, packages/nba_core/**, infra/**)
├── packages/
│   └── nba_core/                      # Paquete Python 3.12 compartido (única fuente de verdad del dominio)
│       ├── scraping/                  # Scraper Basketball Reference (bref_player_id, retries, backoff, timeouts)
│       ├── features/                  # Transformadores sklearn puros (AdjustCols corregido, sin mutación in-place)
│       ├── ml/                        # Pipelines imblearn/sklearn sin leakage, métricas MVP, serialización segura
│       ├── postprocessing/            # Elegibilidad 65 partidos, clipping [0,1], normalización 2.6, votos y ranks
│       └── contracts/                 # Esquemas tipados (Pydantic / Pandera) y catálogo de metadatos de métricas
├── jobs/
│   ├── daily_pipeline/                # Cloud Run Job: scrape diario + inferencia + MERGE BigQuery + JSON GCS
│   └── annual_retrain/                # Cloud Run Job: vigilancia votos MVP + reentrenamiento + promoción automática
├── apps/
│   ├── api/                           # Cloud Run Service: FastAPI ligera (sirve snapshots cacheados y filtros tipados)
│   └── web/                           # Firebase Hosting: SPA React + TypeScript + Vite (ruta dinámica /:season)
├── notebooks/                         # Entorno ágil local (Marimo o Jupyter) conectado directamente a `nba_core`
├── scripts/
│   └── migrate_legacy_sql.py          # Importador determinista desde _legacy/sql-backups/mvpdb-20260627.sql
├── infra/                             # Terraform / OpenTofu (BigQuery, GCS, Cloud Run, Jobs, Scheduler, IAM WIF)
├── pyproject.toml                     # Workspace unificado con `uv` y lockfile determinista (`uv.lock`)
└── ARQUITECTURA_OBJETIVO.md
```

---

### 2.3 Modelo de Datos Canónico y Patrón *Materialized Read-Model*

#### A. Esquema analítico normalizado en BigQuery (`dataset: nba_mvp`)
Se sustituyen las antiguas tablas anchas anuales (`stats_predictions_YYYY`) por 5 tablas estables que no requieren `ALTER TABLE` al cambiar de temporada, de modelos o de columnas en Basketball Reference:

| Tabla BigQuery | Partición / Clustering | Clave lógica | Propósito y ventajas |
| :--- | :--- | :--- | :--- |
| `dim_players` | — / `player_id` | `player_id` (`bref_player_id`) | Catálogo canónico de jugadores con su identificador único de Basketball Reference (`jokicni01`, `gilgesh01`) y nombre de visualización (`player_name`), eliminando colisiones de homónimos. |
| `fact_daily_player_stats` | `snapshot_date` (día) / `season, player_id` | `(snapshot_date, player_id)` | Almacena las 22 features del modelo + estadísticas de contexto y rankings con nombres limpios en `snake_case` (más columna opcional `extra_stats JSON` para absorber cambios futuros de BR sin romper cargas). |
| `fact_daily_predictions` | `snapshot_date` (día) / `season, model_id` | `(snapshot_date, player_id, model_id)` | **Formato *LONG***: `model_id`, `model_version`, `pred_share_raw`, `pred_share_adj`, `pred_votes`, `pred_rank`, `is_eligible_65g`. Permite coexistir `RF`, `XGB`, `LGBMV2`, `ENS_V3` o cualquier nuevo modelo sin tocar el esquema ni el frontend. |
| `fact_historical_mvp_awards` | — / `season, player_id` | `(season, player_id)` | Dataset maestro de entrenamiento (`1982–presente`): estadísticas finales de temporada regular + `votes_won`, `max_votes` y target real `share`. |
| `ml_experiment_runs` | `created_at` (mes) / `season_cutoff, model_family` | `run_id` | Registro centralizado de experimentos ML (hiperparámetros JSON, ventana `val_df`, métricas de negocio MVP, URI del artefacto en GCS y flag `is_promoted`). |

#### B. Snapshots JSON precalculados en GCS para coste de lectura \$0 y latencia `< 100 ms`
Al finalizar la inserción diaria (~530 filas), `daily-pipeline` genera y sube a Cloud Storage `public_views/seasons_index.json` y `public_views/season_{YYYY}.json` (~150–300 KB comprimidos con la foto del último día y las series temporales de la temporada).
- El frontend estático carga en `< 100 ms` desde **Firebase Hosting / Cloudflare CDN**.
- Las lecturas de datos de temporada se sirven con `Cache-Control: public, max-age=3600, s-maxage=14400, stale-while-revalidate=86400`.
- **Impacto directo:** aunque un post de LinkedIn genere decenas de miles de visitas en pocas horas, **Cloudflare sirve las respuestas desde caché sin despertar contenedores ni escanear un solo byte en BigQuery**.

---

### 2.4 Diseño del Frontend y Experiencia de Usuario (Fase 1 Mejorada)

- **Tecnología:** SPA en **React + TypeScript + Vite** (estilizado limpio y responsive para móvil/escritorio, gráficos interactivos y tablas con ordenación/filtrado instantáneo en cliente sobre el snapshot JSON de la temporada).
- **Cero duplicación por temporada:** Una única vista dinámica `/:season` (manteniendo URLs limpias `/2023`, `/2024`, `/2025`, `/2026` y habilitando automáticamente `/2027` en cuanto exista en `seasons_index.json`).
- **Componentes reutilizables:**
  1. **Barra global de contexto:** Selector de temporada, selector de modelo base, fecha de última actualización (`YYYY-MM-DD`) y toggle `Top N candidatos` vs `Selección libre de jugadores`.
  2. **Gráfico evolutivo de la carrera MVP:** Serie temporal interactiva de `Share Ajustado`, `Share Crudo`, `Votos Predichos` y `Ranking`.
  3. **Matriz comparativa de modelos:** Compara todos los modelos activos de esa temporada frente al modelo de referencia con código semántico de colores y tolerancia numérica (`epsilon = 1e-4`) para evitar falsas diferencias float32/float64.
  4. **Explorador de estadísticas:** Selector multi-columna alimentado por un catálogo declarativo de metadatos (nombre legible, tooltip, formato `%` / decimal / entero) con *fallback* seguro si aparece una columna no catalogada (nunca `KeyError`).

---

### 2.5 Ciclo MLOps: Corrección Metodológica, Reentrenamiento Automático y Workbench Local

1. **Paridad exacta Train/Serving y eliminación de Data Leakage:**
   - Las 22 features seleccionadas y todas las transformaciones de Basketball Reference se mantienen en `packages/nba_core`, corrigiendo los defectos heredados (`['OBPM', 'BPM']` en `AdjustCols`, *clipping* de predicciones a `[0, 1]` y protección ante `sum_share == 0` en los primeros días de temporada).
   - Todo el preprocesamiento y el oversampling (`RandomOverSampler`) se empaquetan dentro de un `imblearn.pipeline.Pipeline`, de modo que durante `GroupKFold(groups=season)` el oversampling ocurre **exclusivamente dentro del fold de entrenamiento**, eliminando la fuga de datos entre folds y garantizando que inferencia aplique exactamente las mismas transformaciones aprendidas en *train*.
2. **Evaluación con métricas reales del dominio MVP (ventana `val_df` de últimas 6 temporadas):**
   - Además de `RMSE` / `MAE` / `R²` sobre `Share`, cada experimento evalúa métricas que reflejan la calidad real del ranking MVP: **Top-1 Hit Rate** (acierto del ganador), **NDCG@5**, **Correlación de Spearman en contenders** y **MAE de votos tras postprocesado (`Share_Adj`)**.
3. **Serialización segura sin `pickle.loads`:**
   - Boosters exportados en formato nativo (`.ubj` en XGBoost, `.txt` en LightGBM) y modelos/pipelines Scikit-Learn en **`skops`**, referenciados por un manifiesto atómico `models/registry.json` en GCS con hashes `SHA-256`, versión y contrato de features.
4. **Reentrenamiento anual 100% automático tras las votaciones oficiales:**
   - `Cloud Scheduler 2` despierta semanalmente en mayo–junio al Cloud Run Job `annual-retrain`.
   - Cuando Basketball Reference publica la tabla oficial `#mvp` en `awards_{season}.html` y dicha temporada aún no está registrada en `fact_historical_mvp_awards`, el job ingiere los resultados reales, evalúa las familias de modelos activas sobre la nueva ventana de validación de 6 temporadas, verifica los *quality gates* mínimos, reentrena incluyendo la última temporada, guarda métricas en `ml_experiment_runs` (BigQuery) y publica la nueva generación en `models/registry.json`.
5. **Workbench local ágil para experimentación:**
   - Carpeta `notebooks/` ejecutada localmente con `uv` (compatible con notebooks reactivos **Marimo** o **Jupyter**). Importa directamente `packages/nba_core`, trabaja en milisegundos sobre el Parquet histórico local (`< 4 MB`) para probar nuevas features o modelos, y permite subir los resultados prometedores a `ml_experiment_runs` con una sola función.

---

### 2.6 Gobierno FinOps, Seguridad y Observabilidad

- **Presupuesto dentro del *Always-Free Tier* (~\$0,00 – \$0,30 USD/mes):**
  - Todos los servicios regionales se fijan en **`us-east1`** (elegible para los `5 GiB` gratuitos de GCS Standard y sin tráfico inter-regional).
  - Consumo estimado frente a límites gratuitos mensuales de GCP ([Google Cloud Free Tier](https://cloud.google.com/free/docs/free-cloud-features)): Cloud Run `< 1%` de `180.000` vCPU-s; GCS `< 2%` de `5 GiB`; BigQuery `< 1%` de `10 GiB` / `1 TiB`; Cloud Scheduler `2` de `3` jobs gratuitos; Artifact Registry `< 0,5 GiB` con política automática de limpieza (`cleanup policies` conservando solo las últimas 2 imágenes por servicio).
  - Los **\$10 USD/mes** de créditos de **Google AI Pro** quedan completamente libres como margen o para futuras funcionalidades opcionales con Gemini API.
  - Se configuran etiquetas (`app=nba-mvp`, `env=prod`) y **alertas de presupuesto en Cloud Billing** en **\$1, \$3 y \$5 USD**, más Lifecycle Policy de `60 días` en GCS Standard para los HTML crudos de depuración.
- **Seguridad y gestión de errores:**
  - **Keyless CI/CD:** GitHub Actions despliega mediante **Workload Identity Federation (OIDC)** sin claves JSON estáticas; cuentas de servicio separadas con mínimo privilegio (`nba-etl-sa`, `nba-retrain-sa`, `nba-api-sa`).
  - **Fallos visibles:** Si falla el scraping o una validación de esquema Pandera/Pydantic, el Cloud Run Job devuelve `exit code != 0`, registra JSON estructurado en **Cloud Logging** y **Google Cloud Error Reporting** envía alerta automática por email, mientras la web sigue sirviendo intacto el último `season_YYYY.json` válido.
- **Tracking de visitas web:**
  - **Cloudflare Web Analytics** activo en `nba-mvp-prediction.xyz` (gratis, sin cookies ni banners RGPD, mide visitas reales, países, rutas y picos procedentes de LinkedIn incluso con caché CDN), complementable opcionalmente con GA4 exportado gratis a BigQuery + panel unificado en **Looker Studio**.

*(Nota de diseño: quedaron descartadas durante la fase de evaluación la variante Zero-DB solo con DuckDB/Parquet sin BigQuery —por menor integración SQL/Looker Studio— y la variante con Cloud SQL PostgreSQL + MLflow en Cloud Run —por el sobrecoste fijo de ~\$10–\$13/mes de Cloud SQL frente a \$0 en BigQuery).*

---

## 3. Plan de Transición Directa (*Clean Cutover Offline*)

Dado que **la aplicación legacy no se encuentra actualmente en servicio**, el backup completo ya está consolidado en `_legacy/sql-backups/mvpdb-20260627.sql` y `cloud-run-db-backup` ya no se utiliza, **no es necesario ejecutar fases de parcheo legacy, *Shadow Dual-Run* ni ventanas de convivencia sin caída**. La transición se simplifica a una **construcción limpia y carga directa desde el backup**:

```mermaid
flowchart LR
    P1["Fase 1: Limpieza GCP Legacy (FinOps inmediato)"] --> P2["Fase 2: Monorepo + CI/CD WIF + nba_core"]
    P2 --> P3["Fase 3: Infra Serverless + Migración mvpdb-20260627.sql"]
    P3 --> P4["Fase 4: Modelos V2 sin Leakage + Cloud Run Jobs"]
    P4 --> P5["Fase 5: UI React + FastAPI + DNS Cloudflare"]
```

### Fase 1 — Decomisión inmediata de recursos legacy en GCP (Ahorro desde el Día 1)
1. **Verificación previa de artefactos en nube:** Confirmar que tienes en local (o en un bucket de archivo) el dataset histórico de entrenamiento más reciente de Google Drive (`stats_1982_to_2025.pkl`) si deseas evitar re-scrapear `1982–2025` desde cero (aunque `nba_core` podrá regenerarlo con `bref_player_id`).
2. **Apagado y borrado de recursos con coste:** Eliminar la VM de Compute Engine junto con **sus discos persistentes e IPs estáticas reservadas**, borrar los servicios antiguos de Cloud Run (`data-getter` y `nba-db-backup-function`), sus triggers de Cloud Scheduler / Pub/Sub y limpiar imágenes antiguas en `gcr.io`.

### Fase 2 — Fundación del Monorepo `nba-project-v2`, CI/CD y `packages/nba_core`
1. Inicializar la estructura del monorepo con `uv` (`Python 3.12`), linters/tests (`ruff`, `mypy`, `pytest`) y GitHub Actions conectado a GCP mediante **Workload Identity Federation**.
2. Implementar `packages/nba_core` (scraper con extracción de `bref_player_id`, transformadores de las 22 features corregidos, reglas de postprocesamiento con *clipping* `[0, 1]` y tests automatizados sobre fixtures HTML reales de Basketball Reference).

### Fase 3 — Infraestructura Serverless (`us-east1`) y Migración Histórica (`2023–2026`)
1. Provisionar con Terraform (`infra/`) el dataset `nba_mvp` en BigQuery, el bucket unificado en Cloud Storage (`us-east1`, Object Versioning activo, Lifecycle 60d en `bronze_html/`), Artifact Registry (con política de retención de 2 imágenes) y cuentas de servicio IAM.
2. Ejecutar `scripts/migrate_legacy_sql.py` leyendo directamente `_legacy/sql-backups/mvpdb-20260627.sql`:
   - Parsea los bloques `COPY` de `stats_predictions_2023`, `2024`, `2025` y `2026` (`292.127` filas).
   - Mapea cada jugador a su `bref_player_id` cruzando contra el catálogo oficial por temporada/equipo.
   - Normaliza tanto los modelos v1 (`RF`, `ENS`, `XGB` en 2023–2024) como los v2 (`LGBMV2`, `RFV2`, `XGBV2` en 2025–2026) al esquema *LONG* de `fact_daily_predictions` y carga `fact_daily_player_stats`.
   - Genera los ficheros estáticos `public_views/season_{2023..2026}.json` en GCS para consumo inmediato de la nueva web.

### Fase 4 — Reentrenamiento Base V2 y Despliegue de Cloud Run Jobs
1. Construir/actualizar el dataset histórico `1982–2026` con `bref_player_id`, entrenar los modelos V2 con el pipeline unificado sin *data leakage*, registrar métricas base en `ml_experiment_runs` y publicar los artefactos seguros (`.ubj`, `.txt`, `.skops`) + `models/registry.json` en GCS.
2. Desplegar `jobs/daily_pipeline` y `jobs/annual_retrain` en **Cloud Run Jobs**, configurar sus 2 tareas en **Cloud Scheduler** y verificar idempotencia (`MERGE` doble sin duplicados) y alertas de **Cloud Error Reporting**.

### Fase 5 — Despliegue Web (`apps/web` + `apps/api`), DNS Cloudflare y Archivado GitHub
1. Desplegar `apps/api` (FastAPI) en Cloud Run y `apps/web` (React + TypeScript) en Firebase Hosting.
2. Configurar el dominio personalizado `nba-mvp-prediction.xyz` en Firebase Hosting / Cloudflare (validación inicial DNS, modo TLS **Full (strict)**, activación de proxy CDN y **Cloudflare Web Analytics**).
3. Marcar los 4 repositorios antiguos en GitHub como *Archived (Read-Only)* apuntando al nuevo monorepo.

---

## 4. Architecture Decision Records (ADRs)

### ADR-001: Consolidación de los 4 repositorios en un Monorepo único con paquete compartido `nba_core`
- **Estado:** **Aceptada**
- **Contexto:** La separación en 4 repositorios (`app-gcp`, `data-getter`, `modelling`, `cloud-run-db-backup`) provocó triple copia divergente de módulos de scraping/preprocesado, *train/serving skew* (`AdjustCols` ausente en producción), contratos implícitos frágiles entre columnas SQL y diccionarios UI, y 4 versiones distintas de Python (`3.8`, `3.10`, `3.11`, `3.12`). El proyecto es desarrollado por una única persona mediante ramas `feature/*` y `main`.
- **Decisión:** Unificar todo el código de dominio, pipelines batch, notebooks de experimentación, API, frontend e infraestructura (Terraform + GitHub Actions) en un único monorepo (`nba-project-v2`), extrayendo la lógica compartida al paquete interno `packages/nba_core` gestionado con `uv` (`Python 3.12`) y desplegando selectivamente por rutas modificadas (`paths`) en GitHub Actions.
- **Alternativas descartadas:** Mantener polyrepo publicando paquetes privados en Artifact Registry (sobrecoste innecesario de versionado para un único desarrollador).
- **Consecuencias:** (+) Paridad garantizada entre entrenamiento, inferencia y contratos de API en cada PR; (+) entorno local reproducible con un comando; (−) requiere filtros `paths` en GitHub Actions para aislar despliegues.

---

### ADR-002: Cómputo 100% Serverless *Scale-to-Zero* y eliminación de la VM Compute Engine
- **Estado:** **Aceptada**
- **Contexto:** Proyecto personal de tráfico bajo con picos puntuales (LinkedIn), sin requisitos de alta disponibilidad crítica ni latencia sub-milisegundo, donde la prioridad es minimizar costes en Google Cloud. Mantener una VM 24/7 con 5 contenedores Docker para 1 actualización diaria desperdicia presupuesto y exige mantenimiento de SO y certificados TLS.
- **Decisión:** Eliminar definitivamente la VM de Compute Engine, Nginx y Certbot, adoptando **Firebase Hosting** para el frontend estático (CDN global y SSL automático), **Cloud Run Services** (`min-instances=0`, `max-instances=2`) para la API y **Cloud Run Jobs** disparados por **Cloud Scheduler** para las cargas batch diarias y anuales en `us-east1`.
- **Alternativas descartadas:** Mantener una VM pequeña `e2-micro` con Docker Compose (mantenimiento manual de SO/SSL/discos y RAM insuficiente para Postgres + MLflow + Web) o GKE Autopilot (complejidad y coste excesivos).
- **Consecuencias:** (+) Coste de cómputo **\$0,00/mes** dentro del *Always-Free Tier*; (+) cero administración de servidores o renovación Certbot; (−) *cold start* puntual en llamadas API no cacheadas (mitigado por Firebase Hosting + caché CDN de los JSON de temporada).

---

### ADR-003: Almacenamiento analítico Serverless (BigQuery + Parquet/JSON en GCS) con esquema *LONG* y retirada de `cloud-run-db-backup`
- **Estado:** **Aceptada**
- **Contexto:** El volumen de 4 temporadas es de `292.127` filas (~10–15 MB en Parquet) con 1 escritura diaria (~530 filas). Las tablas anchas anuales en PostgreSQL (`stats_predictions_YYYY`, ~148 columnas con renombrado `UPPER/#`) se rompían ante cambios de columnas en Basketball Reference o rotación de modelos, exigían un servicio externo de `pg_dump` diario (172 MiB) y en GCP una instancia Cloud SQL cuesta ~\$9–\$11/mes sin capa gratuita permanente.
- **Decisión:**
  1. Utilizar **BigQuery** (dentro de sus `10 GiB` y `1 TiB/mes` gratuitos) como almacén SQL canónico con tablas particionadas estables y predicciones en formato ***LONG*** (`snapshot_date, season, player_id, model_id, pred_share_raw, pred_share_adj, pred_votes, pred_rank`).
  2. Materializar en cada ejecución diaria snapshots compactos `public_views/season_YYYY.json` (y respaldos Parquet) en **Cloud Storage** (con *Object Versioning* activo) para lectura web directa sin escanear BigQuery por cada visitante.
  3. Eliminar por completo `cloud-run-db-backup`.
- **Alternativas descartadas:** Cloud SQL for PostgreSQL (coste fijo mensual injustificado), DuckDB/Parquet sin BigQuery (menor integración directa con SQL en consola GCP y Looker Studio) y mantener tablas anchas por temporada.
- **Consecuencias:** (+) Añadir nuevos modelos o temporadas no requiere tocar el esquema SQL ni la UI; (+) coste ~\$0/mes e integración nativa con Looker Studio; (−) escrituras orientadas a lotes diarios (`MERGE`), adecuadas para el patrón real del sistema.

---

### ADR-004: Frontend desacoplado en React + TypeScript con ruta dinámica por temporada y caché Edge en Cloudflare
- **Estado:** **Aceptada**
- **Contexto:** El frontend legacy en Dash (`Python 3.8`, 1 worker Gunicorn) duplicaba 1.500 líneas en 4 archivos (`season_2023..2026.py`), ejecutaba hasta 6 queries sin caché por vista y contenía vulnerabilidades de Inyección SQL por f-strings. Se busca mantener la información funcional de cada temporada en Fase 1 mejorando notablemente UX, interacción y reutilización de componentes.
- **Decisión:** Construir una SPA modular en **React + TypeScript + Vite** alojada en **Firebase Hosting** bajo el dominio `nba-mvp-prediction.xyz` en **Cloudflare**, con una única ruta parametrizada `/:season` alimentada por los snapshots cacheados y endpoints tipados de **FastAPI**.
- **Alternativas descartadas:** Refactorizar sobre Dash/Gunicorn (mantiene dependencia de servidor Python activo en cada clic e impide servir la app desde CDN estática).
- **Consecuencias:** (+) Eliminación total de SQL Injection; (+) apertura automática de nuevas temporadas sin duplicar archivos; (+) carga instantánea (`< 100 ms`) y absorción gratuita de picos de visitas desde LinkedIn.

---

### ADR-005: Rediseño metodológico del Pipeline ML — Identidad por `bref_player_id`, paridad Train/Serving, fin del Data Leakage y reentrenamiento anual automático
- **Estado:** **Aceptada**
- **Contexto:** Se detectó *data leakage* en validación cruzada (oversampling antes de `cv=10` aleatorio), *train/serving skew* (`AdjustCols` omitido en inferencia y con typo `'OBPM, BPM'`), colisiones de homónimos por identificar jugadores solo por nombre `"PLAYER"`, y alta fricción manual al reentrenar notebooks en Colab/Drive al final de cada temporada.
- **Decisión:**
  1. Extraer y utilizar el identificador único de Basketball Reference (`bref_player_id`) como clave primaria de jugador en todo el pipeline de datos y modelos.
  2. Encapsular preprocesamiento y oversampling dentro de un único `imblearn.pipeline.Pipeline`, evaluado con `GroupKFold(groups=season)` y una ventana móvil uniforme de validación de las **últimas 6 temporadas**, midiendo métricas reales del ranking MVP (`Top-1 Hit Rate`, `NDCG@5`, `Spearman Rank` en contenders, `MAE Share_Adj`) e incluyendo *clipping* `[0, 1]`.
  3. Automatizar el reentrenamiento anual post-votaciones mediante el Cloud Run Job `annual-retrain` (programado en mayo–junio) con *quality gates*, complementado con `notebooks/` locales sobre `nba_core` para experimentación ágil.
- **Alternativas descartadas:** Mantener ejecución manual en Google Colab acoplada a archivos en Google Drive.
- **Consecuencias:** (+) Métricas de validación reales y comparables; (+) actualización automática de modelos cada post-temporada sin intervención manual; (+) ausencia total de colisiones por nombres repetidos.

---

### ADR-006: Fin de `pickle.loads` arbitrario y del servidor MLflow 24/7 — Serialización segura con manifiesto y tracking ligero en BigQuery/GCS
- **Estado:** **Aceptada**
- **Contexto:** `pickle.loads` sobre todos los objetos de un bucket GCS implicaba riesgo de ejecución arbitraria de código y fragilidad extrema ante cambios de versión de Python/librerías; mientras que el servidor MLflow 24/7 en la VM exigía un segundo Postgres permanente y dejó expuesta `/mlflow/api/` sin autenticación.
- **Decisión:** Serializar modelos únicamente en formatos seguros y portables (`.ubj` para XGBoost, `.txt` para LightGBM, `.skops` para Scikit-Learn) gobernados por un manifiesto versionado `models/registry.json` con hashes `SHA-256` en GCS, y registrar los experimentos en la tabla `ml_experiment_runs` de BigQuery + artefactos en GCS (visualizables en Looker Studio o desde notebooks locales sin servidor público 24/7).
- **Alternativas descartadas:** Mantener un servidor MLflow público permanente.
- **Consecuencias:** (+) Cero superficie de ataque pública en el sistema de tracking; (+) coste \$0/mes; (+) despliegues inmunes a roturas silenciosas de `pickle`.

---

### ADR-007: Transición por Migración Offline Directa (*Clean Cutover*) desde Backup SQL y Decomisión Inmediata del Legacy
- **Estado:** **Aceptada**
- **Contexto:** La aplicación legacy no está actualmente operativa en servicio, `cloud-run-db-backup` ya no se utilizará y todos los datos históricos a preservar (`2023–2026`, `292.127` filas) están ya respaldados de forma íntegra en `_legacy/sql-backups/mvpdb-20260627.sql`. Diseñar mecanismos de *Strangler Fig* o *Shadow Dual-Run* en paralelo contra una v1 inactiva añadiría trabajo y costes en GCP sin aportar ningún beneficio.
- **Decisión:**
  1. Desmantelar de inmediato los recursos legacy activos en GCP (VM Compute Engine, discos, IPs, servicios/funciones antiguas y schedulers) para reducir el gasto a cero desde el inicio.
  2. Construir directamente la plataforma V2 en el monorepo `nba-project-v2` y poblar el histórico (`2023–2026`) ejecutando un script determinista de migración (`scripts/migrate_legacy_sql.py`) a partir de `mvpdb-20260627.sql` hacia BigQuery y los snapshots JSON/Parquet de GCS.
  3. Conectar directamente el dominio `nba-mvp-prediction.xyz` en Cloudflare a la nueva arquitectura V2 una vez validada, y archivar los 4 repositorios antiguos en GitHub como *Read-Only*.
- **Alternativas descartadas:** *Strangler Fig* incremental o *Shadow Dual-Run* en convivencia con la infraestructura legacy (innecesarios al no estar la aplicación actual en servicio).
- **Consecuencias:** (+) Transición mucho más rápida, simple y sin coste de infraestructura duplicada; (+) eliminación inmediata del gasto de la VM legacy; (−) el script `migrate_legacy_sql.py` debe incluir validaciones exhaustivas de conteo y reconciliación por temporada al ser `mvpdb-20260627.sql` la única fuente histórica de las predicciones diarias `2023–2026`.

---

### ADR-008: Gestión explícita de errores, autenticación CI/CD sin claves (*Keyless WIF*) y analítica web sin cookies
- **Estado:** **Aceptada**
- **Contexto:** El sistema anterior ocultaba excepciones devolviendo `HTTP 204 OK`, usaba credenciales estáticas y carecía de analítica de visitas.
- **Decisión:**
  1. Propagar fallos reales con códigos de salida `!= 0` en los Cloud Run Jobs, logs JSON estructurados en **Cloud Logging** y alertas automáticas por email con **Google Cloud Error Reporting**, manteniendo en la web el último snapshot válido con su fecha visible.
  2. Autenticar GitHub Actions contra GCP mediante **Workload Identity Federation (OIDC)** sin claves JSON y usar cuentas de servicio IAM de mínimo privilegio.
  3. Medir el tráfico y referrers (LinkedIn) con **Cloudflare Web Analytics** en `nba-mvp-prediction.xyz` sin cookies (y opcionalmente GA4 → BigQuery).
- **Alternativas descartadas:** Claves JSON de Service Account en GitHub Secrets y silenciamiento de errores en el job diario.
- **Consecuencias:** (+) Notificación inmediata ante cambios en el HTML de Basketball Reference; (+) postura de seguridad moderna a coste \$0; (+) visibilidad clara de visitas sin degradar la experiencia con banners de cookies.
