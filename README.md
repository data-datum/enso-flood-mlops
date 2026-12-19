# ENSO & Paraná River 15-Day Probabilistic Flood Early-Warning MLOps Pipeline

[![Daily ENSO Flood Forecast Pipeline](https://github.com/data-datum/enso-flood-mlops/actions/workflows/daily_forecast.yml/badge.svg)](https://github.com/data-datum/enso-flood-mlops/actions/workflows/daily_forecast.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-Quantile-success.svg)
![DuckDB](https://img.shields.io/badge/DuckDB-Feature%20Store-FFF000.svg)
![MLflow](https://img.shields.io/badge/MLflow-Registry-0194E2.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)

An end-to-end **MLOps & Operational Hydrology** system delivering **15-day multi-horizon probabilistic river-level forecasts** (`P10`, `P50`, `P90`) for key gauging stations along the Upper and Middle **Paraná River basin** in Argentina, dynamically coupled with the **El Niño–Southern Oscillation (ENSO / ONI)** climate regime.

---

## Problem Statement & Domain Context

Flooding along the Paraná River basin exhibits strong non-linear memory driven by upstream rainfall accumulation and low-frequency ocean-atmosphere teleconnections (**ENSO**). Deterministic point forecasts fail to capture tail risk during **El Niño** phases, while static alert thresholds cause either late evacuations or excessive false alarms during **Neutral / La Niña** years.

This system bridges operational hydrology and production MLOps by:
1. Predicting full **15-day predictive distributions** (`P10`, `P50`, `P90`) and threshold exceedance probabilities (`flood_prob`) for each station and lead time ($h = +1 \dots +15$ days).
2. Adapting decision thresholds dynamically according to the active **Oceanic Niño Index (ONI)** phase.
3. Automating daily ingestion, feature engineering, shadow model evaluation, data drift monitoring, REST serving, and alerting.

---

## System Architecture

```text
[INA Hydrometric API + Open-Meteo 15d Precipitation Forecast + NOAA ONI Index]
                                │
                                ▼
                src/ingestion/fetch_hydro.py
            (Daily API pull + Pandera data contracts)
                                │
                                ▼
       DuckDB / MotherDuck Feature Store (feature_store_daily)
            ├── River stage dynamics (24h/48h/7d diffs, 7d rolling mean)
            ├── Accumulated rainfall (3d, 7d, 15d, 30d)
            └── ENSO regime features (oni_index, oni_trend_90d, is_el_nino)
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
[Shadow Eval & Drift Monitor]               [15-Day Quantile Inference]
 DagsHub MLflow (@champion / @shadow)        src/inference/predict_15d.py
 Retrospective MAE & Pinball Loss            LightGBM Quantile (P10/P50/P90)
 30d PSI Feature Drift Check                          │
          │                                           ▼
          │                                  Cascade Alerting Engine
          └─────────────────────┬──────────── src/inference/alerts.py
                                ▼           (ENSO Regime + PNA Stages)
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
       Telegram Alert Bot           FastAPI Service & Metrics
    (Automated 15d Bulletins)        ├── GET /health
                                     ├── GET /forecast/{station_id}
                                     ├── GET /alerts/latest
                                     └── GET /metrics (Prometheus)
```


## Repository Structure

```text
enso-flood-mlops/
├── .github/
│   └── workflows/
│       ├── bootstrap_train.yml     # Manual MotherDuck init, backfill & training (Python 3.12)
│       └── daily_forecast.yml      # Automated daily cron execution (16:00 UTC / 13:00 AR)
├── src/
│   ├── api/
│   │   └── main.py                 # FastAPI service (/health, /forecast, /alerts/latest, /metrics)
│   ├── common/
│   │   ├── db.py                   # DuckDB local / MotherDuck connection factory
│   │   ├── ml_utils.py             # MLflow tracking URI configuration (local / DagsHub)
│   │   └── time_utils.py           # Argentina timezone helpers (America/Argentina/Buenos_Aires)
│   ├── db/
│   │   └── init_db.py              # Schema initialization & station metadata seed
│   ├── features/
│   │   └── build_features.py       # Polars/DuckDB feature store & 15d inference matrix
│   ├── flows/
│   │   └── daily_pipeline.py       # Unified daily end-to-end MLOps orchestrator
│   ├── inference/
│   │   ├── alerts.py               # ENSO-adaptive threshold logic & Telegram alert formatter
│   │   └── predict_15d.py          # Multi-horizon P10/P50/P90 inference & flood probability
│   ├── ingestion/
│   │   ├── backfill_history.py     # Historical ERA5 + INA + ONI backfill
│   │   ├── contracts.py            # Pandera schemas & quarantine handling
│   │   ├── fetch_enso.py           # NOAA ONI index connector
│   │   ├── fetch_hydro.py          # Daily weather + INA hydrometric ingestion
│   │   └── fetch_ina.py            # Instituto Nacional del Agua (INA) API connector
│   └── models/
│       ├── backtest.py             # Expanding-window CV & probabilistic metrics
│       ├── evaluate_shadow.py      # Retrospective evaluation & @shadow -> @champion promotion
│       ├── features_config.py      # Shared feature & quantile configuration
│       └── train.py                # Quantile LightGBM training & MLflow registry promotion
├── .dockerignore
├── .env.example
├── .gitattributes
├── .gitignore
├── Dockerfile
├── pyproject.toml
└── README.md
```


## Quickstart & Deployment

### 1. Local Installation

```bash
git clone https://github.com/data-datum/enso-flood-mlops.git
cd enso-flood-mlops
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e .
cp .env.example .env       # Configure local or MotherDuck/DagsHub/Telegram credentials
```

### 2. Bootstrap (First-Time Setup)

Initialize schema, backfill 3 years of history, build features, and register the initial `@champion` model:

```bash
python -m src.db.init_db
python -m src.ingestion.backfill_history --years-back 3
python -m src.features.build_features
python -m src.models.train --alias champion
```

In production (GitHub Actions + MotherDuck + DagsHub), trigger the **Bootstrap MotherDuck & Train Model (DagsHub)** workflow manually from the *Actions* tab.

### 3. Run the Daily End-to-End Pipeline

Executes daily ingestion, feature store update, freshness checks, retrospective shadow scoring, 30-day PSI drift monitoring, 15-day quantile inference, and alert evaluation:

```bash
python -m src.flows.daily_pipeline
```

### 4. Launch the FastAPI Service

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Or with Docker:

```bash
docker build -t enso-flood-api .
docker run --env-file .env -p 8000:8000 enso-flood-api
```

- Swagger UI: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/health
- Latest Alerts JSON: http://127.0.0.1:8000/alerts/latest
- Unified History + 15d Forecast JSON: http://127.0.0.1:8000/series/AR_COR_001
- Stations Overview JSON: http://127.0.0.1:8000/overview
- Prometheus Metrics: http://127.0.0.1:8000/metrics

### 5. Monitoring Stack (Prometheus + Grafana)

Launch FastAPI, Prometheus, and Grafana with pre-provisioned datasources (`Prometheus` + `Infinity`) and the 15-day hydrological dashboard:

```bash
docker compose up -d --build
```

- **Grafana Dashboard**: http://localhost:3000 (default credentials: `admin` / `admin`, configurable via `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD` in `.env`)
- **Prometheus UI**: http://localhost:9090
- **FastAPI Docs**: http://localhost:8000/docs

The stack works with both `DB_BACKEND=local` (mounting `./data:/app/data`) and `DB_BACKEND=motherduck` (configured in `.env`).

To stop the stack:

```bash
docker compose down
```

#### Alternative: Native Windows (without Docker)

If Docker Desktop / WSL2 virtualization is not enabled, run the portable Windows stack directly:

```powershell
.\monitoring\start_local.ps1
```

This downloads portable Prometheus + Grafana binaries into `.monitoring_bin/` (gitignored), installs the Infinity plugin, and starts FastAPI (`:8000`), Prometheus (`:9090`), and Grafana (`:3000`). Stop all three services with:

```powershell
.\monitoring\stop_local.ps1
```

#### Production Deployment (FastAPI Cloud + Grafana Cloud Free)

For a zero-cost production setup (FastAPI on Render/Cloud Run protected by `X-API-Key` + daily metric push from GitHub Actions to Grafana Cloud + importable dashboard `monitoring/grafana/dashboards/enso_flood_dashboard_cloud.json`), follow [monitoring/DEPLOY_GRAFANA_CLOUD.md](monitoring/DEPLOY_GRAFANA_CLOUD.md).




