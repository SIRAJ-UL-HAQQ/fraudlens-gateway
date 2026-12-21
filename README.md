# FraudLens Gateway

[![CI Pipeline](https://github.com/SIRAJ-UL-HAQQ/fraudlens-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/SIRAJ-UL-HAQQ/fraudlens-gateway/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.13.5-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.3-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

**FraudLens Gateway** is an explanation-reliable financial fraud detection gateway engineered for extreme class imbalance. It combines calibrated **XGBoost** scoring, four deterministic banking heuristic rules, and **real-time TreeSHAP explanation-stability verification** across independently trained replicate models—routing every transaction in **~39 ms** while persisting an immutable PostgreSQL audit trail.

Rather than blindly blocking customers on single-model "black-box" alerts, FraudLens Gateway checks whether five replicate models agree on the top-5 driving features behind a high-risk alert. Any high-risk prediction with an **Unstable** explanation is automatically diverted to **Analyst Review**.

---

## At a Glance

| Dimension | Verified Result |
| :--- | :--- |
| **Dataset** | PaySim — `6,362,620` transactions, `8,213` frauds (`0.1291%` prevalence), 743 hourly steps (strict chronological split) |
| **Deployed Model** | XGBoost (`class_weight`, `scale_pos_weight=10`, Variant B 11 features) — **Test PR-AUC `0.9907`**, **Recall `94.46%`**, **F1 `0.9437`** |
| **SHAP Stability Guardrail** | Top-$k = 5$ overlap $\ge 0.80$ ($\ge 4/5$ features on average) across $R = 5$ replicates (random chance pass rate: `0.0012%`) |
| **Gateway Routing (Variant B)** | **`95.92%`** combined fraud recall with **`2.04` alerts/hr** (`0.026%` of legitimate traffic) — down from `239.05`/hr under unconstrained rules |
| **Real-Time Latency (NFR-1 / NFR-4)** | **`39.13 ms`** client $p_{50}$ (**`26.75 ms`** server $p_{50}$, **`9x`** TreeExplainer caching speedup); **`0.0%`** requests > 2,000 ms across 10-user load tests |
| **Verification & CI** | 4-job GitHub Actions CI (Postgres backend tests ≥85% coverage, ML sync tests, 17 Vitest suites, Docker smoke tests) + `1e-6` offline-online parity |

---

## How the Decision Gateway Works

Every incoming transaction is evaluated by three layers in a single pipeline (`backend/app/services/scoring.py`):

1. **Deterministic Heuristic Rules (`rules.py`)** — Four domain rules checked unconditionally and recorded for audit:
   - `ORIGIN_ACCOUNT_DRAINED`: `TRANSFER`/`CASH_OUT`, `old_balance_orig > 0`, `new_balance_orig == 0`, and `amount >= 0.90 * old_balance_orig`.
   - `LARGE_TRANSFER_AMOUNT`: `TRANSFER`/`CASH_OUT` with `amount >= 200,000`.
   - `DEST_BALANCE_INCONSISTENCY`: `TRANSFER`/`CASH_OUT` to a customer account (`name_dest` starting with `C`) where `|(new_balance_dest - old_balance_dest) - amount| > 0.01`.
   - `VERY_HIGH_AMOUNT_FOR_TYPE`: `amount` exceeding type-specific ceilings (`TRANSFER: 500k`, `CASH_OUT: 300k`, `PAYMENT: 50k`, `DEBIT: 10k`, `CASH_IN: 500k`).
2. **ML Inference + Cached Replicate TreeSHAP (`explainer.py`)** — Scores the raw 9-column PaySim payload through a self-contained `sklearn.pipeline.Pipeline`, computes exact TreeSHAP attributions on the main model + 5 replicate models (pre-built once at startup; `KernelExplainer` is strictly prohibited), and classifies explanation reliability as **`Stable`** or **`Unstable`** (failing closed to `Unstable` on any replicate error).
3. **Variant B Score-Gated Routing (`route_decision`)** — Let `candidate_high_risk = (risk_score >= t_high) OR (len(rule_flags) > 0 AND risk_score >= t_review)` where validation-calibrated thresholds for `class_weight` are **`t_review = 0.9557`** and **`t_high = 0.9712`**:

| Condition | `Stable` Explanation | `Unstable` Explanation |
| :--- | :---: | :---: |
| `candidate_high_risk` is True | **`High Risk`** | **`Analyst Review`** *(guardrail)* |
| `t_review <= risk_score < t_high` (no rules) | **`Analyst Review`** | **`Analyst Review`** |
| `risk_score < t_review` (even with rule flags) | **`Low Risk`** | **`Low Risk`** *(flags logged, never escalate)* |

---

## System Architecture

![Architecture Diagram](docs/architecture-diagram.png)

```mermaid
flowchart LR
    subgraph Offline["Offline ML Pipeline (ml/src/)"]
        Raw["PaySim CSV (6.36M rows)"] --> Split["Chronological Split (1-520 / 521-595 / 596-743)"]
        Split --> Train["10:1 Train Subsample + Optuna + 3 Strategies"]
        Train --> Bundle["Artifact Bundle (manifest.json + model.joblib + 5 replicates)"]
        Train --> Reports["Canonical Reports (ml/reports/*.json & MODEL_CARD.md)"]
    end

    subgraph Runtime["Docker Compose Stack (fraudlens-net)"]
        Analyst["Fraud Analyst Browser"] --> Nginx["Frontend Container (React 18 SPA + Nginx Proxy :5173)"]
        Nginx -->|"/api/* & /health"| API["Backend Container (FastAPI + Uvicorn :8000)"]
        API --> Domain["Rules + ScoringService + Cached TreeSHAP + Variant B Router"]
        Bundle -.->|"Read-only mount (:ro)"| Domain
        Reports -.->|"Optional mount"| API
        Domain --> PG["PostgreSQL 16 (Append-Only Audit Ledger)"]
    end
```

### Repository Layout

```text
fraudlens-gateway/
├── .github/workflows/ci.yml        # 4-job CI: backend (Postgres, >=85% cov), ml, frontend, docker smoke
├── backend/
│   ├── alembic/                    # Database migrations (transactions & analyst_reviews)
│   ├── app/
│   │   ├── main.py                 # FastAPI lifespan, CORS, latency middleware, /health, 503 handlers
│   │   ├── api/routes.py           # Versioned /api/v1 endpoints (auth, predict, transactions, review, metrics, export)
│   │   ├── core/
│   │   │   ├── auth.py             # Startup bcrypt hashing, constant-time verify, HS256 JWT dependency
│   │   │   └── config.py           # pydantic-settings + production secret fail-fast validation
│   │   ├── models/
│   │   │   ├── schemas.py          # API contract source of truth (Pydantic v2)
│   │   │   └── manifest.py         # Strict ML artifact contract validator (extra="forbid")
│   │   ├── services/
│   │   │   ├── scoring.py          # Artifact loading, startup self-test, Variant B routing, stub mode
│   │   │   ├── explainer.py        # Pre-built cached TreeSHAP / LinearExplainer & replicate stability
│   │   │   ├── rules.py            # 4 deterministic PaySim heuristic rules
│   │   │   └── metrics.py          # Live operational telemetry + offline benchmark aggregation
│   │   ├── db/
│   │   │   ├── models.py           # SQLAlchemy 2 ORM + before_update/before_delete immutability listeners
│   │   │   ├── repository.py       # Repository abstraction, CSV formula sanitizer, ReportLab PDF export
│   │   │   └── session.py          # Engine, SessionLocal, SELECT 1 health probe
│   │   └── tests/                  # 10 pytest suites (auth, contract, db_down, explainer, immutability, lifespan, etc.)
│   ├── Dockerfile                  # Multi-stage Python 3.13.5-slim (xgboost-cpu swap, non-root appuser)
│   └── entrypoint.sh               # Runs `alembic upgrade head` then `exec uvicorn`
├── ml/
│   ├── src/
│   │   ├── load_data.py            # Chronological splitter & EDA generator
│   │   ├── features.py             # PaySimFeaturePreprocessor (Variant B 11 features; bundled in pipeline)
│   │   ├── imbalance_strategies.py # 10:1 train subsampling + none / class_weight / smote_enn
│   │   ├── stage1_tuning.py        # 40-trial Optuna TPE tuning (frozen across strategies)
│   │   ├── train.py                # 10 replicate sets x 5 replicates + model-seed-only noise runs
│   │   ├── evaluate.py             # Threshold calibration & held-out metrics
│   │   ├── shap_stability.py       # Top-k overlap, Spearman correlation, chance & constant baselines
│   │   ├── check_artifact.py       # Validates model bundles directly via backend ScoringService
│   │   └── run_all.py              # End-to-end offline pipeline orchestrator
│   ├── reports/                    # MODEL_CARD.md + canonical JSON evaluation & benchmark reports
│   └── tests/                      # 7 pytest suites (pipeline, rules parity, doc sync, stability regression)
├── frontend/
│   ├── src/
│   │   ├── api/client.js           # Bearer injection, debounced 401 pub/sub, error normalizer, dev mocks
│   │   ├── auth/                   # sessionStorage tokenStore, AuthContext, ProtectedRoute
│   │   ├── hooks/                  # useTransactionPolling (2s, visibility-aware), useHealthStatus (backoff)
│   │   ├── pages/                  # Login, DashboardFeed, FlaggedQueue, MetricsView, TestTransactionView, ExportView
│   │   ├── components/             # Shell, StatusBanner, TransactionDetailDrawer, custom SVG charts & SHAP bars
│   │   └── tests/                  # 17 Vitest + React Testing Library suites
│   ├── Dockerfile                  # Multi-stage Node 24 build -> nginxinc/nginx-unprivileged
│   └── nginx.conf                  # SPA routing + /api/ reverse proxy (120s export timeouts)
├── scripts/                        # smoke_test.sh, parity_check.py, benchmark_latency.py, run_latency_matrix.py, verify_headlines.py, etc.
├── docs/                           # ARCHITECTURE.md, api-contract.md, ml-artifact-contract.md, latency-benchmark.md, srs-deviations.md, SRS
├── docker-compose.yml              # 3-service stack (postgres, backend, frontend) bound to 127.0.0.1
└── Makefile                        # Developer shortcuts (up, down, test, lint, smoke, openapi, seed, benchmark)
```

---

## Machine Learning Pipeline & Empirical Findings

### 1. Strict Chronological Split (Zero Temporal Leakage)

All frauds in PaySim occur exclusively in `CASH_OUT` (`4,116`) and `TRANSFER` (`4,097`); `PAYMENT`, `CASH_IN`, and `DEBIT` contain `0` frauds. We split strictly by `step` and apply 10:1 majority subsampling (`5,781` frauds + `57,810` non-frauds = `63,591` rows) **to the Train split only**:

| Split | Steps | Duration | Rows | Frauds | Prevalence ($\pi$) | Tx / Hr | Frauds / Hr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `1–520` | 520 hrs | 6,082,007 | 5,781 | `0.0951%` | 11,696.2 | 11.12 |
| **Validation** | `521–595` | 75 hrs | 162,467 | 790 | `0.4863%` | 2,166.2 | 10.53 |
| **Test (Held-Out)** | `596–743` | 148 hrs | 118,146 | 1,642 | `1.3898%` | 798.3 | 11.09 |

> **Prevalence Surge Note:** Fraud volume stays stationary (~11 frauds/hr), while legitimate PaySim traffic drops sharply in later steps, inflating test prevalence by **14.62x**. We therefore report both raw Test Precision and **Bayes-adjusted Precision at Train-period prevalence ($\pi_{\text{train}} = 0.0951\%$)**.

### 2. Feature Engineering & Shortcut Mitigation
- **Variant B (Deployed — 11 features):** `amount`, `old_balance_orig`, `new_balance_orig`, `old_balance_dest`, `new_balance_dest`, `hour_of_day` (`step % 24`), and 5 one-hot `type_*` flags. Account IDs (`name_orig`, `name_dest`) and raw `step` are dropped.
- **Variant A (Unsaved Reference — 15 features):** Adds explicit `balance_error_*` and `balance_delta_*` features. Because `99.45%` of PaySim frauds have zero origin balance error vs `19.34%` of legitimate rows, Variant A produces synthetic near-linear separability (Test PR-AUC `0.9999`). Deploying Variant B avoids feeding that simulator shortcut directly (though GBDTs still partially reconstruct it from raw balances: 3-feature Val PR-AUC = `0.8999`).

### 3. Held-Out Test Set Performance (`118,146` rows, `1,642` frauds)

| Model / Strategy | Test PR-AUC | ROC-AUC | Recall | Precision (Test $\pi$) | Precision (Train $\pi$) | F1 | FPR | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`class_weight` (Deployed)** | **0.9907** | 0.9999 | **94.46%** | **94.29%** | 52.69% | **0.9437** | 0.08% | `0.9712` |
| `none` (10:1 baseline) | 0.9900 | 0.9998 | 93.67% | 95.00% | 56.17% | 0.9433 | 0.07% | `0.8688` |
| `smote_enn` | 0.9853 | 0.9998 | 90.50% | 95.38% | 58.22% | 0.9287 | 0.06% | `0.9940` |
| Random Forest (baseline) | 0.9362 | 0.9980 | 87.21% | 85.75% | 28.88% | 0.8647 | 0.20% | `0.50` |
| Logistic Regression (baseline) | 0.8505 | 0.9892 | 81.55% | 67.49% | 12.29% | 0.7386 | 0.55% | `0.50` |
| Variant A ref (15 feats, unsaved) | 0.9999 | 1.0000 | 99.94% | 98.32% | 79.82% | 0.9912 | 0.02% | `0.50` |

### 4. Core Research & Routing Findings (Reported Honestly)

Full statistical derivations and confidence intervals are published in [ml/reports/MODEL_CARD.md](ml/reports/MODEL_CARD.md):

- **RQ1 — Cross-Strategy SHAP Agreement:** Across 10 matched replicate sets on the candidate cohort ($N = 1,699$), within-strategy retraining noise spans `[0.8254, 0.8764]`. Between-strategy overlap is `0.8389` (`class_weight` vs `none`), `0.8477` (`class_weight` vs `smote_enn`), and `0.8114` (`none` vs `smote_enn`, just `0.0021` below noise). **Verdict:** *No evidence of strategy-induced explanation shift beyond normal retraining noise.*
- **RQ2 — Does Explanation Instability Predict False Positives?** On the held-out test set (pure ML candidates, $N = 1,645$), Stable FP share is `5.73%` vs Unstable `5.63%` (AUROC = `0.5324`, score-adjusted logistic regression $p = 0.2154$). **Verdict:** *Instability does not predict false positives on held-out test data; it functions as an explainability and auditability guardrail rather than an FP filter.*
- **Gateway Routing Evaluation (Test Split, 148 hrs):**

| Routing Variant | High Risk | Analyst Review | Alerts / Hr | Legit in Review | Combined Fraud Recall | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Variant A** (Unconstrained rules) | 1,397 | 35,379 | 239.05/hr | 30.08% | 99.76% | Rejected (exceeds 40/hr budget) |
| **Variant B** (Score-gated rules) | **1,397** | **302** | **2.04/hr** | **0.026%** | **95.92%** | **Selected & Deployed** |
| **Variant D** (Pure ML, no rules) | 1,361 | 338 | 2.28/hr | 0.056% | 95.92% | Baseline |

---

## Latency & NFR Benchmarks

Benchmarked on Docker Compose (`backend` + `postgres`, 1 Uvicorn worker, Intel i7-8565U, `class_weight` bundle running 1 main + 5 replicate XGBoost models + 6 TreeSHAP explainers). Full matrix in [docs/latency-benchmark.md](docs/latency-benchmark.md).

- **TreeExplainer Caching Optimization:** Pre-building all 6 `TreeExplainer` objects at startup reduced server $p_{50}$ from **`244.81 ms`** to **`26.75 ms`** (~**9x** speedup) and increased sequential throughput from `3.30` to `23.79 req/s`.

| Benchmark Condition | Client $p_{50}$ | Client $p_{95}$ | Server $p_{50}$ | Requests > 2,000 ms | NFR Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sequential (1 client, direct `:8000`) | **39.13 ms** | 53.87 ms | 26.75 ms | `0.0%` | Pass (NFR-1 $\le$ 2s) |
| Sequential (1 client, Nginx proxy `:5173`) | **45.24 ms** | 62.27 ms | — | `0.0%` | Pass (NFR-1 $\le$ 2s) |
| Paced load (10 clients @ 1 req/s) | **53.94 ms** | 96.75 ms | 36.73 ms | `0.0%` | Pass (NFR-4 $\ge$ 10 users) |
| Stress burst (10 concurrent clients, direct) | **395.60 ms** | 498.49 ms | — | `0.0%` | Pass (Max `587.66 ms`) |
| Lockstep burst (10 simultaneous clicks, direct) | **385.72 ms** | 438.85 ms | 233.52 ms | `0.0%` | Pass |
| 5,000-row Export (CSV direct / PDF direct) | `4.52–5.00 s` | — | — | — | CSV passes NFR-5 ($\le$ 5s); PDF (`8.06–10.41 s`, 129 pp.) exceeds 5s |

---

## Security, Auditability & Frontend Highlights

- **Fail-Closed Audit Integrity:** `POST /api/v1/predict` must commit the scored record to PostgreSQL before returning HTTP `200`; any DB failure rolls back and returns HTTP `503`.
- **Append-Only Immutability:** SQLAlchemy `before_update` and `before_delete` listeners on `TransactionRecord` and `AnalystReviewModel` raise `ImmutableRecordError`. Multiple analyst verdicts append to a permanent review timeline.
- **Authentication & Secret Hardening:** Startup `bcrypt` hashing + constant-time verification + HS256 JWT (`3600s` TTL). Production mode (`APP_ENV=prod`) aborts startup if `JWT_SECRET_KEY` or `ANALYST_PASSWORD` contain placeholder strings or if `MODEL_PATH` is unset/invalid.
- **Safe Exports & Container Hardening:** CSV cells are sanitized against spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r` prefixed with `'`), exports are capped at `5,000` rows, containers run as non-root (`appuser` and `nginxinc/nginx-unprivileged`), and host ports bind to `127.0.0.1` only.
- **Analyst Dashboard (`frontend/`):** 6-page React 18 + Tailwind SPA (`Login`, `DashboardFeed`, `FlaggedQueue`, `MetricsView`, `TestTransactionView`, `ExportView`) featuring **zero-dependency accessible SVG charts**, `sessionStorage` JWT storage with debounced 401 redirects, visibility-aware 2-second feed polling, exponential-backoff `/health` monitoring, and priority degraded-mode banners.

---

## API Reference

Full contract in [docs/api-contract.md](docs/api-contract.md) and machine-readable spec in [docs/openapi.json](docs/openapi.json) (drift-checked in CI).

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | Public | Returns `200` if PostgreSQL `SELECT 1` succeeds and model is loaded (`trained`/`stub`); else `503` |
| `POST` | `/api/v1/auth/login` | Public | Verifies analyst credentials (`bcrypt`) and returns an HS256 Bearer JWT (`3600s`) |
| `POST` | `/api/v1/predict` | Bearer JWT | Scores a PaySim transaction (rules + ML + cached TreeSHAP + Variant B), persists audit row, returns `PredictionOut` |
| `GET` | `/api/v1/transactions` | Bearer JWT | Paginated feed (`page_size` 1–200) filterable by `step_min/max`, `created_from/to`, `decision`, `explanation_status` |
| `GET` | `/api/v1/transactions/{transaction_id}` | Bearer JWT | Full `TransactionDetail` with raw input, prediction, append-only `reviews[]`, and `latest_review` |
| `POST` | `/api/v1/transactions/{transaction_id}/review` | Bearer JWT | Appends an immutable analyst review (`Confirmed Fraud` or `False Positive` + optional note) |
| `GET` | `/api/v1/metrics` | Bearer JWT | Live DB operational metrics (counts, stability ratio, p50/p95 latency) + offline ML benchmark report |
| `GET` | `/api/v1/export` | Bearer JWT | Downloads filtered `csv` (formula-sanitized) or `pdf` (ReportLab) audit report (max `5,000` rows) |

---

## Quick Start

### 1. Run Full Stack with Docker Compose (Recommended)

```bash
# 1. Create your local environment file (replace placeholder secrets before production use)
cp .env.example .env

# 2. Build and start PostgreSQL, FastAPI backend, and React/Nginx frontend
docker compose up -d --build --wait
```

- **Frontend Analyst Dashboard:** `http://127.0.0.1:5173`
- **Backend API & Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/health`

> **Stub vs. Trained Mode:** Leaving `MODEL_PATH=` empty in `APP_ENV=dev` starts the gateway in deterministic **Stub Mode** (indicated by an amber banner in the UI). To serve the trained XGBoost + 5-replicate bundle, train/place the artifact under `ml/models/class_weight/` and set `MODEL_PATH=/app/ml/models/class_weight` in `.env`.

### 2. Local Development & Testing

```bash
# Backend tests (SQLite) & ML tests
make test

# Backend + ML + Frontend linting
make lint

# Frontend unit tests & production build
cd frontend && npm ci && npm test && npm run build

# End-to-end smoke test against a running Docker stack
make smoke
```

### 3. Reproducing the ML Pipeline & Verification Scripts

Download PaySim (`PS_20174392719_1491204439457_log.csv`) into `ml/data/raw/paysim.csv`, then:

```bash
pip install -r ml/requirements.txt

# Run full chronological split, Optuna tuning, 3-strategy training, & evaluation
python -m ml.src.run_all

# Verify offline .joblib vs live HTTP /predict parity (<= 1e-6 tolerance)
python scripts/parity_check.py

# Independently verify headline numbers in canonical JSON reports
python scripts/verify_headlines.py
```

---

## Documentation Index

- **[Model Card & Research Findings](ml/reports/MODEL_CARD.md)** — Full experimental methodology, CIs, shortcut analysis, and RQ1/RQ2 verdicts
- **[System Architecture](docs/ARCHITECTURE.md)** — Layered design, immutability, resilience, and deployment boundaries
- **[API Contract](docs/api-contract.md)** & **[OpenAPI Spec](docs/openapi.json)** — Request/response schemas and status codes
- **[ML Artifact Contract](docs/ml-artifact-contract.md)** — `manifest.json` schema and replicate bundle requirements
- **[Latency & NFR Benchmark Report](docs/latency-benchmark.md)** — Complete multi-round latency, concurrency, and export benchmarks
- **[Frontend Guide](docs/FRONTEND.md)** — Component hierarchy, polling/backoff rules, and dev mock panel
- **[Running & Operations Guide](docs/RUNNING.md)** — Detailed local, Docker, and PostgreSQL setup instructions
- **[SRS Deviations Log](docs/srs-deviations.md)** & **[Official SRS (LaTeX)](docs/FraudLens_Gateway_SRS.tex)** — Transparent audit of every requirement change
