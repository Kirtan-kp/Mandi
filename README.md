# Mandi price forecasting: a self-healing MLOps platform

Forecasts wholesale (mandi) prices for six crops across Madhya Pradesh markets, 1, 3 and 7 days ahead, with calibrated price ranges. It checks its own data before using it, notices when its forecasts stop working, tests a replacement model out-of-sample, and only swaps one in if it is clearly better. Farmers and traders can ask it in Hindi or English on Telegram.

![Grafana dashboard](docs/dashboard.png)

## What it does

* **Data:** daily variety-wise prices from the data.gov.in OGD API, 2023 to today: 49 series (6 crops x markets), about 47,000 cleaned daily rows. Bad rows are quarantined with a reason code, never silently dropped (1.08% on the latest run).
* **Models:** LightGBM P10/P50/P90 per crop and horizon, with interval calibration (conformalized quantile regression). A **champion gate** serves LightGBM only where it beats the better of "last price" and a 7-day moving average by more than 2% out-of-sample, otherwise the baseline serves. Current mix across the 18 crop-horizon pairs: LightGBM 8, moving average 7, naive 3 (tomato is naive at every horizon).
* **Serving:** FastAPI (`/forecast`, `/champions`, `/health`, `/metrics`) and a Hindi/English Telegram bot that never computes a forecast itself.
* **Self-healing loop:** daily pipeline (ingest, quality gate, promote, forecast, reload) -> monitoring (live error, interval coverage, drift) -> retraining with a promotion gate -> archive and one-command rollback.
* **Ops:** Docker Compose (api, bot, pipeline, Prometheus, Grafana), GitHub Actions CI, 182 tests including fault-injection tests for the pipeline.

## Architecture

```mermaid
flowchart LR
    SRC[data.gov.in API] --> ING[ingest<br/>last 5 days, retried]
    ING --> CLN[clean + validate<br/>quarantine bad rows]
    CLN --> GATE{quality gate}
    GATE -- fail --> ALERT[Telegram alert<br/>live data untouched]
    GATE -- pass --> PROM[promote<br/>keep *.prev]
    PROM --> FC[forecast all series]
    FC --> API[FastAPI]
    API --> BOT[Telegram bot<br/>Hindi / English]
    FC --> MON[monitor<br/>live error, coverage, PSI drift]
    MON -- degraded or major drift --> RT[retrain challenger]
    RT --> PG{promotion gate<br/>holdout, out-of-sample}
    PG -- promote / demote --> ARC[archive + new champion]
    ARC --> API
    API -- /metrics --> GRAF[Prometheus + Grafana]
```

## Results (real data, with the caveats)

**Interval calibration.** Raw quantile models covered 44-75% of actual prices with an 80% target on the backtest; after calibration coverage is about 72-86%.

**Replay of the 2023-24 onion export-ban shock.** Models deployed on 2023-11-01 and replayed day by day to 2026-12-25 with two arms: frozen (never retrained) and the loop (weekly monitoring, retrain gate on a 90-day holdout).

| window | frozen | loop | naive |
|---|---|---|---|
| before shock | 21.8% | 21.8% | 19.6% |
| 0-30 days after | 60.9% | 60.9% | 46.4% |
| 30-90 days after | 39.8% | 41.0% | 44.7% |
| 90+ days after | 26.7% | 20.2% | 21.9% |
| all | 27.1% | 20.8% | 22.4% |

Drift turned major 30 days before the reported shock date and the first degraded flag came 5 days after it. The gate then demoted, promoted or held on out-of-sample evidence (for example h1 to naive in Jan 2024, h1 and h3 promoted in Jun 2025). Over the whole replay the loop cuts error from 27.1% to 20.8% and ends up better than naive.

What this does **not** show: the loop does not rescue the weeks right after the shock (slightly worse than frozen at 30-90 days). The frozen arm is a three-year-old model, so it is a worst case; the gain over a sensibly refreshed model would be smaller. It is one crop, and the gate thresholds were not tuned to this run. With a 28-day holdout the gate kept every time because it had under 100 rows to judge on, so the minimum was left alone and the window widened instead.

## Quickstart

```bash
git clone <this repo> && cd mandi-mlops
cp .env.example .env            # DATA_GOV_IN_API_KEY, TELEGRAM_BOT_TOKEN, optional ALERT_CHAT_ID
pip install -r requirements.txt

make backfill-live               # latest records from data.gov.in; for full history use make backfill-bulk (needs data/bulk/agmarknet_history.csv)
python -m mandi.clean
python -m mandi.train            # walk-forward backtest, calibration, champion gate (MLflow in mlflow.db)
docker compose up -d --build     # api :8000, bot, daily pipeline, Prometheus :9090, Grafana :3000
```

Grafana login is `admin` / `GRAFANA_PASSWORD` from `.env` (default `admin`); Prometheus and Grafana listen on localhost only. The dashboard and datasource are provisioned from `monitoring/`. `docker compose run --rm api python -m mandi.train` trains inside the image if you prefer.

Useful commands: `python -m mandi.monitor`, `python -m mandi.retrain --crops onion --dry-run`, `python -m mandi.retrain --rollback`, `python -m mandi.replay --crop onion --t0 2023-11-01 --shock-date 2023-12-08`.

## Design decisions

* **No leakage, checked by tests.** Features use data at or before the origin day; serving builds features with the training code and a test asserts a live row equals the training row. The retrain comparison scores a deployed model only on targets after its own training cutoff (this caught a leak that made the incumbent look 40% better than it was).
* **Baselines are first-class.** Naive, moving average and seasonal naive are scored with the same code, and the best of them is the bar a model must clear. This is why tomato serves "last price".
* **Fail closed.** A failed quality gate leaves live data and forecasts untouched. A missing model file or unseen market degrades to a baseline and says so. A failed promote is a failed step with an alert, not a crash.
* **Decisions are logged and reversible.** Every retrain decision goes to `retrain_log.jsonl`; models are archived before any change and `--rollback` restores them.
* **Secrets stay out.** Tokens come from `.env` or the environment, are redacted from errors, and are never baked into the image.

## Limitations

* Live scoring started on 2026-12-26, so live accuracy is only a few days old. The backtest and the replay carry the evidence for now.
* The data has no arrivals or weather, and covers one state. Prices are reported modal prices, not transaction records.
* Tomato is never beaten by a model here; the honest answer for it is "last price".
* The replay is one crop and one shock. The promotion thresholds (2% margin, 5% demotion, 100 holdout rows) are reasoned defaults, not tuned.
* Docker, CI and the dashboard have been run on a laptop only. There is no cloud deployment and no infrastructure-as-code, and forecasts are not financial advice.

## Layout

```text
src/mandi/        sources, landing, clean, validation, features, backtest, train, predict, api, bot,
                  pipeline, monitor, retrain, replay
config/           scope, aliases, selected series, festivals, pipeline gates
monitoring/       Prometheus config and the provisioned Grafana dashboard
tests/            182 tests (leak checks, fault injection, gates, API, bot, replay)
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

---

# Reference

## Data foundation

| Piece | File | Purpose |
|---|---|---|
| Source adapters | `src/mandi/sources/` | data.gov.in API (retries, pagination, legacy field names) and bulk CSV history (chunked) |
| Raw landing | `src/mandi/landing.py` | One parquet per source and date, idempotent, latest write wins |
| Health check | `src/mandi/health.py` | Go/no-go probe of every configured source |
| Backfill | `src/mandi/backfill.py` | Land a date range from any source |
| Coverage | `src/mandi/coverage.py` | Rank markets by reporting coverage to choose scope from real data |
| Config | `config/` | `sources.yaml`, `scope.yaml`, `aliases.yaml` |

## Run order

```bash
pip install -r requirements.txt
cp .env.example .env            # add DATA_GOV_IN_API_KEY, then: export $(cat .env | xargs)

make health                     # which sources actually work today?  (go/no-go)
make backfill-bulk              # needs data/bulk/agmarknet_history.csv + column mapping
make backfill-live              # latest records from data.gov.in
make coverage                   # picks markets per commodity from what you landed
make test
```


## Week 2: cleaning, validation, quarantine

```bash
python -m mandi.clean        # raw -> data/clean/daily_prices.parquet (+ quarantine + report)
python -m mandi.compare      # which aggregation rule gives the steadiest series per crop
python -m mandi.audit        # spot-check stored vs server counts any time
```

| Step | Rule |
|---|---|
| Scope | Only state, crops and markets in `config/selected_series.yaml`; market names ignore a trailing "APMC" so the Nov 2025 rename does not split a series |
| Validation | `bad_date`, `missing_price`, `non_positive_price`, `min_gt_max`, `modal_out_of_range` (modal more than 10% outside min..max, `--modal-tol`), `price_unit_jump` (8x off the series median). First failing rule is the reason code. See `src/mandi/validation.py` |
| Quarantine | Failed rows go to `data/quarantine/quarantine.parquet` with their reason, never silently dropped |
| Conflicts | Several entries for one market, crop and day are pooled and the **median** is used; `n_rows` and `n_distinct_modal` are kept on every output row |
| Aggregation | `--aggregate median_all` (default), `faq_first`, `dominant_variety`, `dominant`. Choose per crop with `python -m mandi.compare`, which scores each rule by day-to-day noise and history kept |
| Suspect days | Days stay in the data but get `suspect_reason` (`local_outlier`, `edge_modal`) and `ratio_local`, judged against the series' own 15-day median, so real multi-week shocks are not flagged. Models can train with or without them (`python -m mandi.noise` shows where they come from) |
| Report | `data/reports/validation_report.json`: quarantine rate by reason and crop, conflict share |

## Week 2: features and baselines

```bash
python -m mandi.backtest     # naive, 7-day moving average, seasonal-naive on the last 365 days of origins
```

`mandi.features.build_frame` makes one row per (series, origin day, horizon 1/3/7) from data at or before the origin only (tested for leakage): price lags and returns, rolling means and spread, `days_since_report`, day of week, month, and days to/since Holi, Dussehra and Diwali (`config/festivals.yaml`). The backtest reports WAPE, MAE, `vs_naive`, direction accuracy and WAPE excluding suspect days, per crop and horizon. Any `pred_<model>` column is scored the same way, so LightGBM drops in next.

## Week 2: LightGBM quantile models

```bash
python -m mandi.train          # walk-forward backtest, saves data/models/, logs to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Per crop and horizon, P10/P50/P90 models predict `log(target / last price)`. Walk-forward: models are retrained every 90 days and only ever see rows whose target day is before the fold starts. Scored with the baselines (`vs_ma7` below 1 means it beats the 7-day moving average, the best baseline) plus P10-P90 interval coverage (target 80%). Models and `manifest.json` land in `data/models/` for the serving layer.

**Interval calibration.** Raw quantile models under-cover (44-75% against an 80% target on the real backtest). Before each fold a model trained on older rows is scored on the latest 120 days of known targets, and the miss distance widens or narrows the P10-P90 interval (conformalized quantile regression) so it reaches about 80%. The baselines get empirical intervals from the same window.

**Champion gate.** LightGBM is only chosen for a crop and horizon if its MAE beats the better of the two baselines (naive or 7-day moving average) by more than 2% on at least 300 backtest rows; otherwise that baseline serves (tomato at short horizons, for example, is best served by plain "last price"). The decision and its evidence are written to `data/models/champion.json`. Retraining later reuses the same gate: a new model replaces the champion only if it wins.

## Week 3: serving

```bash
python -m mandi.predict                                   # every series x horizon -> data/predictions/<date>.parquet
python -m mandi.predict --crop onion --market indore --horizon 3
uvicorn mandi.api:create_app --factory --port 8000        # or: make serve
curl "http://localhost:8000/forecast?crop=onion&market=indore&horizon=3"
```

| Endpoint | Returns |
|---|---|
| `GET /forecast` | P10 / P50 / P90 in INR per quintal, target date, the model that answered, backtest evidence, data age, warnings |
| `GET /markets?crop=` | markets with forecasts |
| `GET /champions` | which model serves each crop and horizon, and why |
| `GET /health` | data freshness, model counts |
| `POST /admin/reload` | pick up new models or data after a retrain |

The champion decides the forecaster. Serving builds features with the training code (`build_frame(live=True)`, with a test that a live row equals the training row for the same origin), so the two cannot drift apart. If a champion's model file is missing, or the market was not in training, the forecast falls back to the best baseline and is marked `degraded`. Stale data (latest report older than 5 days) and outlier latest prices come back as warnings.

## Week 3: Telegram bot

```bash
# 1. create a bot with @BotFather on Telegram, put TELEGRAM_BOT_TOKEN=<token> in .env
# 2. keep the API running (make serve), then in a second terminal:
python -m mandi.bot          # or: make bot
```

Ask in free text, Devanagari or Roman: `onion indore 3 days`, `pyaz indore 3 din`, `प्याज़ इंदौर कल`, `गेहूं उज्जैन हफ्ते`. The bot answers in Hindi when the question contains Devanagari, otherwise English. It never computes a forecast itself: it parses the question (crop, market, horizon; 2 days rounds up to the 3-day model, over 7 caps at 7), calls `GET /forecast`, and words the result with the last price, forecast, P10-P90 range, typical backtest error and a "not a guarantee" line. Missing crop or market gets a question back, not a guess. If the API is down it says so; the token is redacted from every error.

## Week 4: daily pipeline

```bash
python -m mandi.pipeline                 # ingest -> gates -> clean -> promote -> forecast -> reload API
python -m mandi.flow --serve             # optional: schedule it with Prefect (pip install prefect)
```

```text
ingest ─ day_counts ─ clean (data/staging) ─ quality_gate ─ promote ─ forecast ─ reload_api
 (retry)  (warn only)                         (blocks)       (keeps *.prev)
```

New data is cleaned into `data/staging` and compared with what is being served. If a gate fails the live files are not touched, the run is marked failed, and (with `ALERT_CHAT_ID` and the bot token in `.env`) an alert goes to Telegram. Gates live in `config/pipeline.yaml`: quarantine rate and its jump versus the last run, shrinkage of the clean table, suspect-day share, lost series. Partial or empty days only warn and are re-fetched on the next run (`refresh_days`). Every run writes `data/reports/pipeline/<time>.json` and `latest.json`.

Fault-injection tests (`tests/test_pipeline.py`) feed the pipeline a day of garbage prices and a full source outage and assert that the live data and forecasts do not change and an alert is sent, then that the next healthy run recovers.

Schedule on Windows (daily 19:30), from PowerShell in the project folder:

```powershell
schtasks /Create /SC DAILY /ST 19:30 /TN "MandiDaily" /TR "cmd /c cd /d %CD% && .venv\Scripts\python.exe -m mandi.pipeline >> data\pipeline.log 2>&1"
```

## Week 4: monitoring

```bash
python -m mandi.monitor        # also runs as the last step of the daily pipeline
curl http://localhost:8000/metrics
```

Every forecast the pipeline makes is kept (`data/predictions/`). Once the target day's price arrives, the monitor joins the two (`data/monitoring/evaluated.parquet`) and, over the last 28 days of target dates, computes live WAPE, P10-P90 coverage, bias and `vs_naive` (our error divided by the "last price" error). Each crop and horizon gets a status against its backtest:

| Status | When |
|---|---|
| `insufficient_data` | fewer than 30 scored forecasts in the window |
| `watch` | live error 1.25x the backtest, or coverage under 70%, or a baseline champion losing to naive |
| `degraded` | live error 1.5x the backtest, coverage under 60%, or lgbm losing to naive |

Drift is the population stability index of daily log price changes, last 28 days versus the year before (above 0.25 is major). A crop is recommended for retraining when any of its forecasts is degraded, or drift is major while one is on watch; the daily pipeline then warns and sends a Telegram alert. `/metrics` exposes request counts and the live numbers in Prometheus format (labels never come from user input), scraped by Prometheus and charted in the Grafana dashboard.

## Week 5: retraining with a promotion gate

```bash
python -m mandi.retrain --crops onion --dry-run   # evaluate a challenger, change nothing
python -m mandi.retrain                           # crops the monitor recommends
python -m mandi.retrain --rollback                # restore the models archived before the last change
```

When monitoring recommends a crop (and `auto_retrain: true` in `config/pipeline.yaml`), the daily pipeline calls this. For every horizon of the crop, on the last 28 days of origins:

| Compared | What it is |
|---|---|
| challenger | new LightGBM models trained only on rows whose target day is before the holdout |
| served | whatever is deployed (lgbm, moving average or naive) |
| baselines | naive and 7-day moving average |

* **promote** if the challenger's MAE is more than 2% below the best of served, naive and ma7, and its interval coverage is at least 60%. The promoted models are refit on all data.
* **demote** to the better baseline if the served model is more than 5% worse than it and the challenger does not beat it either.
* **keep** otherwise, including when the holdout has under 100 rows.

Before anything changes, `manifest.json`, `champion.json` and the affected model files are copied to `data/models/archive/<time>/`; `--rollback` restores them. Each champion record carries `version`, `promoted_at` and `previous_model`, and every decision is appended to `data/models/retrain_log.jsonl`. After a change the pipeline re-forecasts, reloads the API and sends a Telegram alert.

## Week 5: replay of the 2023-24 onion export-ban shock

```
python -m mandi.replay --crop onion --t0 2023-11-01 --shock-date 2023-12-08
```

Deploys models trained only on data before `t0`, then steps through history day by day with two arms in a temporary models directory:

* **frozen**: the deployed models never change.
* **loop**: weekly monitor; when it flags `watch`/`degraded` (14-day cooldown), the retrain gate runs and promotes, demotes or keeps.

It reports the timeline (first watch/degraded, every gate decision) and WAPE for frozen, loop and naive by window around the shock, and writes `data/replay/<crop>_replay.json` and a PNG (needs matplotlib). The shock date is the reported export-ban announcement; verify it against your own price series. `--min-holdout-rows` defaults to 100.

### Result on real onion data (MP, deployed 2023-11-01, replayed to 2026-12-25)

| window | frozen | loop | naive |
|---|---|---|---|
| before shock | 21.8% | 21.8% | 19.6% |
| 0-30 days after | 60.9% | 60.9% | 46.4% |
| 30-90 days after | 39.8% | 41.0% | 44.7% |
| 90+ days after | 26.7% | 20.2% | 21.9% |
| all | 27.1% | 20.8% | 22.4% |

Read it honestly:

* Drift turned major 30 days before the shock date and the first watch/degraded flag came 5 days after it. Detection works.
* The loop does **not** rescue the weeks right after the shock (it is slightly worse in the 30-90 day window). Nothing trained on pre-shock data handles a 60% error spike, and the gate needs 90 days of recent evidence to act.
* Its value is over the long run: overall error falls from 27.1% to 20.8%, and it ends up better than naive (22.4%) where the frozen models are not. The frozen arm is a three-year-old model, so that comparison is deliberately a worst case for "never retrain".
* With a 28-day holdout the gate kept every time because it had under 100 rows to judge on, which is why `--holdout-days` defaults to 90 here. The 100-row minimum was not lowered.
* This is one crop on one history. The gate thresholds were not tuned to this run.

## Docker, CI and dashboard

* `docker compose up -d --build` runs one image as api, bot and pipeline (the pipeline runs once at start and then every 24 hours), plus Prometheus and Grafana. `.env` is read at runtime; `./data` is mounted at `/app/data` so state survives rebuilds. Inside the stack the bot and pipeline reach the API at `http://api:8000` (`MANDI_API_URL`).
* `.github/workflows/ci.yml` runs on every push to `main` and pull request: lint (syntax errors, undefined names, unused imports), the test suite on Python 3.10 and 3.11, then a Docker build with an import smoke test. The API refuses to start without trained models, so CI does not start it; the test suite covers it.
* The Grafana dashboard shows the serving model per crop and horizon, data age, live error vs backtest and vs the last-price baseline, interval coverage, drift, retrain flags and request rates. A test checks that every metric it queries is exported by the API. Live-accuracy panels fill in as forecasts are scored.
