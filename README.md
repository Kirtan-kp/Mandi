# mandi-mlops

Self-healing mandi price forecasting for Madhya Pradesh. This is **Week 1: data foundation**.

## What exists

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

## Before you trust it (not verified against live services)

1. `resource_id` in `config/sources.yaml` is from memory. Confirm it on the data.gov.in dataset page
   (API tab) and that the API serves data. `make health` will tell you.
2. Bulk file headers differ per export. Edit the `columns` map in `config/sources.yaml` to match yours.
3. Check each source's terms of use before bulk downloading or scraping.

## Week 1 exit criteria

- [ ] `make health` shows at least one healthy live source, or you have chosen bulk plus scraper and written that down
- [ ] 3+ years landed in `data/raw` for Madhya Pradesh
- [ ] `make coverage` output reviewed, final markets and commodities written into `config/scope.yaml`
- [ ] `config/aliases.yaml` extended with the unmatched names the coverage report lists

## Week 2: cleaning, validation, quarantine

```bash
python -m mandi.clean        # raw -> data/clean/daily_prices.parquet (+ quarantine + report)
python -m mandi.audit        # spot-check stored vs server counts any time
```

| Step | Rule |
|---|---|
| Scope | Only state, crops and markets in `config/selected_series.yaml`; market names ignore a trailing "APMC" so the Nov 2025 rename does not split a series |
| Validation | `bad_date`, `missing_price`, `non_positive_price`, `min_gt_max`, `modal_out_of_range`, `price_unit_jump` (8x off the series median). First failing rule is the reason code. See `src/mandi/validation.py` |
| Quarantine | Failed rows go to `data/quarantine/quarantine.parquet` with their reason, never silently dropped |
| Conflicts | Several entries for one market, crop and day are pooled and the **median** is used; `n_rows` and `n_distinct_modal` are kept on every output row |
| Report | `data/reports/validation_report.json`: quarantine rate by reason and crop, conflict share |

Next: shared feature module (lags, calendar, festivals, weather), baselines and LightGBM backtests.
