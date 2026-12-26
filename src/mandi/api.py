"""HTTP service for the forecasts.

    uvicorn mandi.api:create_app --factory --port 8000
    curl "http://localhost:8000/forecast?crop=onion&market=indore&horizon=3"

    GET  /forecast?crop=&market=&horizon=   price with P10-P90 range, model used, evidence, warnings
    GET  /markets?crop=                     markets with forecasts for a crop
    GET  /champions                         which model serves each crop and horizon, with backtest evidence
    GET  /health                            data freshness and model counts
    GET  /metrics                           Prometheus metrics: requests, and live accuracy from mandi.monitor
    POST /admin/reload                      pick up new models / data after a retrain

Paths come from MANDI_MODELS_DIR and MANDI_DAILY (defaults: data/models, data/clean/daily_prices.parquet).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response

from .monitor import render_metrics
from .predict import ForecastError, Forecaster


def create_app(forecaster: Forecaster | None = None) -> FastAPI:
    app = FastAPI(title="Mandi price forecast", version="1.0")
    from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, generate_latest
    app.state.registry = CollectorRegistry()
    requests_total = Counter("mandi_forecast_requests_total", "forecast requests by outcome",
                             ["crop", "horizon", "model", "outcome"], registry=app.state.registry)
    app.state.monitor_path = Path(os.getenv("MANDI_MONITOR", "data/monitoring/report.json"))
    app.state.fc = forecaster or Forecaster(os.getenv("MANDI_MODELS_DIR", "data/models"),
                                            os.getenv("MANDI_DAILY", "data/clean/daily_prices.parquet"))

    @app.get("/health")
    def health():
        return app.state.fc.health()

    @app.get("/champions")
    def champions():
        return app.state.fc.champion_doc

    @app.get("/markets")
    def markets(crop: str):
        fc = app.state.fc
        from .normalize import make_key
        k = make_key(crop, fc.aliases.get("commodity"))
        if k not in fc.crops():
            raise HTTPException(404, f"unknown crop {crop!r}; available: {', '.join(fc.crops())}")
        return {"crop": k, "markets": fc.markets(k)}

    @app.get("/forecast")
    def forecast(crop: str, market: str, horizon: int = Query(1, ge=1, le=60)):
        try:
            f = app.state.fc.forecast(crop, market, horizon)
        except ForecastError as e:
            requests_total.labels("invalid", "invalid", "none", f"error_{e.status}").inc()   # fixed labels: user input must not mint series
            raise HTTPException(e.status, e.message)
        requests_total.labels(f["crop"], str(horizon), f["model"], "degraded" if f["degraded"] else "ok").inc()
        return f

    @app.get("/metrics")
    def metrics():
        report = None
        if app.state.monitor_path.exists():
            try:
                report = json.loads(app.state.monitor_path.read_text())
            except ValueError:
                report = None
        body = generate_latest(app.state.registry) + render_metrics(report)
        return Response(body, media_type=CONTENT_TYPE_LATEST)

    @app.post("/admin/reload")
    def reload():
        app.state.fc.reload()
        return app.state.fc.health()

    return app
