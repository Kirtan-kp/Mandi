import pytest

pytest.importorskip("prefect")
from prefect.testing.utilities import prefect_test_harness

from mandi import flow


def test_flow_passes_when_the_pipeline_is_ok_and_fails_when_it_is_not(monkeypatch):
    reports = iter([
        {"status": "ok", "seconds": 1.0, "steps": []},
        {"status": "failed", "seconds": 1.0, "steps": [{"step": "quality_gate", "status": "failed",
                                                         "detail": "quarantine rate jumped"}]},
    ])
    monkeypatch.setattr(flow, "run_from_config", lambda *a, **k: next(reports))
    monkeypatch.setattr(flow.refresh, "retries", 0)
    with prefect_test_harness():
        assert flow.daily_refresh() == "ok"
        with pytest.raises(RuntimeError, match="quality_gate"):
            flow.daily_refresh()
