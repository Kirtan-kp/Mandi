import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from mandi import retrain
from mandi.features import build_frame
from mandi.retrain import decide, rollback, run_retrain, served_p50
from mandi.train import save_models

FEST = np.array([pd.Timestamp("2026-11-08")], dtype="datetime64[ns]")
FAST = dict(n_estimators=30, num_leaves=7, min_child_samples=10)
M = dict(served=100.0, challenger=100.0, naive=100.0, ma7=100.0)


@pytest.mark.parametrize("mae,n,cov,action", [
    ({**M, "challenger": 90}, 200, 0.8, "promote"),                    # 10% better than everything
    ({**M, "challenger": 99}, 200, 0.8, "keep"),                       # only 1% better
    ({**M, "challenger": 90}, 200, 0.4, "keep"),                       # better but intervals unusable
    ({**M, "challenger": 90}, 50, 0.8, "keep"),                        # too few rows
    ({**M, "served": 130, "challenger": 128, "naive": 120}, 200, 0.8, "demote:ma7"),
    ({**M, "served": 130, "challenger": 128, "naive": 90}, 200, 0.8, "demote:naive"),
    ({**M, "served": 100, "challenger": 95, "ma7": 80}, 200, 0.8, "demote:ma7"),   # served is 25% worse than ma7
    ({**M, "served": 100, "challenger": 100, "ma7": 97}, 200, 0.8, "keep"),        # within the 5% tolerance
])
def test_decide(mae, n, cov, action):
    assert decide(mae, n, cov)[0] == action


def test_challenger_must_beat_the_served_model_not_just_the_baselines():
    got, _ = decide({"served": 80.0, "challenger": 85.0, "naive": 100.0, "ma7": 100.0}, 200, 0.8)
    assert got == "keep"


def _daily(seed=0, days=420, crop="wheat"):
    rng = np.random.default_rng(seed)
    rows = []
    for m in ("indore", "ujjain", "dewas"):
        dates = pd.date_range(end="2026-12-20", periods=days)
        dates = dates[rng.random(len(dates)) > 0.15]
        level = 2000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        rows.append(pd.DataFrame({"commodity_key": crop, "market_key": m, "date": dates,
                                  "modal_price": level * np.exp(rng.normal(0, 0.04, len(dates))),
                                  "suspect_reason": ""}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture()
def setup(tmp_path):
    daily = _daily()
    models = tmp_path / "models"
    old = daily[daily["date"] <= "2026-10-31"]
    save_models(build_frame(old, (1, 3), festivals=FEST), models, params=FAST)
    champs = {f"wheat_h{h}": {"model": "lgbm", "best_baseline": "ma7", "vs_best_baseline": 0.95, "wape": 0.04,
                              "wape_best_baseline": 0.045, "interval_coverage": 0.8, "n": 500} for h in (1, 3)}
    (models / "champion.json").write_text(json.dumps({"champions": champs}))
    return daily, models


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _run(daily, models, decide_fn, **kw):
    return run_retrain(daily, models, ["wheat"], holdout_days=28, params=FAST, min_train=100, cal_days=60,
                       decide_fn=decide_fn, **kw)


def test_served_predictions_match_the_models_deployed(setup):
    daily, models = setup
    frame = build_frame(daily, (1,), festivals=FEST)
    g = frame[frame["commodity_key"] == "wheat"].tail(50)
    manifest = json.loads((models / "manifest.json").read_text())
    assert (served_p50(g, "naive", {}, models, []) == g["last"]).all()
    assert (served_p50(g, "ma7", {}, models, []) == g["base_ma7"]).all()
    p = served_p50(g, "lgbm", manifest["models"]["wheat_h1"], models, manifest["features"])
    assert p.notna().all() and (p / g["last"]).between(0.7, 1.4).all()


def test_dry_run_changes_nothing(setup):
    daily, models = setup
    before = {f.name: _sha(f) for f in models.iterdir() if f.is_file()}
    r = _run(daily, models, lambda m, n, c: ("promote", "test"), dry_run=True)
    assert {d["action"] for d in r["decisions"]} == {"promote"} and r["changed"] == [] and r["archive"] is None
    assert {f.name: _sha(f) for f in models.iterdir() if f.is_file()} == before


def test_keep_changes_nothing_and_makes_no_archive(setup):
    daily, models = setup
    r = _run(daily, models, lambda m, n, c: ("keep", "fine"))
    assert r["changed"] == [] and not (models / "archive").exists()


def test_promote_refits_updates_champion_archives_and_rolls_back(setup):
    daily, models = setup
    before_manifest, before_champs = _sha(models / "manifest.json"), _sha(models / "champion.json")
    before_model = _sha(models / "wheat_h1_q50.txt")
    r = _run(daily, models, lambda m, n, c: ("promote", "test"))
    assert sorted(r["changed"]) == ["wheat_h1", "wheat_h3"] and r["archive"]
    champ = json.loads((models / "champion.json").read_text())["champions"]["wheat_h1"]
    assert champ["model"] == "lgbm" and champ["version"] == 2 and champ["previous_model"] == "lgbm"
    assert _sha(models / "wheat_h1_q50.txt") != before_model                 # refit on newer data
    assert json.loads((models / "manifest.json").read_text())["trained_on_targets_through"] > "2026-10-31"
    assert (Path(r["archive"]) / "wheat_h1_q50.txt").exists()
    assert _sha(Path(r["archive"]) / "manifest.json") == before_manifest

    name = rollback(models)
    assert name and _sha(models / "manifest.json") == before_manifest
    assert _sha(models / "champion.json") == before_champs and _sha(models / "wheat_h1_q50.txt") == before_model
    assert rollback(models) is None                                          # archive consumed
    log = [json.loads(l) for l in (models / "retrain_log.jsonl").read_text().splitlines()]
    assert log[0]["changed"] and log[1]["rollback_of"] == name


def test_demote_switches_to_the_better_baseline_without_touching_model_files(setup):
    daily, models = setup
    before_model = _sha(models / "wheat_h1_q50.txt")
    r = _run(daily, models, lambda m, n, c: ("demote:naive", "test"))
    champ = json.loads((models / "champion.json").read_text())["champions"]["wheat_h1"]
    assert champ["model"] in ("naive", "ma7") and champ["previous_model"] == "lgbm" and "demoted" in champ["basis"]
    iv = json.loads((models / "manifest.json").read_text())["models"]["wheat_h1"]["interval"]
    assert iv["naive_log_q10"] < 0 < iv["naive_log_q90"]
    assert _sha(models / "wheat_h1_q50.txt") == before_model and r["archive"]


def test_unknown_crop_is_skipped_quietly(setup):
    daily, models = setup
    r = run_retrain(daily, models, ["mango"], params=FAST, min_train=100, cal_days=60)
    assert r["decisions"] == [] and r["changed"] == []


def test_real_decision_path_runs_end_to_end(setup):
    daily, models = setup
    r = _run(daily, models, retrain.decide)                                    # the actual rule
    assert {d["action"].split(":")[0] for d in r["decisions"]} <= {"promote", "demote", "keep"}
    assert all(d["n"] > 30 and set(d["mae"]) == {"served", "challenger", "naive", "ma7"} for d in r["decisions"])
    lines = []
    retrain.show(r, out=lines.append)
    assert any("wheat_h1" in l for l in lines)


def test_a_deployed_model_is_only_scored_on_data_it_has_not_trained_on(setup):
    """Leak guard: scoring the served lgbm on targets it was trained on would flatter it."""
    from mandi.retrain import add_market_code, compare_horizon
    daily, models = setup
    manifest = json.loads((models / "manifest.json").read_text())
    entry = manifest["models"]["wheat_h1"]
    assert entry["trained_through"] == "2026-10-31"
    frame = add_market_code(build_frame(daily, (1,), festivals=FEST))
    g = frame[frame["commodity_key"] == "wheat"]
    start = pd.Timestamp("2026-10-01")                                   # holdout overlaps the training period
    kw = dict(entry=entry, models_dir=models, features=manifest["features"], params=FAST, min_train=100, cal_days=60)
    lgbm = compare_horizon(g, start, "lgbm", served_through=pd.Timestamp("2026-10-31"), **kw)
    base = compare_horizon(g, start, "ma7", served_through=pd.Timestamp("2026-10-31"), **kw)
    after = ((g["date"] >= start) & (g["target_date"] > pd.Timestamp("2026-10-31"))).sum()
    everything = (g["date"] >= start).sum()
    assert lgbm["n"] == after < everything and base["n"] == everything   # baselines have no training to leak
    assert retrain.compare_horizon(g, start, "lgbm", served_through=None, **kw)["n"] == everything


def test_promoted_entries_record_their_own_training_cutoff(setup):
    daily, models = setup
    _run(daily, models, lambda m, n, c: ("promote", "test"))
    entry = json.loads((models / "manifest.json").read_text())["models"]["wheat_h1"]
    assert entry["trained_through"] > "2026-10-31"


def test_older_manifests_get_per_model_cutoffs_before_the_global_date_moves(setup):
    daily, models = setup
    mf = json.loads((models / "manifest.json").read_text())
    for e in mf["models"].values():
        e.pop("trained_through")                                          # a manifest written before this field existed
    (models / "manifest.json").write_text(json.dumps(mf))
    old_global = mf["trained_on_targets_through"]
    calls = iter([("promote", "x"), ("keep", "y")])                      # promote h1 only
    _run(daily, models, lambda m, n, c: next(calls))
    new = json.loads((models / "manifest.json").read_text())
    assert new["trained_on_targets_through"] > old_global
    assert new["models"]["wheat_h1"]["trained_through"] > old_global      # refit on newer data
    assert new["models"]["wheat_h3"]["trained_through"] == old_global     # untouched model keeps its true cutoff
