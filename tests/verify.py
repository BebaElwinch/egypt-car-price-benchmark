"""Recompute every reported metric from stored predictions. No internet or inference needed."""

from pathlib import Path
import sys, hashlib, json, ast
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from carbench import Settings, prepare, make_fold, features, prices
from carbench.data import fields

out = root / "results"
meta = json.loads((out / "environment.json").read_text())
config = Settings(**meta["config"])
raw = pd.read_csv(root / "data/listings.csv")
assert (
    hashlib.sha256(raw[fields].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    == meta["input_sha256"]
)
d, groups = prepare(raw, config)
data = pd.read_csv(root / "data/clean_listings.csv").set_index("row")
manifest = pd.read_csv(out / "split.csv")
metrics = pd.read_csv(out / "metrics.csv").set_index("model")
main = pd.read_csv(out / "predictions.csv")
sensitivity = pd.read_csv(out / "sensitivity.csv")
medians = json.loads((out / "medians.json").read_text())
lineage = pd.read_csv(out / "row_audit.csv")
assert len(lineage) == 4116 and len(data) == 4104
assert np.array_equal(lineage.row, raw.index)
assert np.array_equal(lineage.missing_payment, raw.payment_options.isna())
assert np.array_equal(lineage.partition.eq("duplicate"), raw.duplicated(fields))
assert lineage.loc[lineage.missing_payment, "partition"].value_counts().to_dict() == {
    "train": 609,
    "test": 172,
    "validation": 115,
    "duplicate": 5,
}
assert (
    lineage.set_index("row").loc[data.index, "payment_after_fill"] == data.payment_options
).all()
assert len(metrics) == 15 and metrics.index.is_unique
assert list(data[features]) == meta["features"]
assert np.array_equal(manifest.row, data.index)
assert np.array_equal(groups, manifest.group)
assert manifest.groupby("group").partition.nunique().max() == 1
assert np.array_equal(main.row, manifest[manifest.partition == "test"].row)
assert len(sensitivity) == 4 * (1 + len(config.repeat_seeds))


def verify(frame, model, rec):
    actual, pred = frame.actual.to_numpy(), frame[model].to_numpy()
    assert np.isfinite(pred).all() and pred.min() >= 0
    diff = np.abs(actual - pred)
    obs = [
        diff.mean(),
        np.median(diff),
        np.sqrt(np.mean(diff**2)),
        r2_score(actual, pred),
        (diff <= 0.2 * actual).mean(),
    ]
    ref = rec[["mae", "medae", "rmse", "r2", "within20"]].to_numpy(float)
    np.testing.assert_allclose(obs, ref, rtol=1e-9, atol=1e-8)


for seed in [config.seed, *config.repeat_seeds]:
    f = make_fold(d, groups, seed, config)
    p = main if seed == config.seed else pd.read_csv(out / f"holdout_{seed}.csv")
    assert np.array_equal(f.rows, p.row) and np.array_equal(f.groups, p.group)
    assert np.allclose(f.truth, p.actual)
    for part, ids in [("inner", f.train), ("final", f.dev)]:
        assert medians[str(seed)][part]["engine_cc"] == d.engine_capacity_cc.iloc[ids].median()
        assert medians[str(seed)][part]["kilometers"] == d.kilometers.iloc[ids].median()
        for field, val in medians[str(seed)][part]["modes"].items():
            assert val == d.iloc[ids][field].mode().iloc[0]
    for name, rec in sensitivity[sensitivity.seed == seed].set_index("model").iterrows():
        assert rec.n == len(p)
        verify(p, name, rec)
    if seed == config.seed:
        assert np.array_equal(p.pair_count, f.support)
        generated = f.final.transform(d).set_index(d.row)
        pd.testing.assert_frame_equal(generated, data[features], check_dtype=False, rtol=1e-10)
        for name, rec in metrics.iterrows():
            verify(p, name, rec)
            assert np.isclose(
                rec.total_s, rec.prepare_s + rec.selection_s + rec.fit_s + rec.predict_s
            )
            assert rec.predict_s > 0
traces = pd.read_csv(out / "timing_repeats.csv")
times = pd.read_csv(out / "timing.csv").set_index("model")
kumo_names = {"Kumo Small", "Kumo Medium", "Kumo Large"}
trees = set(metrics.index[metrics.family == "Boosting"])
assert set(traces.model) == trees | kumo_names
assert meta["device"] == "cpu" and not meta["gpu_used"] and meta["cached_checkpoints"]
assert meta["threads"] == config.threads and meta["estimators"] == config.members
for name, items in traces.groupby("model"):
    count = config.kumo_repeats if name in kumo_names else config.tree_repeats
    assert len(items) == count and sorted(items.repeat) == list(range(1, count + 1))
    assert items["rows"].eq(len(main)).all() and items.batch_seconds.gt(0).all()
    ref = times.loc[name]
    assert ref.repeats == count
    np.testing.assert_allclose(
        [items.batch_seconds.median(), items.batch_seconds.min(), items.batch_seconds.max()],
        [ref.warm_median_s, ref.min_s, ref.max_s],
    )
    assert np.isclose(ref.ten_batches_s_est, ref.total_s + 9 * ref.warm_median_s)
    assert np.isclose(ref.total_s, metrics.loc[name, "total_s"])
assert len(traces) == len(trees) * config.tree_repeats + 3 * config.kumo_repeats
if meta.get("warm_followup") == "kumo_followup.csv":
    followup = pd.read_csv(out / "kumo_followup.csv")
    assert set(followup.model) == {"Kumo Medium", "Kumo Large"}
    assert followup.max_difference.eq(0).all() and followup.rows.eq(len(main)).all()
    for label, runs in followup.groupby("model"):
        assert list(runs["repeat"]) == list(range(config.kumo_repeats + 1))
        assert list(runs.phase) == ["warm-up"] + ["timed"] * config.kumo_repeats
        np.testing.assert_allclose(
            runs.batch_seconds.iloc[1:], traces.loc[traces.model == label, "batch_seconds"]
        )
winners = json.loads((out / "best_params.json").read_text())
for n in (15, 30):
    trials = pd.read_csv(out / f"optuna_{n}.csv")
    assert len(trials) == n and trials.state.eq("COMPLETE").all()
    best = trials.loc[trials.value.idxmin()]
    info = winners[str(n)]
    assert info["trial_number"] == best.number
    assert np.isclose(info["validation_log_rmse"], best.value)
    for param, value in info["best_params"].items():
        assert np.isclose(value, best["params_" + param])
        assert info["final_params"][param] == value
    assert info["final_params"]["iterations"] == info["final_rounds"]
pairs = pd.read_csv(out / "paired_differences.csv")
assert len(pairs) == len(metrics) * (len(metrics) - 1)
for r in pairs.itertuples():
    assert np.isclose(r.mae_diff_egp, metrics.loc[r.first, "mae"] - metrics.loc[r.second, "mae"])
    assert r.low95 <= r.high95
model = CatBoostRegressor()
model.load_model(str(out / "catboost_car_price_model.cbm"))
assert model.tree_count_ == winners["30"]["final_rounds"]
np.testing.assert_allclose(
    prices(model.predict(data.loc[main.row, features])), main["CatBoost 30 trials"], rtol=1e-6
)
print(
    f"PASS | {len(metrics)} configurations, {len(medians)} splits, 45 trials, {len(traces)} warm timings, {len(pairs)} paired differences and the exported CatBoost model"
)
