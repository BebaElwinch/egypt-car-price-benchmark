"""Metrics, timing and paired profile resampling. All currency outputs are in EGP."""

from dataclasses import dataclass
from typing import Any
import gc
from time import perf_counter as clock
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def prices(log_values):
    return np.maximum(np.expm1(np.asarray(log_values, dtype=float).reshape(-1)), 0)


def score(actual, estimate):
    diff = np.abs(actual - estimate)
    return dict(
        mae=diff.mean(),
        medae=np.median(diff),
        rmse=np.sqrt(np.mean(diff**2)),
        r2=r2_score(actual, estimate),
        within20=np.mean(diff <= 0.2 * actual),
    )


@dataclass
class Result:
    name: str
    family: str
    prediction: np.ndarray
    prepare_s: float
    selection_s: float
    fit_s: float
    predict_s: float
    columns: int
    capacity: str
    parameters: int | None = None
    train_prediction: np.ndarray | None = None
    estimator: Any = None
    encoder: Any = None
    history: Any = None
    warm_times: tuple = ()

    def metrics(self, fold):
        assert self.prediction.shape == fold.truth.shape and np.isfinite(self.prediction).all()
        row = dict(
            model=self.name,
            family=self.family,
            **score(fold.truth, self.prediction),
            prepare_s=self.prepare_s,
            selection_s=self.selection_s,
            fit_s=self.fit_s,
            predict_s=self.predict_s,
            total_s=self.prepare_s + self.selection_s + self.fit_s + self.predict_s,
            columns=self.columns,
            capacity=self.capacity,
            parameters=self.parameters,
        )
        if self.train_prediction is not None:
            train_scores = score(prices(fold.y_dev), self.train_prediction)
            row.update({"train_" + k: v for k, v in train_scores.items()})
            row["mae_gap_pct"] = 100 * (row["mae"] / row["train_mae"] - 1)
            row["r2_gap"] = row["train_r2"] - row["r2"]
        return row


def measure(predict, repeats=0):
    start = clock()
    values = predict()
    elapsed = clock() - start
    runs = []
    for _ in range(repeats):
        start = clock()
        again = predict()
        runs.append(clock() - start)
        np.testing.assert_allclose(again, values, rtol=1e-5)
    return values, elapsed, tuple(runs)


def collect(results, result, fold):
    """Key by configuration so rerunning a notebook cell replaces only that result."""
    stats = result.metrics(fold)
    results[result.name] = result
    print(
        f"{result.name:23s}  MAE {stats['mae']:>10,.0f} EGP   R² {stats['r2']:.4f}   {stats['total_s']:.3f} s"
    )
    gc.collect()


def paired_bootstrap(predictions, truth, profile_ids, config):
    # Reuse each sampled set of test profiles across all models, preserving pairing and multiplicity.
    unique_groups, idx = np.unique(profile_ids, return_inverse=True)
    G = len(unique_groups)
    rng = np.random.default_rng(config.seed)
    draws = rng.multinomial(G, np.full(G, 1 / G), size=config.bootstrap_draws)
    weights = draws / (draws @ np.bincount(idx))[:, None]
    errors = pd.DataFrame({m: np.abs(p - truth) for m, p in predictions.items()})
    totals = errors.groupby(idx, sort=True).sum().to_numpy()
    sim = pd.DataFrame(weights @ totals, columns=errors.columns)

    def contrast(first, second):
        delta = sim[first] - sim[second]
        low, high = delta.quantile([0.025, 0.975])
        return {
            "first": first,
            "second": second,
            "mae_diff_egp": errors[first].mean() - errors[second].mean(),
            "low95": low,
            "high95": high,
            "row_win_pct": 100 * (errors[first] < errors[second]).mean(),
        }

    return contrast


def repeated_latency(results, fold, out):
    raw_times = pd.DataFrame(
        [
            dict(model=n, repeat=i + 1, batch_seconds=seconds, rows=len(fold.test))
            for n, r in results.items()
            for i, seconds in enumerate(r.warm_times)
        ]
    )
    raw_times.to_csv(out / "timing_repeats.csv", index=False)
    t = raw_times.groupby("model").batch_seconds.agg(["count", "median", "min", "max"])
    t.columns = ["repeats", "warm_median_s", "min_s", "max_s"]
    return t
