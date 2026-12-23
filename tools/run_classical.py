"""Example: reproduce the classical portion alone, leaving reference results untouched."""

import sys, json
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from carbench import Settings, prepare, make_fold
from carbench.classical import (
    TreeSpec,
    base_cb,
    legacy_cb,
    xgb_specs,
    control,
    run_tree,
    search_cat,
)


def main(config):
    d, groups = prepare(pd.read_csv(root / "data/listings.csv"), config)
    fold = make_fold(d, groups, config.seed, config)
    runs = [control(fold, config, linear) for linear in [False, True]]
    runs.extend(run_tree(s, fold, config) for s in [base_cb, legacy_cb, *xgb_specs])
    winners = {}
    for trials in (15, 30):
        study, winner = search_cat(fold, config, trials, wide=trials == 30)
        spec = TreeSpec(
            f"CatBoost {trials} trials",
            "CatBoost",
            "native",
            dict(study.best_params, bootstrap_type="Bayesian"),
        )
        result = run_tree(spec, fold, config, search_s=winner["search_s"])
        winner["final_params"] = result.estimator.get_params()
        winner["final_rounds"] = result.estimator.tree_count_
        for key, value in study.best_params.items():
            assert winner["final_params"][key] == value
        runs.append(result)
        winners[trials] = winner
    folder = root / "classical_rerun"
    folder.mkdir(exist_ok=True)
    scores = pd.DataFrame([r.metrics(fold) for r in runs]).sort_values("mae")
    scores.to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(
        dict(row=fold.rows, actual=fold.truth, **{r.name: r.prediction for r in runs})
    ).to_csv(folder / "predictions.csv", index=False)
    (folder / "best_params.json").write_text(json.dumps(winners, indent=2))
    print(scores[["model", "mae", "r2", "total_s"]].to_string(index=False))


if __name__ == "__main__":
    main(Settings())
