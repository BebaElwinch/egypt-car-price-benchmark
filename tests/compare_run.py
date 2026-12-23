"""Check a fresh primary or classical rerun against the recorded row-level outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare(reference, run, classical):
    scores = pd.read_csv(reference / "metrics.csv")
    if classical:
        scores = scores[scores.family.isin(["Boosting", "Control"])]
    labels = list(scores.model)
    paths = [reference, run if classical else run / "results"]
    first, again = [pd.read_csv(p / "predictions.csv") for p in paths]
    for column in ("row", "actual"):
        np.testing.assert_array_equal(first[column], again[column])
    np.testing.assert_allclose(first[labels], again[labels], rtol=1e-6, atol=1e-6)
    delta = (first[labels] - again[labels]).abs().max().max()
    winners = [json.loads((p / "best_params.json").read_text()) for p in paths]
    for study in ("15", "30"):
        for field in ("best_params", "trial_number", "final_rounds"):
            assert winners[0][study][field] == winners[1][study][field], (study, field)
    print(
        f"PASS | {len(labels)} models × {len(first)} rows. Maximum absolute change {delta:g} EGP."
    )
    print("Both Optuna winners and their final tree counts match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Output directory created by run.py or run_classical.py"
    )
    parser.add_argument("--classical", action="store_true", help="Check the classical-only run.")
    args = parser.parse_args()
    compare(Path(__file__).resolve().parents[1] / "results", args.run, args.classical)
