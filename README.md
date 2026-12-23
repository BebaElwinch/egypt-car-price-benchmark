# Can pretrained models beat boosted trees on Egyptian car prices?

I web-scraped **4,116 car advertisements from Dubizzle Egypt**. The full sample includes 104 makes and 638 model names after preprocessing. The task is to estimate asking prices in EGP with the same labeled data and holdout for all 15 configurations.

[Executed comparison](Egypt_Car_Price_Benchmark.ipynb) · [Offline prediction explorer](figures/explore_predictions.html) · [Preprocessing notes](data/README.md) · [PDF carousel](share/Kumo_Carousel.pdf)

**Kumo Large** had the lowest test MAE at **EGP 171,378**. The lowest-error tree, **XGBoost with ordinal encoding**, averaged EGP 287,057 per listing. That gives Kumo Large a 40.3% lower MAE on this split. The paired 95% bootstrap interval for the difference in MAE, calculated as Kumo Large minus XGBoost with ordinal encoding, ran from EGP -146,931 to EGP -87,030.

![Held-out accuracy on 828 listings](figures/04_accuracy.png)

## How 4,116 listings became 4,104

I followed the cleaning rules from `Regression_Task (2).ipynb` with training-only imputation. First I removed 12 repeated rows using the 13 source columns left after the initial exclusions. The timestamp-like city column is part of that duplicate key, then leaves the feature set.

- Of 901 ads without payment details, five matched duplicates. **All 896 other ads with missing payment information were kept.** No filter excludes a listing based on its payment option.
- I stripped appended advertising text and preserved Cash, Cash or Installment, Exchange and Installments. The training mode filled missing categories. Only 2,534 of the 3,430 final Cash labels were explicitly reported.
- I normalized colors and body types, set electric displacement to zero and flagged the source notebook's suspect mileage and displacement values for imputation. The 2027 age anchor, log1p age and square-root displacement follow that notebook. I kept the comparison's additional mileage flag.
- A training or development partition supplies its own numeric medians and category modes. The primary engine and mileage medians are 1,600 cc and 76,000 km. The audit makes each transformation traceable to a source row.

Of the test listings, 172 had no payment details and 656 had a reported option. Kumo Large recorded EGP 139,542 MAE and EGP 179,725 MAE on these two groups respectively. Differences in the cars and their prices can affect this comparison.

![Payment categories and held-out error](figures/14_payment_options.png)

## Accuracy and speed

**CPU only.** The reference run used an AMD EPYC 9V74 with **4 CPU threads and no GPU**. Each Kumo size used 4 ensemble members, 3,276 labeled rows and the same 828 queries. Checkpoints were cached locally. The clocks exclude shared cleaning, package installation, downloads, pretraining and scoring.

| Selected model | MAE in EGP ↓ | R² ↑ | First batch, total | Warm batch, median |
|---|---:|---:|---:|---:|
| Kumo Large | 171,378 | 0.9530 | 122.87 s | 108.08 s |
| Kumo Medium | 175,220 | 0.9524 | 83.34 s | 81.18 s |
| Kumo Small | 176,166 | 0.9544 | 26.49 s | 25.57 s |
| TabPFN-3 | 215,447 | 0.9277 | 30.34 s | — |
| TabPFN-3 + AdamW | 246,676 | 0.9037 | 43.43 s | — |
| XGB codes | 287,057 | 0.9127 | 2.13 s | 3.9 ms |
| XGB one-hot | 287,272 | 0.8930 | 3.03 s | 9.5 ms |
| CatBoost | 325,661 | 0.8801 | 14.16 s | 8.8 ms |
| CatBoost 15 trials | 354,648 | 0.8530 | 12.52 s | 3.5 ms |
| CatBoost 30 trials | 369,509 | 0.8367 | 35.24 s | 2.8 ms |

**Kumo Small** needed no task-specific gradient steps. Its first batch took 26.49 s including 26.15 s in prediction. **15-trial CatBoost** spent 12.51 s on tuning, round selection and fitting. It took 12.52 s in total. **One-hot XGBoost** took 3.03 s.

**Warm inference** times another complete batch with the inputs already prepared. The graph shows the median and full range across 3 repeats per Kumo size and 21 per tree configuration. CatBoost with 15 tuning trials took 3.5 ms per warm batch. One-hot XGBoost took 9.5 ms. The ten-batch estimate adds nine medians to the original first-batch total.

Medium and Large warm timings were measured in a follow-up session with the same CPU model, thread count, checkpoints, split and seed. One warm-up per size was excluded. Each prediction matched the original saved value. The first-batch measurements remain those from the original run. GPU performance and individual request latency have not been measured.

A dash means no repeat sample was recorded for that model. See the [standalone timing chart](share/Kumo_Timing.png) for the seven selected configurations.

![First batch and warm inference times](figures/13_training_and_inference.png)

## How the comparison works

1. Build profile groups without using asking price. Avoid splitting potential matches when missing categorical values may later be filled with a shared mode. Check that transformed feature vectors stay disjoint across partitions.
2. Hold out 828 test listings from 779 groups. Split the remaining 3,276 into 2,785 training and 491 validation listings. Fit preprocessing within each stage. The test sample includes 70 listings with unseen make–model combinations.
3. Share the same eight categories, three continuous fields and two flags across configurations. One-hot expansion produces 721 columns. Predict log1p price, then invert the transform and score in EGP. Kumo and frozen TabPFN-3 use the labeled development rows as context.
4. Use validation log RMSE to select tree counts. The 15- and 30-trial Optuna studies selected zero-based trials 7 and 19. Verify that each refit uses the winning parameters. The 30-trial model supports SHAP and residual diagnostics. The linear SGD control uses log1p mileage to stabilize updates in the presence of extreme odometer readings. Other models retain mileage in kilometres. The baseline, historical CatBoost recipe, four XGBoost runs, SGD, median control and one TabPFN-3 AdamW epoch are included.
5. Draw 5,000 paired bootstrap samples over held-out groups. Repeat four core models on two additional grouped splits. The observed relative reductions for Kumo Large versus one-hot XGBoost ranged from 37.4% to 41.8%. The holdouts overlap and represent a single marketplace snapshot. Their model rankings need confirmation on future listings. Comparable cars and sellers could still appear in different partitions.

The sample, transformations and held-out listings all changed from the previous filtered run. Comparing the two leaderboards cannot establish the effect of any single preprocessing rule.

## Reproduce the study

Use a fresh CPython 3.12 environment on Linux x86-64. Run the following from the repository root. The checks use the saved artifacts and do not download checkpoints.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m unittest discover -s tests -v
python tests/verify.py
```

Choose one command below per run. Run the resource-intensive jobs sequentially. The reference run used public local checkpoints without an access token. The first full run requires network access for about 1.46 GB of weights. The code verifies their hashes. Later runs can use the local cache.

```bash
# Two controls and all eight boosted tree configurations
python tools/run_classical.py
python tests/compare_run.py --classical classical_rerun

# All 15 configurations on the primary split
python run.py --primary-only --output rerun/primary
python tests/compare_run.py rerun/primary

# Include two additional four-model comparisons
python run.py --output rerun/full
```

The classical script writes to `classical_rerun/`. The other commands create an executed notebook and supporting files under the selected folder. Choose a fresh directory to keep runs separate. Run the benchmark notebook directly if you want to edit individual steps. Direct execution writes into the working directory. The notebook accepts the original `dubizzle_regression.csv` or the reduced input inside this repository. Run from the repository root so the notebook can find [the input snapshot](data/listings.csv). The dataset requires no separate download. Begin new splits from the source snapshot. The [clean table](data/clean_listings.csv) has already been imputed for the primary split.

## Reuse the pipeline

```python
from pathlib import Path
import pandas as pd
from carbench import Settings, prepare, make_fold
from carbench.classical import run_tree, base_cb

config = Settings(seed=42)
data, groups = prepare(pd.read_csv(Path("data/listings.csv")), config)
fold = make_fold(data, groups, config.seed, config)
result = run_tree(base_cb, fold, config)
print(result.metrics(fold))
```

The [package](carbench/) separates data transformations, scoring, timing, tree training and foundation-model inference. The standalone notebook includes equivalent function definitions. A syntax-tree test checks that the shared functions match their package implementations. An independent run of the classical script reproduced all 8,280 predictions, both winning parameter sets and both tree counts exactly. The row audit tracks all source rows, and a second set of checks recomputes the metrics from the saved predictions. Timings vary across runs.

## Evidence and files

| Question | Files |
|---|---|
| How did cleaning change the sample? | [All 4,116 source rows](results/row_audit.csv), [payment counts](results/payment_counts.csv), [data dictionary](data/README.md) |
| How did each configuration perform? | [All 15 scores](results/metrics.csv), [row predictions](results/predictions.csv), [error segments](results/segments.csv) |
| Are the inputs reproducible? | [Partitions](results/split.csv), [medians](results/medians.json), [environment and hashes](results/environment.json), [package lock](requirements.lock) |
| How did tuning work? | [15 trials](results/optuna_15.csv), [30 trials](results/optuna_30.csv), [winning settings](results/best_params.json), [learning curves](results/learning_curves.csv), [CatBoost export](results/catboost_car_price_model.cbm) |
| How stable was the result? | [Three splits](results/sensitivity.csv), [paired contrasts](results/paired_differences.csv), [error plots](figures/) |
| Where did the time go? | [Stage timings](results/timing.csv), [all 177 timed repeats](results/timing_repeats.csv), [Medium and Large follow-up, including excluded warm-ups](results/kumo_followup.csv) |
| Where is the original work? | [Unmodified 97-cell notebook](archive/Untitled25.ipynb) with its historical paths and outputs |
| What can I share? | [Post draft](share/LinkedIn_Post.txt), [carousel](share/Kumo_Carousel.pdf), [cover](share/Car_Prices.png), [editable charts](share/) |

## Model references

[NVIDIA Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) · [Structured Data Models](https://github.com/NVIDIA/structured-data-models) · [Prior Labs TabPFN-3](https://huggingface.co/Prior-Labs/tabpfn_3) · [CatBoost](https://catboost.ai/docs/en/) · [XGBoost](https://xgboost.readthedocs.io/) · [Optuna](https://optuna.readthedocs.io/)

Independent, non-commercial research. The archive excludes foundation-model weights and adapted checkpoints. Review the source data and model terms before redistributing any materials.
