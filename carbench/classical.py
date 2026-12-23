"""Classical regressors and Optuna. Importing this module does not load neural checkpoints."""

from dataclasses import dataclass
from time import perf_counter as clock
import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from .data import encode, cats
from .evaluate import Result, prices, measure


def control(fold, config, linear):
    start = clock()
    if linear:
        # Only continuous variables should be standardized. A rare 0/1 flag can explode after scaling.
        a, b = fold.X_dev.copy(), fold.X_test.copy()
        # Keep all odometer readings. Compress the extreme tail before the SGD updates.
        for data in (a, b):
            data["kilometers"] = np.log1p(data["kilometers"])
        continuous = ["car_age_log", "kilometers", "engine_capacity_cc_sqrt"]
        scaler = StandardScaler()
        a[continuous] = scaler.fit_transform(a[continuous])
        b[continuous] = scaler.transform(b[continuous])
        _, left, right = encode("ohe", a, b)
        shift = fold.y_dev.mean()
        est = SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=0.0001,
            learning_rate="invscaling",
            eta0=0.02,
            max_iter=250,
            tol=None,
            random_state=config.seed,
        )
    else:
        left, right = np.zeros((len(fold.dev), 1)), np.zeros((len(fold.test), 1))
        shift, est = 0.0, DummyRegressor(strategy="median")
    ready = clock()
    est.fit(left, fold.y_dev - shift)
    fitted = clock()
    pred, seconds, _ = measure(lambda: prices(est.predict(right) + shift))
    return Result(
        "SGD + one-hot" if linear else "Median",
        "Control",
        pred,
        ready - start,
        0.0,
        fitted - ready,
        seconds,
        left.shape[1] if linear else 0,
        "250 epochs" if linear else "1 constant",
        train_prediction=prices(est.predict(left) + shift),
    )


@dataclass(frozen=True)
class TreeSpec:
    name: str
    kind: str
    encoding: str
    params: dict


def new_tree(spec, config, rounds, patience=None):
    if spec.kind == "CatBoost":
        return CatBoostRegressor(
            iterations=rounds,
            cat_features=cats,
            loss_function="RMSE",
            random_seed=config.seed,
            thread_count=config.threads,
            verbose=False,
            allow_writing_files=False,
            **spec.params,
        )
    if spec.kind != "XGBoost":
        raise ValueError(spec.kind)
    return XGBRegressor(
        n_estimators=rounds,
        tree_method="hist",
        eval_metric="rmse",
        random_state=config.seed,
        n_jobs=config.threads,
        early_stopping_rounds=patience,
        **spec.params,
    )


def choose_rounds(spec, fold, config):
    _, a, b = encode(spec.encoding, fold.X_train, fold.X_val)
    selector = new_tree(spec, config, config.max_rounds, config.patience)
    if spec.kind == "CatBoost":
        selector.fit(
            a, fold.y_train, eval_set=(b, fold.y_val), early_stopping_rounds=config.patience
        )
        rounds = selector.get_best_iteration() + 1
        h = selector.get_evals_result()
        learn, valid = h["learn"]["RMSE"], h["validation"]["RMSE"]
    else:
        selector.fit(a, fold.y_train, eval_set=[(a, fold.y_train), (b, fold.y_val)], verbose=False)
        rounds = selector.best_iteration + 1
        h = selector.evals_result()
        learn, valid = h["validation_0"]["rmse"], h["validation_1"]["rmse"]
    return rounds, pd.DataFrame(
        dict(
            round=np.arange(1, len(learn) + 1),
            train=learn,
            validation=valid,
            chosen=rounds,
            model=spec.name,
        )
    )


def predict_tree(model, kind, matrix, config):
    if kind == "CatBoost":
        return prices(model.predict(matrix, thread_count=config.threads))
    return prices(model.predict(matrix))


def run_tree(spec, fold, config, search_s=0.0, repeats=0):
    start = clock()
    rounds, history = choose_rounds(spec, fold, config)
    selected = clock()
    encoder, left, right = encode(spec.encoding, fold.X_dev, fold.X_test)
    model = new_tree(spec, config, rounds)
    ready = clock()
    model.fit(left, fold.y_dev)
    fitted = clock()
    pred, seconds, warm = measure(lambda: predict_tree(model, spec.kind, right, config), repeats)
    depth = spec.params.get("depth", spec.params.get("max_depth"))
    return Result(
        spec.name,
        "Boosting",
        pred,
        ready - selected,
        selected - start + search_s,
        fitted - ready,
        seconds,
        left.shape[1],
        f"{rounds} trees · depth {depth}",
        train_prediction=predict_tree(model, spec.kind, left, config),
        estimator=model,
        encoder=encoder,
        history=history,
        warm_times=warm,
    )


base_cb = TreeSpec(
    "CatBoost", "CatBoost", "native", dict(depth=6, learning_rate=0.05, l2_leaf_reg=5)
)

legacy_cb = TreeSpec(
    "CatBoost legacy",
    "CatBoost",
    "native",
    dict(
        learning_rate=0.10103743715338818,
        depth=6,
        l2_leaf_reg=3.5225614860288905,
        random_strength=2.4691992328623273,
        bagging_temperature=0.635702886184274,
    ),
)


def search_cat(fold, config, n_trials, wide):
    """Seed the sampler, score on validation only and return the actual winning trial."""

    def objective(trial):
        params = dict(
            learning_rate=trial.suggest_float(
                "learning_rate", 0.01 if wide else 0.02, 0.15 if wide else 0.12, log=True
            ),
            depth=trial.suggest_int("depth", 4, 8 if wide else 7),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0 if wide else 2.0, 15.0),
            random_strength=trial.suggest_float("random_strength", 0.05 if wide else 0.1, 5.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 1.0),
            bootstrap_type="Bayesian",
        )
        spec = TreeSpec("Candidate", "CatBoost", "native", params)
        model = new_tree(spec, config, 500 if wide else 300)
        model.fit(
            fold.X_train,
            fold.y_train,
            eval_set=(fold.X_val, fold.y_val),
            early_stopping_rounds=40 if wide else 30,
        )
        trial.set_user_attr("rounds", model.get_best_iteration() + 1)
        return model.get_best_score()["validation"]["RMSE"]

    start = clock()
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.seed)
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    elapsed = clock() - start
    best_params = study.best_params.copy()
    result = dict(
        trials=n_trials,
        trial_number=study.best_trial.number,
        validation_log_rmse=study.best_value,
        search_s=elapsed,
        best_params=best_params,
        fixed_params={"bootstrap_type": "Bayesian"},
    )
    return study, result


xgb_default = dict(learning_rate=0.05, max_depth=6)

xgb_regularized = dict(
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.5,
    reg_lambda=1.5,
)

xgb_specs = [
    TreeSpec("XGB codes", "XGBoost", "codes", xgb_default),
    TreeSpec("XGB codes + reg", "XGBoost", "codes", xgb_regularized),
    TreeSpec("XGB one-hot", "XGBoost", "ohe", xgb_default),
    TreeSpec("XGB one-hot + reg", "XGBoost", "ohe", xgb_regularized),
]
