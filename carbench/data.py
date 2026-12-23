"""Normalize Dubizzle exports and fit leakage-safe, grouped partitions."""

import re
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder


@dataclass(frozen=True)
class Settings:
    data_file: str = "dubizzle_regression.csv"
    threads: int = 4
    seed: int = 42
    members: int = 4
    repeat_seeds: tuple = (137, 2026)
    anchor_year: int = 2027
    holdout: float = 0.20
    validation: float = 0.15
    max_rounds: int = 3000
    patience: int = 150
    bootstrap_draws: int = 5000
    tree_repeats: int = 21
    kumo_repeats: int = 3
    finetune_epochs: int = 1


cats = [
    "brand",
    "model",
    "transmission",
    "fuel_type",
    "condition",
    "body_type",
    "color",
    "payment_options",
]

raw_nums = ["year", "kilometers", "engine_capacity_cc"]

fields = cats + raw_nums + ["price", "city"]


def load_source(raw_path, public_path):
    if raw_path.is_file() or public_path.is_file():
        source = raw_path if raw_path.is_file() else public_path
        print("Reading", source)
        return pd.read_csv(source, encoding="utf-8-sig")
    raise FileNotFoundError(
        "Run from the project root with data/listings.csv, or supply dubizzle_regression.csv."
    )


def clean_listings(raw, anchor_year):
    """Match the source notebook's duplicate key, then apply its fixed cleaning rules."""
    d = raw[fields].copy()
    d.insert(0, "row", np.arange(len(d)))
    # Drop only exact repeats on the 13 retained columns, before editing or imputing.
    d = d.drop_duplicates(subset=fields).drop(columns="city").reset_index(drop=True)
    for col in raw_nums + ["price"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    assert (d.price > 0).all() and d.year.between(1900, anchor_year).all()

    # Remove appended ad details. Keep every payment category and every missing entry.
    for col in ["payment_options", "color"]:
        d[col] = d[col].str.split("\n").str[0].str.strip().replace("", np.nan)
    d["color"] = d.color.replace({"Blue- Navy Blue": "Blue"})
    body_names = [
        "Sports / Coupe",
        "Small city car",
        "Van / Bus",
        "Convertible",
        "Hatchback",
        "Pickup",
        "Estate",
        "Sedan",
        "SUV",
        "MPV",
        "4X4",
    ]
    pattern = (
        r"^\s*(" + "|".join(map(re.escape, sorted(body_names, key=len, reverse=True))) + r")\b"
    )
    d["body_type"] = d.body_type.str.extract(pattern, expand=False).fillna(d.body_type)
    electric = d.fuel_type.eq("Electric")
    d.loc[d.condition.eq("Used") & d.kilometers.lt(1000), "kilometers"] = np.nan
    d.loc[~electric & d.engine_capacity_cc.lt(600), "engine_capacity_cc"] = np.nan
    d.loc[electric, "engine_capacity_cc"] = 0.0

    d["car_age"] = anchor_year - d.year
    for c in ["engine_capacity_cc", "price", "kilometers", "car_age"]:
        d[c + "_log"] = np.log1p(d[c])
    d["engine_capacity_cc_sqrt"] = np.sqrt(d.engine_capacity_cc)
    return d


def profile_ids(data):
    """Group possible matches even when a category will later be filled by a fold's mode."""
    stable = [
        "brand",
        "model",
        "transmission",
        "fuel_type",
        "condition",
        "car_age",
        "kilometers",
        "engine_capacity_cc",
    ]
    keys = data[stable].copy()
    # Grouping uses no price or learned statistics. Missing numeric fields have explicit flags.
    block = keys.groupby(stable, dropna=False, sort=True).ngroup()
    for col in ["payment_options", "body_type", "color"]:
        unknown_in_block = data[col].isna().groupby(block).transform("any")
        keys[col] = data[col].mask(unknown_in_block, "__any__")
    return keys.groupby(list(keys.columns), dropna=False, sort=True).ngroup().to_numpy()


nums = ["car_age_log", "kilometers", "engine_capacity_cc_sqrt", "engine_missing", "mileage_missing"]

features = cats + nums

source_columns = cats + ["car_age", "kilometers", "engine_capacity_cc"]


@dataclass(frozen=True)
class TrainingMedians:
    """Numeric medians and categorical modes learned together on the fitting partition."""

    engine_cc: float
    kilometers: float
    modes: dict[str, str]

    @classmethod
    def fit(cls, X_train):
        median_cc = X_train["engine_capacity_cc"].median()
        median_km = X_train["kilometers"].median()
        if not np.isfinite([median_cc, median_km]).all():
            raise ValueError("Training data must contain an observed value for each numeric field.")
        modes = {}
        for col in cats:
            mode = X_train[col].mode(dropna=True)
            modes[col] = str(mode.iloc[0]) if len(mode) else "Unknown"
        return cls(float(median_cc), float(median_km), modes)

    def transform(self, frame):
        X = frame[source_columns].copy()
        X["engine_missing"] = X.engine_capacity_cc.isna().astype("int8")
        X["mileage_missing"] = X.kilometers.isna().astype("int8")
        X["engine_capacity_cc"] = X["engine_capacity_cc"].fillna(self.engine_cc)
        X["kilometers"] = X["kilometers"].fillna(self.kilometers)
        for col, mode in self.modes.items():
            X[col] = X[col].fillna(mode).astype(str)
        X["engine_capacity_cc_sqrt"] = np.sqrt(X.engine_capacity_cc)
        X["car_age_log"] = np.log1p(X.car_age)
        assert not X[features].isna().any().any()
        assert np.isfinite(X[nums]).all().all()
        return X[features]


def encode(mode, left, right):
    """Fit a category vocabulary on the left partition only."""
    if mode == "native":
        return None, left.copy(), right.copy()
    if mode not in {"codes", "ohe"}:
        raise ValueError(f"Unknown representation {mode}")
    if mode == "codes":
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        cat = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    numeric = "passthrough"
    transformer = ColumnTransformer(
        [("cat", cat, cats), ("num", numeric, nums)], sparse_threshold=1.0
    )
    return transformer, transformer.fit_transform(left), transformer.transform(right)


@dataclass
class Fold:
    seed: int
    train: np.ndarray
    val: np.ndarray
    dev: np.ndarray
    test: np.ndarray
    inner: TrainingMedians
    final: TrainingMedians
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_dev: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_dev: np.ndarray
    truth: np.ndarray
    support: np.ndarray
    groups: np.ndarray
    rows: np.ndarray


def partition(ids, groups, fraction, seed):
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(
            ids, groups=groups[ids]
        )
    )
    return ids[a], ids[b]


def make_fold(data, groups, seed, config):
    dev, test = partition(np.arange(len(data)), groups, config.holdout, seed)
    train, val = partition(dev, groups, config.validation, config.seed)
    assert sorted(np.r_[train, val, test]) == list(range(len(data)))
    for a, b in [(dev, test), (train, val)]:
        assert set(groups[a]).isdisjoint(groups[b])
    training = TrainingMedians.fit(data.iloc[train])
    refit = TrainingMedians.fit(data.iloc[dev])
    X_train = training.transform(data.iloc[train])
    X_val = training.transform(data.iloc[val])
    X_dev = refit.transform(data.iloc[dev])
    X_test = refit.transform(data.iloc[test])
    for left, right in [(X_train, X_val), (X_dev, X_test)]:
        assert left.merge(right, how="inner", on=features).empty
    pairs = data.brand + " / " + data.model
    support = pairs.iloc[test].map(pairs.iloc[dev].value_counts()).fillna(0).to_numpy(int)
    target = data.price_log.to_numpy()
    return Fold(
        seed,
        train,
        val,
        dev,
        test,
        training,
        refit,
        X_train,
        X_val,
        X_dev,
        X_test,
        target[train],
        target[val],
        target[dev],
        data.price.to_numpy(float)[test],
        support,
        groups[test],
        data.row.to_numpy()[test],
    )


def save_split(fold, data, groups, out):
    assignments = np.full(len(data), "train", dtype=object)
    assignments[fold.val], assignments[fold.test] = "validation", "test"
    manifest = pd.DataFrame(dict(row=data.row, group=groups, partition=assignments))
    manifest.to_csv(out / "split.csv", index=False)
    # This export is the final feature matrix. Always start new splits from listings.csv.
    clean = fold.final.transform(data)
    clean.insert(0, "row", data.row)
    clean["price_egp"] = data.price
    clean.to_csv("data/clean_listings.csv", index=False)
    return manifest


def prepare(raw, config=Settings()):
    """Return normalized data and stable profile IDs suitable for make_fold()."""
    data = clean_listings(raw, config.anchor_year)
    groups = profile_ids(data)
    return data, groups
