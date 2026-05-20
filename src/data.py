from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(config: dict[str, Any]) -> pd.DataFrame:
    path = Path(config["data"]["raw_data_path"])
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame, config: dict[str, Any]):
    data_cfg = config["data"]
    target = data_cfg["target_column"]
    drop_cols = [c for c in data_cfg.get("id_columns_to_drop", []) if c in df.columns]
    if target not in df.columns:
        raise KeyError(f"Target column not found: {target}")
    X = df.drop(columns=[target, *drop_cols])
    y = df[target]
    return X, y


def make_preprocessor(config: dict[str, Any]) -> ColumnTransformer:
    data_cfg = config["data"]
    numeric = data_cfg.get("numeric_features", [])
    categorical = data_cfg.get("categorical_features", [])
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="drop",
    )


def make_splits(X, y, config: dict[str, Any]):
    data_cfg = config["data"]
    seed = data_cfg.get("random_seed", 314)
    test_size = data_cfg.get("test_size", 0.15)
    validation_size = data_cfg.get("validation_size", 0.15)

    stratify = y if config["project"]["task_type"] in {"binary_classification", "multiclass_classification"} else None
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify
    )

    val_fraction_of_train_val = validation_size / (1.0 - test_size)
    stratify_train_val = y_train_val if stratify is not None else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction_of_train_val,
        random_state=seed,
        stratify=stratify_train_val,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
