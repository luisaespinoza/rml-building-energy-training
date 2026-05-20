from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def find_default_config() -> Path:
    """Find project_config.json whether scripts are run from repo root or src/."""
    candidates = [
        Path("configs/project_config.json"),
        Path("../configs/project_config.json"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else find_default_config()
    config_path = config_path.expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    config["__config_path"] = str(config_path)
    config["__config_dir"] = str(config_path.parent)
    if config_path.parent.name == "configs":
        project_root = config_path.parent.parent
    else:
        project_root = config_path.parent
    config["__project_root"] = str(project_root)
    return config


def project_root(config: dict[str, Any]) -> Path:
    return Path(config.get("__project_root", ".")).expanduser().resolve()


def resolve_project_path(config: dict[str, Any], path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return project_root(config) / p


def fetch_ucirepo_dataset(dataset_id: int = 242) -> pd.DataFrame:
    """Optional bootstrap only. Normal training should use the local XLSX/CSV file."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=dataset_id)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    return pd.concat([features, targets], axis=1)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported dataset file type: {path.suffix}. Use .xlsx, .xls, or .csv")


def load_dataset(config: dict[str, Any]) -> pd.DataFrame:
    data_cfg = config["data"]
    path = resolve_project_path(config, data_cfg["raw_data_path"])

    if path.exists():
        df = _read_table(path)
    elif data_cfg.get("fetch_ucirepo_if_missing", False):
        df = fetch_ucirepo_dataset(int(data_cfg.get("ucirepo_id", 242)))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False)
    else:
        raise FileNotFoundError(
            f"Missing dataset at {path}. Place ENB2012_data.xlsx there or update data.raw_data_path."
        )

    rename_columns = data_cfg.get("rename_columns", {})
    if rename_columns:
        df = df.rename(columns=rename_columns)
    return df


def target_columns(config: dict[str, Any]) -> list[str]:
    data_cfg = config["data"]
    if "target_columns" in data_cfg:
        return list(data_cfg["target_columns"])
    if "target_column" in data_cfg:
        return [str(data_cfg["target_column"])]
    raise KeyError("Expected data.target_columns or data.target_column in config")


def split_features_target(df: pd.DataFrame, config: dict[str, Any]):
    data_cfg = config["data"]
    targets = target_columns(config)
    missing_targets = [c for c in targets if c not in df.columns]
    if missing_targets:
        raise KeyError(f"Target column(s) not found: {missing_targets}. Available columns: {list(df.columns)}")

    drop_cols = [c for c in data_cfg.get("id_columns_to_drop", []) if c in df.columns]
    X = df.drop(columns=[*targets, *drop_cols])
    y = df[targets]
    return X, y


def make_preprocessor(config: dict[str, Any]) -> ColumnTransformer:
    data_cfg = config["data"]
    numeric = data_cfg.get("numeric_features", [])
    categorical = data_cfg.get("categorical_features", [])

    transformers = []
    if numeric:
        transformers.append(("numeric", StandardScaler(), numeric))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    if not transformers:
        raise ValueError("No numeric or categorical features configured.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_splits(X, y, config: dict[str, Any]):
    data_cfg = config["data"]
    seed = data_cfg.get("random_seed", 314)
    test_size = data_cfg.get("test_size", 0.15)
    validation_size = data_cfg.get("validation_size", 0.15)

    is_classification = config["project"]["task_type"] in {"binary_classification", "multiclass_classification"}
    stratify = y if is_classification else None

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
