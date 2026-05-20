from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from data import (
    find_default_config,
    load_config,
    load_dataset,
    make_preprocessor,
    make_splits,
    project_root,
    split_features_target,
    target_columns,
)
from metrics import regression_metrics


def build_benchmark_models(seed: int) -> dict[str, object]:
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0, random_state=seed),
        "lasso": Lasso(alpha=0.001, max_iter=20000, random_state=seed),
        "knn": KNeighborsRegressor(n_neighbors=5, weights="distance"),
        "decision_tree": DecisionTreeRegressor(random_state=seed),
        "random_forest": RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=500, random_state=seed, n_jobs=-1),
        "gradient_boosting": MultiOutputRegressor(
            GradientBoostingRegressor(random_state=seed, n_estimators=300, learning_rate=0.05)
        ),
        "svr_rbf": MultiOutputRegressor(SVR(kernel="rbf", C=100.0, gamma="scale", epsilon=0.1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(find_default_config()))
    args = parser.parse_args()

    config = load_config(args.config)
    root = project_root(config)
    seed = int(config["data"].get("random_seed", 314))
    targets = target_columns(config)
    selected_models = set(config.get("benchmarks", {}).get("models", []))

    df = load_dataset(config)
    X, y = split_features_target(df, config)
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y, config)
    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)

    rows = []
    fitted = {}
    for name, estimator in build_benchmark_models(seed).items():
        if selected_models and name not in selected_models:
            continue

        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(config)),
            ("model", estimator),
        ])

        start = perf_counter()
        pipeline.fit(X_train_full, y_train_full)
        fit_seconds = perf_counter() - start

        start = perf_counter()
        y_pred = pipeline.predict(X_test)
        predict_seconds = perf_counter() - start

        metrics = regression_metrics(y_test.to_numpy(), y_pred, target_names=targets)
        rows.append({
            "model": name,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            **metrics,
        })
        fitted[name] = pipeline

    if not rows:
        raise ValueError("No benchmark models were selected. Check benchmarks.models in config.")

    report = pd.DataFrame(rows).sort_values("mean_rmse", ascending=True)

    reports_dir = root / "reports"
    benchmarks_dir = root / "artifacts" / "benchmarks"
    reports_dir.mkdir(parents=True, exist_ok=True)
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    report.to_csv(reports_dir / "benchmark_results.csv", index=False)
    (reports_dir / "benchmark_results.json").write_text(
        json.dumps(report.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )

    best_name = str(report.iloc[0]["model"])
    joblib.dump(fitted[best_name], benchmarks_dir / f"{best_name}.joblib")

    print(report.to_string(index=False))
    print(f"\nBest benchmark by mean_rmse: {best_name}")


if __name__ == "__main__":
    main()
