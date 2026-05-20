from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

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
from metrics import classification_metrics, regression_metrics
from model import MODEL_SPECS, build_model
from schema import export_preprocessing_schema


def as_target_array(y) -> np.ndarray:
    arr = np.asarray(y).astype("float32")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def resolve_model_names(config: dict[str, Any], cli_model_names: list[str] | None) -> list[str]:
    if cli_model_names:
        names = cli_model_names
    else:
        names = config.get("training", {}).get("model_names", list(MODEL_SPECS.keys()))

    unknown = [name for name in names if name not in MODEL_SPECS]
    if unknown:
        raise ValueError(f"Unknown model name(s): {unknown}. Options: {sorted(MODEL_SPECS)}")

    # Preserve requested order while removing duplicates.
    return list(dict.fromkeys(names))


def make_criterion(task_type: str) -> nn.Module:
    return nn.BCEWithLogitsLoss() if task_type == "binary_classification" else nn.MSELoss()


def train_one_model(
    *,
    name: str,
    input_dim: int,
    output_dim: int,
    task_type: str,
    targets: list[str],
    X_train_np: np.ndarray,
    y_train_np: np.ndarray,
    X_val_np: np.ndarray,
    y_val_np: np.ndarray,
    X_test_np: np.ndarray,
    y_test_np: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    # Re-seed per architecture for reproducibility independent of loop order.
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_model(name, input_dim=input_dim, output_dim=output_dim)
    criterion = make_criterion(task_type)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"].get("learning_rate", 1e-3)),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    epochs = int(config["training"].get("epochs", 1000))
    patience = int(config["training"].get("patience", epochs))
    min_delta = float(config["training"].get("min_delta", 1e-8))

    Xtr = torch.from_numpy(X_train_np)
    ytr = torch.from_numpy(y_train_np)
    Xvl = torch.from_numpy(X_val_np)
    yvl = torch.from_numpy(y_val_np)

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    train_start = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(Xtr), ytr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(Xvl), yvl).item())

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    fit_seconds = perf_counter() - train_start

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    predict_start = perf_counter()
    with torch.no_grad():
        raw = model(torch.from_numpy(X_test_np)).numpy()
    predict_seconds = perf_counter() - predict_start

    if task_type == "binary_classification":
        preds = 1.0 / (1.0 + np.exp(-raw))
        metrics = classification_metrics(y_test_np.ravel(), preds.ravel())
    else:
        metrics = regression_metrics(y_test_np, raw, target_names=targets)

    report = {
        "model_name": name,
        "model_hidden_sizes": MODEL_SPECS[name],
        "parameter_count": count_parameters(model),
        "input_dim": input_dim,
        "output_dim": output_dim,
        "target_columns": targets,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "best_val_loss": best_val_loss,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "test_metrics": metrics,
    }
    return model, report


def flatten_report_row(report: dict[str, Any]) -> dict[str, Any]:
    row = {k: v for k, v in report.items() if k != "test_metrics"}
    row.update(report["test_metrics"])
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(find_default_config()))
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset/order of model sizes to train, e.g. --models tiny small medium large",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    root = project_root(config)
    task_type = config["project"]["task_type"]
    targets = target_columns(config)
    seed = int(config["data"].get("random_seed", 314))
    selected = config["deployment"].get("selected_model_name", "tiny")
    model_names = resolve_model_names(config, args.models)

    if selected not in MODEL_SPECS:
        raise ValueError(f"deployment.selected_model_name={selected!r} is not in {sorted(MODEL_SPECS)}")
    if selected not in model_names:
        model_names.append(selected)

    torch.manual_seed(seed)
    np.random.seed(seed)

    df = load_dataset(config)
    X, y = split_features_target(df, config)
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y, config)

    preprocessor = make_preprocessor(config)
    X_train_np = preprocessor.fit_transform(X_train).astype("float32")
    X_val_np = preprocessor.transform(X_val).astype("float32")
    X_test_np = preprocessor.transform(X_test).astype("float32")

    y_train_np = as_target_array(y_train)
    y_val_np = as_target_array(y_val)
    y_test_np = as_target_array(y_test)

    input_dim = X_train_np.shape[1]
    output_dim = y_train_np.shape[1]

    models_dir = root / "artifacts" / "models"
    deployment_dir = root / "artifacts" / "deployment"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    deployment_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_reports: list[dict[str, Any]] = []
    selected_model_state = None

    for name in model_names:
        model, report = train_one_model(
            name=name,
            input_dim=input_dim,
            output_dim=output_dim,
            task_type=task_type,
            targets=targets,
            X_train_np=X_train_np,
            y_train_np=y_train_np,
            X_val_np=X_val_np,
            y_val_np=y_val_np,
            X_test_np=X_test_np,
            y_test_np=y_test_np,
            config=config,
            seed=seed,
        )

        checkpoint_path = models_dir / f"{name}.pt"
        torch.save(model.state_dict(), checkpoint_path)
        report["checkpoint_path"] = str(checkpoint_path.relative_to(root))
        report["checkpoint_size_bytes"] = int(checkpoint_path.stat().st_size)
        all_reports.append(report)

        if name == selected:
            selected_model_state = deepcopy(model.state_dict())

    if selected_model_state is None:
        raise RuntimeError(f"Selected deployment model {selected!r} was not trained.")

    # Compatibility file for older scripts/docs: this remains the selected deployment model,
    # not necessarily the strongest raw benchmark.
    torch.save(selected_model_state, models_dir / "best_model.pt")
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    export_preprocessing_schema(preprocessor, config, input_dim, deployment_dir / "preprocessing_schema.json")

    sort_metric = "mean_rmse" if task_type != "binary_classification" else "roc_auc"
    reverse = task_type == "binary_classification"
    sorted_reports = sorted(
        all_reports,
        key=lambda r: r["test_metrics"].get(sort_metric, float("-inf") if reverse else float("inf")),
        reverse=reverse,
    )
    best_raw_model_name = sorted_reports[0]["model_name"]

    summary = {
        "project": config["project"],
        "trained_model_names": model_names,
        "selected_deployment_model_name": selected,
        "best_raw_model_name": best_raw_model_name,
        "selection_note": (
            "best_model.pt is kept as the selected deployment model for compatibility; "
            "best_raw_model_name records the strongest model by the primary test metric."
        ),
        "input_dim": input_dim,
        "output_dim": output_dim,
        "target_columns": targets,
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "models": sorted_reports,
    }

    (reports_dir / "evaluation_metrics_by_model.json").write_text(
        json.dumps(sorted_reports, indent=2), encoding="utf-8"
    )
    (reports_dir / "evaluation_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    rows = [flatten_report_row(r) for r in sorted_reports]
    pd.DataFrame(rows).to_csv(reports_dir / "evaluation_metrics_by_model.csv", index=False)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
