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
from metrics import regression_metrics
from model import MODEL_SPECS, build_single_target_model, count_parameters
from schema import export_preprocessing_schema


def as_target_array(y) -> np.ndarray:
    arr = np.asarray(y).astype("float32")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def resolve_model_names(config: dict[str, Any], cli_model_names: list[str] | None) -> list[str]:
    if cli_model_names:
        names = cli_model_names
    else:
        names = config.get("training", {}).get("model_names", list(MODEL_SPECS.keys()))

    unknown = [name for name in names if name not in MODEL_SPECS]
    if unknown:
        raise ValueError(f"Unknown model name(s): {unknown}. Options: {sorted(MODEL_SPECS)}")

    return list(dict.fromkeys(names))


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def train_one_target_model(
    *,
    architecture_name: str,
    target_name: str,
    target_index: int,
    input_dim: int,
    X_train_np: np.ndarray,
    y_train_np: np.ndarray,
    X_val_np: np.ndarray,
    y_val_np: np.ndarray,
    X_test_np: np.ndarray,
    y_test_np: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> tuple[torch.nn.Module, np.ndarray, dict[str, Any]]:
    # Offset the seed by target and architecture so results are reproducible,
    # but independent of loop order.
    arch_offset = list(MODEL_SPECS.keys()).index(architecture_name) * 1000
    local_seed = seed + arch_offset + target_index
    torch.manual_seed(local_seed)
    np.random.seed(local_seed)

    model = build_single_target_model(architecture_name, input_dim=input_dim)
    criterion: nn.Module = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"].get("learning_rate", 1e-3)),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    epochs = int(config["training"].get("epochs", 1000))
    patience = int(config["training"].get("patience", epochs))
    min_delta = float(config["training"].get("min_delta", 1e-8))

    Xtr = torch.from_numpy(X_train_np)
    ytr = torch.from_numpy(y_train_np[:, [target_index]])
    Xvl = torch.from_numpy(X_val_np)
    yvl = torch.from_numpy(y_val_np[:, [target_index]])

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    train_start = perf_counter()

    epoch = 0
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

    metrics = regression_metrics(y_test_np[:, [target_index]], raw, target_names=[target_name])

    report = {
        "architecture_name": architecture_name,
        "target_name": target_name,
        "model_hidden_sizes": MODEL_SPECS[architecture_name],
        "parameter_count": count_parameters(model),
        "input_dim": input_dim,
        "output_dim": 1,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "best_val_loss": best_val_loss,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "test_metrics": metrics,
    }
    return model, raw, report


def flatten_report_row(report: dict[str, Any]) -> dict[str, Any]:
    row = {k: v for k, v in report.items() if k != "test_metrics"}
    row.update(report["test_metrics"])
    return row


def maybe_load_shared_reports(reports_dir: Path) -> dict[str, dict[str, Any]]:
    path = reports_dir / "evaluation_metrics_by_model.json"
    if not path.exists():
        return {}
    reports = json.loads(path.read_text(encoding="utf-8"))
    return {str(r.get("model_name")): r for r in reports}


def build_comparison_rows(
    dedicated_summary_by_arch: list[dict[str, Any]],
    shared_reports_by_arch: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dedicated in dedicated_summary_by_arch:
        arch = dedicated["architecture_name"]
        row = {
            "architecture_name": arch,
            "dedicated_total_parameter_count": dedicated["total_parameter_count"],
            "dedicated_total_checkpoint_size_bytes": dedicated["total_checkpoint_size_bytes"],
            "dedicated_mean_mae": dedicated["combined_test_metrics"].get("mean_mae"),
            "dedicated_mean_rmse": dedicated["combined_test_metrics"].get("mean_rmse"),
            "dedicated_mean_r2": dedicated["combined_test_metrics"].get("mean_r2"),
        }
        shared = shared_reports_by_arch.get(arch)
        if shared:
            row.update(
                {
                    "shared_parameter_count": shared.get("parameter_count"),
                    "shared_checkpoint_size_bytes": shared.get("checkpoint_size_bytes"),
                    "shared_mean_mae": shared.get("test_metrics", {}).get("mean_mae"),
                    "shared_mean_rmse": shared.get("test_metrics", {}).get("mean_rmse"),
                    "shared_mean_r2": shared.get("test_metrics", {}).get("mean_r2"),
                    "delta_mean_mae_dedicated_minus_shared": (
                        dedicated["combined_test_metrics"].get("mean_mae")
                        - shared.get("test_metrics", {}).get("mean_mae")
                    ),
                    "delta_mean_rmse_dedicated_minus_shared": (
                        dedicated["combined_test_metrics"].get("mean_rmse")
                        - shared.get("test_metrics", {}).get("mean_rmse")
                    ),
                }
            )
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(find_default_config()))
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset/order of architecture sizes, e.g. --models tiny small medium large",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    root = project_root(config)
    task_type = config["project"]["task_type"]
    if task_type != "multi_output_regression":
        raise ValueError("train_dedicated_nets.py is intended for multi_output_regression projects.")

    targets = target_columns(config)
    if len(targets) < 2:
        raise ValueError("Dedicated-net comparison needs at least two target columns.")

    seed = int(config["data"].get("random_seed", 314))
    model_names = resolve_model_names(config, args.models)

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

    models_dir = root / "artifacts" / "models" / "dedicated"
    deployment_dir = root / "artifacts" / "deployment"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    deployment_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Re-exporting the shared preprocessor keeps this script self-contained.
    # Dedicated models use the same input preprocessing as shared models.
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    export_preprocessing_schema(preprocessor, config, input_dim, deployment_dir / "preprocessing_schema.json")

    per_target_reports: list[dict[str, Any]] = []
    architecture_summaries: list[dict[str, Any]] = []

    for architecture_name in model_names:
        target_predictions: list[np.ndarray] = []
        target_reports: list[dict[str, Any]] = []
        states: dict[str, dict[str, torch.Tensor]] = {}

        for target_index, target_name in enumerate(targets):
            model, raw, report = train_one_target_model(
                architecture_name=architecture_name,
                target_name=target_name,
                target_index=target_index,
                input_dim=input_dim,
                X_train_np=X_train_np,
                y_train_np=y_train_np,
                X_val_np=X_val_np,
                y_val_np=y_val_np,
                X_test_np=X_test_np,
                y_test_np=y_test_np,
                config=config,
                seed=seed,
            )

            checkpoint_name = f"{architecture_name}_{safe_name(target_name)}.pt"
            checkpoint_path = models_dir / checkpoint_name
            torch.save(model.state_dict(), checkpoint_path)
            report["checkpoint_path"] = str(checkpoint_path.relative_to(root))
            report["checkpoint_size_bytes"] = int(checkpoint_path.stat().st_size)

            target_predictions.append(raw.reshape(-1, 1))
            target_reports.append(report)
            per_target_reports.append(report)
            states[target_name] = deepcopy(model.state_dict())

        combined_pred = np.concatenate(target_predictions, axis=1)
        combined_metrics = regression_metrics(y_test_np, combined_pred, target_names=targets)
        total_checkpoint_size = int(sum(r["checkpoint_size_bytes"] for r in target_reports))
        total_params = int(sum(r["parameter_count"] for r in target_reports))
        total_fit_seconds = float(sum(r["fit_seconds"] for r in target_reports))
        total_predict_seconds = float(sum(r["predict_seconds"] for r in target_reports))

        bundle_path = models_dir / f"{architecture_name}_dedicated_bundle.pt"
        torch.save(
            {
                "architecture_name": architecture_name,
                "model_hidden_sizes": MODEL_SPECS[architecture_name],
                "input_dim": input_dim,
                "target_columns": targets,
                "state_dicts": states,
            },
            bundle_path,
        )

        architecture_summaries.append(
            {
                "architecture_name": architecture_name,
                "model_hidden_sizes": MODEL_SPECS[architecture_name],
                "input_dim": input_dim,
                "output_dim_per_net": 1,
                "target_columns": targets,
                "total_parameter_count": total_params,
                "total_checkpoint_size_bytes": total_checkpoint_size,
                "bundle_checkpoint_path": str(bundle_path.relative_to(root)),
                "bundle_checkpoint_size_bytes": int(bundle_path.stat().st_size),
                "total_fit_seconds": total_fit_seconds,
                "total_predict_seconds": total_predict_seconds,
                "combined_test_metrics": combined_metrics,
                "target_models": target_reports,
            }
        )

    sorted_architecture_summaries = sorted(
        architecture_summaries,
        key=lambda r: r["combined_test_metrics"]["mean_rmse"],
    )
    sorted_per_target_reports = sorted(
        per_target_reports,
        key=lambda r: (r["architecture_name"], r["target_name"]),
    )

    shared_reports_by_arch = maybe_load_shared_reports(reports_dir)
    comparison_rows = build_comparison_rows(sorted_architecture_summaries, shared_reports_by_arch)

    summary = {
        "project": config["project"],
        "experiment": "dedicated_single_target_nets",
        "trained_architecture_names": model_names,
        "target_columns": targets,
        "input_dim": input_dim,
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "selection_note": (
            "Each architecture is trained as one single-output MLP per target. "
            "Combined metrics stack the per-target predictions in target_columns order."
        ),
        "best_dedicated_architecture_name": sorted_architecture_summaries[0]["architecture_name"],
        "architectures": sorted_architecture_summaries,
    }

    (reports_dir / "dedicated_nets_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (reports_dir / "dedicated_nets_by_target.json").write_text(
        json.dumps(sorted_per_target_reports, indent=2), encoding="utf-8"
    )

    pd.DataFrame([flatten_report_row(r) for r in sorted_per_target_reports]).to_csv(
        reports_dir / "dedicated_nets_by_target.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "architecture_name": r["architecture_name"],
                "model_hidden_sizes": r["model_hidden_sizes"],
                "input_dim": r["input_dim"],
                "output_dim_per_net": r["output_dim_per_net"],
                "total_parameter_count": r["total_parameter_count"],
                "total_checkpoint_size_bytes": r["total_checkpoint_size_bytes"],
                "bundle_checkpoint_size_bytes": r["bundle_checkpoint_size_bytes"],
                "total_fit_seconds": r["total_fit_seconds"],
                "total_predict_seconds": r["total_predict_seconds"],
                **r["combined_test_metrics"],
            }
            for r in sorted_architecture_summaries
        ]
    ).to_csv(reports_dir / "dedicated_nets_by_architecture.csv", index=False)

    if comparison_rows:
        pd.DataFrame(comparison_rows).to_csv(reports_dir / "shared_vs_dedicated_nets.csv", index=False)
        (reports_dir / "shared_vs_dedicated_nets.json").write_text(
            json.dumps(comparison_rows, indent=2), encoding="utf-8"
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
