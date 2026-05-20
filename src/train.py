from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from data import load_config, load_dataset, make_preprocessor, make_splits, split_features_target
from metrics import classification_metrics, regression_metrics
from model import MODEL_SPECS, build_model
from schema import export_preprocessing_schema


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_config.json")
    args = parser.parse_args()

    config = load_config(args.config)
    task_type = config["project"]["task_type"]
    seed = config["data"].get("random_seed", 314)
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = load_dataset(config)
    X, y = split_features_target(df, config)
    X_train, X_val, X_test, y_train, y_val, y_test = make_splits(X, y, config)

    preprocessor = make_preprocessor(config)
    X_train_np = preprocessor.fit_transform(X_train).astype("float32")
    X_val_np = preprocessor.transform(X_val).astype("float32")
    X_test_np = preprocessor.transform(X_test).astype("float32")

    y_train_np = np.asarray(y_train).astype("float32").reshape(-1, 1)
    y_val_np = np.asarray(y_val).astype("float32").reshape(-1, 1)
    y_test_np = np.asarray(y_test).astype("float32").reshape(-1, 1)

    input_dim = X_train_np.shape[1]
    output_dim = 1 if task_type != "multi_output_regression" else y_train_np.shape[1]
    selected = config["deployment"].get("selected_model_name", "tiny")
    model = build_model(selected, input_dim=input_dim, output_dim=output_dim)

    is_classification = task_type == "binary_classification"
    criterion = nn.BCEWithLogitsLoss() if is_classification else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"].get("learning_rate", 1e-3))
    epochs = config["training"].get("epochs", 1000)

    Xtr = torch.from_numpy(X_train_np)
    ytr = torch.from_numpy(y_train_np)
    Xvl = torch.from_numpy(X_val_np)
    yvl = torch.from_numpy(y_val_np)

    best_state = None
    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(Xtr), ytr)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(Xvl), yvl).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        raw = model(torch.from_numpy(X_test_np)).squeeze().numpy()
    if is_classification:
        preds = 1.0 / (1.0 + np.exp(-raw))
        metrics = classification_metrics(y_test_np.ravel(), preds)
    else:
        metrics = regression_metrics(y_test_np, raw)

    Path("artifacts/models").mkdir(parents=True, exist_ok=True)
    Path("artifacts/deployment").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), f"artifacts/models/{selected}.pt")
    torch.save(model.state_dict(), "artifacts/models/best_model.pt")
    joblib.dump(preprocessor, "artifacts/models/preprocessor.joblib")
    export_preprocessing_schema(preprocessor, config, input_dim, "artifacts/deployment/preprocessing_schema.json")

    report = {
        "project": config["project"],
        "selected_model_name": selected,
        "model_hidden_sizes": MODEL_SPECS[selected],
        "input_dim": input_dim,
        "best_val_loss": best_val_loss,
        "test_metrics": metrics,
    }
    with Path("reports/evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
