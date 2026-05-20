from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from data import load_config
from model import MODEL_SPECS, build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_config.json")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    selected = config["deployment"].get("selected_model_name", "tiny")
    schema_path = Path("artifacts/deployment/preprocessing_schema.json")
    if not schema_path.exists():
        raise FileNotFoundError("Missing preprocessing schema. Run training first.")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    input_dim = int(schema["input_dim"])

    checkpoint = Path(args.checkpoint or f"artifacts/models/{selected}.pt")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    output_dim = 1
    model = build_model(selected, input_dim=input_dim, output_dim=output_dim)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    out_dir = Path(config["deployment"].get("output_dir", "artifacts/deployment"))
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "best_model.onnx"
    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logit_or_prediction"],
        dynamic_axes={"input": {0: "batch"}, "logit_or_prediction": {0: "batch"}},
        opset_version=17,
    )

    manifest = {
        "project": config["project"],
        "selected_model_name": selected,
        "model_hidden_sizes": MODEL_SPECS[selected],
        "input_dim": input_dim,
        "onnx_path": str(onnx_path),
        "preprocessing_schema": str(schema_path),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (out_dir / "deployment_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
