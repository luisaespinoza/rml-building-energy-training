from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from data import find_default_config, load_config, project_root, target_columns
from model import MODEL_SPECS, build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(find_default_config()))
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    root = project_root(config)
    selected = config["deployment"].get("selected_model_name", "tiny")
    deployment_dir = root / config["deployment"].get("output_dir", "artifacts/deployment")
    schema_path = deployment_dir / "preprocessing_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Missing preprocessing schema at {schema_path}. Run train.py first.")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    input_dim = int(schema["input_dim"])
    output_dim = len(target_columns(config))

    checkpoint = Path(args.checkpoint).expanduser() if args.checkpoint else root / "artifacts" / "models" / f"{selected}.pt"
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    model = build_model(selected, input_dim=input_dim, output_dim=output_dim)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    deployment_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = deployment_dir / "best_model.onnx"
    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["prediction"],
        dynamic_axes={"input": {0: "batch"}, "prediction": {0: "batch"}},
        opset_version=17,
    )

    manifest = {
        "project": config["project"],
        "selected_model_name": selected,
        "model_hidden_sizes": MODEL_SPECS[selected],
        "input_dim": input_dim,
        "output_dim": output_dim,
        "target_columns": target_columns(config),
        "onnx_path": str(onnx_path.relative_to(root)),
        "preprocessing_schema": str(schema_path.relative_to(root)),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (deployment_dir / "deployment_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
