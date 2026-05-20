from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from data import find_default_config, load_config, project_root, target_columns
from model import MODEL_SPECS, build_model


def resolve_path(root: Path, path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate


def export_model_to_onnx(model: torch.nn.Module, input_dim: int, onnx_path: Path) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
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


def load_state_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return torch.load(path, map_location="cpu")


def export_shared_model(
    *,
    config: dict[str, Any],
    root: Path,
    deployment_dir: Path,
    input_dim: int,
    selected: str,
    checkpoint: Path | None,
) -> dict[str, Any]:
    targets = target_columns(config)
    output_dim = len(targets)
    checkpoint_path = checkpoint or root / "artifacts" / "models" / f"{selected}.pt"

    model = build_model(selected, input_dim=input_dim, output_dim=output_dim)
    model.load_state_dict(load_state_dict(checkpoint_path))

    onnx_path = deployment_dir / "best_model.onnx"
    export_model_to_onnx(model, input_dim, onnx_path)

    return {
        "model_mode": "shared_multi_output",
        "selected_model_name": selected,
        "model_hidden_sizes": MODEL_SPECS[selected],
        "input_dim": input_dim,
        "output_dim": output_dim,
        "target_columns": targets,
        "onnx_path": str(onnx_path.relative_to(root)),
        "checkpoint_path": str(checkpoint_path.relative_to(root)),
    }


def export_dedicated_pair(
    *,
    config: dict[str, Any],
    root: Path,
    deployment_dir: Path,
    input_dim: int,
    selected: str,
    checkpoint_dir: Path | None,
) -> dict[str, Any]:
    targets = target_columns(config)
    if len(targets) < 2:
        raise ValueError("Dedicated export expects at least two target columns.")

    base_dir = checkpoint_dir or root / "artifacts" / "models" / "dedicated"
    exported_models = []

    for target in targets:
        checkpoint_path = base_dir / f"{selected}_{target}.pt"
        model = build_model(selected, input_dim=input_dim, output_dim=1)
        model.load_state_dict(load_state_dict(checkpoint_path))

        safe_target = target.lower().replace("load", "_load")
        # Preserve stable, explicit filenames for browser code.
        if target == "HeatingLoad":
            filename = "heating_load_model.onnx"
        elif target == "CoolingLoad":
            filename = "cooling_load_model.onnx"
        else:
            filename = f"{safe_target}_model.onnx"

        onnx_path = deployment_dir / filename
        export_model_to_onnx(model, input_dim, onnx_path)

        exported_models.append(
            {
                "target_name": target,
                "architecture_name": selected,
                "model_hidden_sizes": MODEL_SPECS[selected],
                "input_dim": input_dim,
                "output_dim": 1,
                "onnx_path": str(onnx_path.relative_to(root)),
                "checkpoint_path": str(checkpoint_path.relative_to(root)),
            }
        )

    bundle_path = base_dir / f"{selected}_dedicated_bundle.pt"
    bundle_rel = str(bundle_path.relative_to(root)) if bundle_path.exists() else None

    return {
        "model_mode": "dedicated_single_target_pair",
        "selected_model_name": f"{selected}_dedicated_pair",
        "selected_architecture_name": selected,
        "model_hidden_sizes": MODEL_SPECS[selected],
        "input_dim": input_dim,
        "output_dim": len(targets),
        "target_columns": targets,
        "prediction_assembly": {
            "type": "ordered_target_stack",
            "order": targets,
            "description": "Run each single-target ONNX model on the same preprocessed input and concatenate predictions in target_columns order.",
        },
        "models": exported_models,
        "bundle_checkpoint_path": bundle_rel,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(find_default_config()))
    parser.add_argument(
        "--mode",
        choices=["dedicated", "shared"],
        default="dedicated",
        help="Export dedicated single-target ONNX pair by default; use shared for the older two-output model.",
    )
    parser.add_argument(
        "--architecture",
        default=None,
        help="Architecture to export. Defaults to deployment.selected_dedicated_model_name, then deployment.selected_model_name, then tiny.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Shared-mode checkpoint path. Ignored for dedicated mode.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Dedicated-mode checkpoint directory containing <architecture>_<target>.pt files.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    root = project_root(config)
    deployment_dir = root / config["deployment"].get("output_dir", "artifacts/deployment")
    deployment_dir.mkdir(parents=True, exist_ok=True)

    schema_path = deployment_dir / "preprocessing_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Missing preprocessing schema at {schema_path}. Run train.py or train_dedicated_nets.py first.")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    input_dim = int(schema["input_dim"])

    selected = args.architecture or config.get("deployment", {}).get(
        "selected_dedicated_model_name",
        config.get("deployment", {}).get("selected_model_name", "tiny"),
    )
    if selected not in MODEL_SPECS:
        raise ValueError(f"Unknown architecture: {selected}. Options: {sorted(MODEL_SPECS)}")

    if args.mode == "shared":
        export_info = export_shared_model(
            config=config,
            root=root,
            deployment_dir=deployment_dir,
            input_dim=input_dim,
            selected=selected,
            checkpoint=resolve_path(root, args.checkpoint) if args.checkpoint else None,
        )
    else:
        export_info = export_dedicated_pair(
            config=config,
            root=root,
            deployment_dir=deployment_dir,
            input_dim=input_dim,
            selected=selected,
            checkpoint_dir=resolve_path(root, args.checkpoint_dir) if args.checkpoint_dir else None,
        )

    manifest = {
        "project": config["project"],
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "preprocessing_schema": str(schema_path.relative_to(root)),
        "exporter": {
            "script": "src/export_to_onnx.py",
            "mode": args.mode,
            "opset_version": 17,
        },
        **export_info,
    }

    manifest_path = deployment_dir / "deployment_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
