from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def export_preprocessing_schema(preprocessor, config: dict[str, Any], input_dim: int, output_path: str | Path) -> None:
    """Export enough preprocessing metadata for browser-side reconstruction."""
    data_cfg = config["data"]
    numeric = data_cfg.get("numeric_features", [])
    categorical = data_cfg.get("categorical_features", [])

    schema: dict[str, Any] = {
        "input_dim": input_dim,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "numeric_means": {},
        "numeric_scales": {},
        "categories": {},
        "feature_names_out": [],
    }

    if numeric:
        scaler = preprocessor.named_transformers_["numeric"]
        schema["numeric_means"] = {name: float(value) for name, value in zip(numeric, scaler.mean_)}
        schema["numeric_scales"] = {name: float(value) for name, value in zip(numeric, scaler.scale_)}
        schema["feature_names_out"].extend(numeric)

    if categorical:
        encoder = preprocessor.named_transformers_["categorical"]
        for name, cats in zip(categorical, encoder.categories_):
            schema["categories"][name] = [str(cat) for cat in cats]
            schema["feature_names_out"].extend([f"{name}_{cat}" for cat in cats])

    if len(schema["feature_names_out"]) != input_dim:
        raise ValueError(
            f"Schema feature count mismatch: {len(schema['feature_names_out'])} names for input_dim={input_dim}"
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
        f.write("\n")
