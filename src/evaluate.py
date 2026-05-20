from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data import find_default_config, load_config, project_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(find_default_config()))
    parser.add_argument("--model", default=None, help="Optional model name to print from the multi-model report.")
    parser.add_argument("--csv", action="store_true", help="Print the flattened CSV-style table instead of JSON.")
    args = parser.parse_args()

    config = load_config(args.config)
    reports_dir = project_root(config) / "reports"
    summary_path = reports_dir / "evaluation_metrics.json"
    by_model_path = reports_dir / "evaluation_metrics_by_model.json"
    csv_path = reports_dir / "evaluation_metrics_by_model.csv"

    if not summary_path.exists():
        raise FileNotFoundError(f"Run train.py first to generate {summary_path}")

    if args.csv:
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing flattened report: {csv_path}")
        df = pd.read_csv(csv_path)
        print(df.to_string(index=False))
        return

    if args.model:
        if not by_model_path.exists():
            raise FileNotFoundError(f"Missing per-model report: {by_model_path}")
        reports = json.loads(by_model_path.read_text(encoding="utf-8"))
        matches = [report for report in reports if report.get("model_name") == args.model]
        if not matches:
            available = [report.get("model_name") for report in reports]
            raise ValueError(f"No report for model {args.model!r}. Available: {available}")
        print(json.dumps(matches[0], indent=2))
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
