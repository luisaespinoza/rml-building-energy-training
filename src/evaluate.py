from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_config.json")
    args = parser.parse_args()

    metrics_path = Path("reports/evaluation_metrics.json")
    if not metrics_path.exists():
        raise FileNotFoundError("Run src/train.py first to generate reports/evaluation_metrics.json")

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
