# Minimal Deployable ML Training Template

A domain-agnostic training repository template for small predictive models that can be exported for static browser deployment.

This repository owns:

- dataset loading and cleaning
- train/validation/test splitting
- preprocessing fit on the training split only
- model training and evaluation
- compact deployment-model selection
- export of browser-ready artifacts
- model card, dataset attribution, and responsible-use documentation

The paired web app repository should consume exported artifacts only. It should not train models, convert checkpoints, or depend on Python.

## Repository Pattern

```text
training repo
  data preparation
  model training
  evaluation
  artifact export
  documentation

web app repo
  static frontend
  local browser inference
  examples
  UX and deployment
```

## Deployment Artifacts

The training repo should export:

```text
artifacts/deployment/
  best_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

The web app should copy or consume those files at:

```text
public/artifacts/deployment/
  best_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

## Customize This Template

Replace the placeholders below for each project:

| Placeholder | Meaning |
|---|---|
| `PROJECT_NAME` | Human-readable project title |
| `PROJECT_SLUG` | Repo/app slug |
| `DOMAIN` | Domain such as energy, healthcare, manufacturing, finance, education |
| `PREDICTION_TASK` | Plain-language prediction task |
| `TARGET_COLUMN` | Dataset target column |
| `NUMERIC_FEATURES` | Numeric raw inputs |
| `CATEGORICAL_FEATURES` | Categorical raw inputs |
| `ID_COLUMNS_TO_DROP` | Identifier columns not used by model |
| `PRIMARY_METRIC` | Main benchmark-selection metric |
| `DEPLOYMENT_METRIC` | Main deployment tradeoff metric |
| `RESPONSIBLE_USE_LIMITS` | Clear non-production caveats |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Expected Workflow

```bash
python src/train.py --config configs/project_config.json
python src/evaluate.py --config configs/project_config.json
python src/export_to_onnx.py --config configs/project_config.json
```

## Outputs

Training and evaluation outputs should be written to:

```text
artifacts/models/
artifacts/deployment/
reports/
```

Large raw datasets and generated artifacts may be excluded from Git depending on project needs. Commit final deployment artifacts only when the paired web app needs a stable copy.

## Deployment-Model Selection Principle

The best benchmark model is not automatically the deployment model.

Select the browser-deployment candidate using a tradeoff among:

- acceptable predictive performance
- small artifact size
- fast local inference
- simple preprocessing
- browser compatibility
- clear portfolio narrative
- no backend, no API keys, no paid inference service

Document both:

1. best predictive benchmark
2. selected deployment model and why it was selected

## Responsible Use

This template is for educational and portfolio demos. Each project must define its own responsible-use boundaries, validation needs, privacy assumptions, fairness considerations, and production limitations.
