# Building Energy Design Explorer — Training Repository

This repository trains compact machine-learning surrogate models for estimating building heating and cooling loads from early-stage design attributes. It is part of a minimal deployable ML portfolio pattern: train and evaluate models offline, export compact browser-ready artifacts, and use a separate static web app for local inference and interactive design exploration.

The original Energy Efficiency dataset is commonly used as a benchmark for heating-load and cooling-load prediction. This project uses the dataset differently: as a compact surrogate-model deployment case study. The goal is not only to reproduce benchmark accuracy, but to test whether small exported models can support a non-trivial browser-side workflow: estimating loads, sweeping design variables, comparing alternatives, and exploring local design tradeoffs without a backend.

This project extends the minimal deployable ML pattern beyond a single predictive model. The training repo compares classical baselines, shared multi-output neural networks, and dedicated target-specific neural networks. The goal is to identify a compact surrogate architecture that is small enough for static browser deployment but expressive enough to support interactive design-space exploration.
## Project Summary

**Project name:** Building Energy Design Explorer  
**Task type:** Multi-output regression  
**Inputs:** 8 building-design attributes  
**Targets:** HeatingLoad and CoolingLoad  
**Deployment strategy:** static browser inference with ONNX + preprocessing schema  
**Selected deployment direction:** dedicated Tiny neural networks, one per target, pending ONNX export path

The paired web app should consume exported artifacts only. It should not train models, convert checkpoints, or depend on Python.

```text
training repo
  data loading
  preprocessing
  classical benchmarking
  shared neural-network training
  dedicated target-specific neural-network training
  evaluation reports
  deployment artifact export

web app repo
  static frontend
  local browser inference
  sensitivity analysis
  nearby-design search
  UX and deployment
```

## Dataset

This project uses the UCI Energy Efficiency dataset:

> Tsanas, A. & Xifara, A. (2012). Energy Efficiency [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51307

The local dataset file is expected at:

```text
data/raw/ENB2012_data.xlsx
```

The raw Excel columns are renamed during loading:

| Raw column | Project column |
|---|---|
| X1 | RelativeCompactness |
| X2 | SurfaceArea |
| X3 | WallArea |
| X4 | RoofArea |
| X5 | OverallHeight |
| X6 | Orientation |
| X7 | GlazingArea |
| X8 | GlazingAreaDistribution |
| Y1 | HeatingLoad |
| Y2 | CoolingLoad |

The current split is:

| Split | Rows |
|---|---:|
| Train | 536 |
| Validation | 116 |
| Test | 116 |

## Why This Is More Than a Basic Regression Demo

A simple version of this project would train one model to predict two numbers. This repository goes further by comparing three modeling strategies:

1. **Classical benchmark models** — linear models, tree ensembles, support-vector regression, KNN, and dummy baselines.
2. **Shared multi-output neural networks** — one ANN predicts both HeatingLoad and CoolingLoad.
3. **Dedicated target-specific neural networks** — one ANN is trained for HeatingLoad and another separate ANN is trained for CoolingLoad.

This tests an important modeling question: heating and cooling load are physically related, but are they coupled enough that a shared neural representation is better, or does browser-deployable capacity work better when each target gets its own specialized model?

The current result is meaningful: the dedicated Tiny pair is small enough for browser deployment, but performs better than the shared Tiny model and slightly better than the shared Large model on aggregate test error.

## Classical Benchmark Results

The classical benchmark suite gives a sanity-check reference before selecting a browser-deployable neural surrogate.

| Rank | Model | Mean MAE | Mean RMSE | Mean R² | Heating MAE | Cooling MAE |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Gradient Boosting | 0.580 | 0.841 | 0.9916 | 0.316 | 0.845 |
| 2 | Extra Trees | 0.566 | 1.046 | 0.9855 | 0.294 | 0.838 |
| 3 | Random Forest | 0.623 | 1.089 | 0.9843 | 0.327 | 0.919 |
| 4 | Decision Tree | 0.676 | 1.276 | 0.9776 | 0.355 | 0.998 |
| 5 | RBF SVR | 0.875 | 1.308 | 0.9800 | 0.597 | 1.152 |
| 6 | KNN | 1.502 | 2.235 | 0.9485 | 1.267 | 1.737 |
| 7 | Linear Regression | 2.066 | 2.927 | 0.9124 | 1.860 | 2.273 |
| 8 | Lasso | 2.066 | 2.928 | 0.9124 | 1.861 | 2.271 |
| 9 | Ridge | 2.067 | 2.929 | 0.9123 | 1.870 | 2.265 |
| 10 | Dummy Mean | 9.175 | 10.004 | -0.0015 | 9.338 | 9.013 |

**Best classical benchmark:** Gradient Boosting by mean RMSE.

The classical results confirm that nonlinear methods are necessary for strong performance on this dataset. They also provide context for the neural deployment models: the browser model does not need to beat every offline benchmark, but it should be compact, fast, and accurate enough to support interactive design exploration.

## Shared Multi-Output ANN Results

The shared ANN family uses one model with two outputs:

```text
input -> shared hidden layers -> [HeatingLoad, CoolingLoad]
```

| Model | Hidden sizes | Params | Checkpoint | Mean MAE | Mean RMSE | Mean R² | Heating MAE | Cooling MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny | [32, 16] | 850 | 5,674 bytes | 0.682 | 0.998 | 0.9882 | 0.439 | 0.925 |
| Small | [64, 32] | 2,722 | 13,172 bytes | 0.788 | 1.155 | 0.9857 | 0.639 | 0.938 |
| Medium | [128, 64, 32] | 11,554 | 48,948 bytes | 0.713 | 1.002 | 0.9892 | 0.581 | 0.846 |
| Large | [256, 128, 64, 32] | 45,602 | 185,564 bytes | 0.661 | 0.923 | 0.9904 | 0.477 | 0.845 |

**Best raw shared ANN:** Large by mean RMSE.  
**Best deployment-style shared ANN:** Tiny, because it remains close to Large while being dramatically smaller.

## Dedicated Single-Target ANN Results

The dedicated-network experiment trains one model per target for each architecture:

```text
Heating model: input -> hidden layers -> HeatingLoad
Cooling model: input -> hidden layers -> CoolingLoad
```

For each architecture, the reported metrics stack the HeatingLoad and CoolingLoad predictions in target order.

| Architecture | Hidden sizes per net | Total params | Bundle size | Mean MAE | Mean RMSE | Mean R² | Heating MAE | Cooling MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny dedicated pair | [32, 16] | 1,666 | 11,410 bytes | 0.642 | 0.936 | 0.9905 | 0.489 | 0.795 |
| Small dedicated pair | [64, 32] | 5,378 | 26,338 bytes | 0.667 | 0.997 | 0.9886 | 0.479 | 0.855 |
| Medium dedicated pair | [128, 64, 32] | 23,042 | 98,214 bytes | 0.685 | 0.960 | 0.9889 | 0.423 | 0.948 |
| Large dedicated pair | [256, 128, 64, 32] | 91,138 | 371,778 bytes | 0.675 | 0.982 | 0.9893 | 0.462 | 0.887 |

**Best dedicated architecture:** Tiny dedicated pair by mean RMSE.

This is the key result so far. The dedicated Tiny pair improves over the shared Tiny model while remaining extremely small:

| Comparison | Mean MAE | Mean RMSE | Mean R² | Approx. artifact size |
|---|---:|---:|---:|---:|
| Shared Tiny | 0.682 | 0.998 | 0.9882 | 5,674 bytes |
| Shared Large | 0.661 | 0.923 | 0.9904 | 185,564 bytes |
| Dedicated Tiny pair | 0.642 | 0.936 | 0.9905 | 11,410 bytes bundle |

The dedicated Tiny pair is slightly worse than Gradient Boosting, but it is small, neural, portable, and suitable for browser deployment. It also demonstrates that minimal deployable ML can support non-trivial model-selection questions, not just a single toy predictor.

## Current Modeling Interpretation

HeatingLoad and CoolingLoad are related because they share the same building-design inputs, but the experiment suggests that a fully shared neural representation is not necessarily optimal for compact deployment.

The dedicated Tiny pair appears to allocate its small capacity more effectively:

- HeatingLoad gets its own early stopping trajectory and loss surface.
- CoolingLoad, which is consistently harder, gets its own model capacity.
- The combined artifact remains tiny enough for static browser deployment.
- The pair beats the shared Tiny model and is competitive with much larger shared networks.

This supports a stronger project thesis:

> Minimal deployable ML does not mean trivial ML. It means carefully scoped ML systems whose models, preprocessing contracts, evaluation reports, and deployment artifacts are small enough to run locally, but rigorous enough to support meaningful decision workflows.

## Deployment-Model Selection

The best predictive benchmark and the selected deployment architecture are not automatically the same.

Current candidates:

| Role | Model |
|---|---|
| Best classical benchmark | Gradient Boosting |
| Best raw shared ANN | Shared Large ANN |
| Best dedicated ANN | Dedicated Tiny pair |
| Recommended browser deployment direction | Dedicated Tiny pair |

The recommended deployment direction is now the **Dedicated Tiny pair**, pending final ONNX export support for either:

1. two separate ONNX files, one for each target, or
2. one wrapper ONNX model that contains both dedicated subnetworks and returns `[HeatingLoad, CoolingLoad]`.

Either route is viable. The second route may be cleaner for the browser app because it preserves the existing single-model inference contract.

## Deployment Artifact Contract

The training repo should export browser-ready artifacts to:

```text
artifacts/deployment/
  best_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

The paired web app should copy or consume them at:

```text
public/artifacts/deployment/
  best_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

For the dedicated-network path, this contract may become:

```text
artifacts/deployment/
  heating_model.onnx
  cooling_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

or remain:

```text
artifacts/deployment/
  best_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

if a wrapper model is exported.

The browser app should always use the exported preprocessing schema. A model without the exact train-fitted preprocessing contract is not a valid deployment artifact.

## Browser-Side App Logic

The web app should perform interactive design exploration after the model is trained and exported.

The browser should own:

- form inputs and examples
- exact preprocessing reconstruction
- ONNX Runtime Web inference
- one-profile heating/cooling estimates
- total-load calculation
- heating-vs-cooling balance interpretation
- one-feature sensitivity sweeps
- nearby-design candidate generation
- local alternative ranking

The training repo should export enough metadata for the browser to stay honest, especially valid feature ranges and observed discrete values.

Example future design-space metadata:

```json
{
  "design_space": {
    "RelativeCompactness": [0.62, 0.64, 0.66, 0.69, 0.71, 0.74, 0.76, 0.79, 0.82, 0.86, 0.90, 0.98],
    "OverallHeight": [3.5, 7.0],
    "Orientation": [2, 3, 4, 5],
    "GlazingArea": [0.0, 0.1, 0.25, 0.4],
    "GlazingAreaDistribution": [0, 1, 2, 3, 4, 5]
  }
}
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If reading the Excel dataset fails, install Excel support:

```bash
python -m pip install openpyxl
```

## Recommended Workflow

Run classical benchmarks:

```bash
python src/benchmark_models.py --config configs/project_config.json
```

Train shared multi-output neural networks:

```bash
python src/train.py --config configs/project_config.json
```

Train dedicated target-specific neural networks:

```bash
python src/train_dedicated_nets.py --config configs/project_config.json
```

Review evaluation reports:

```bash
python src/evaluate.py --config configs/project_config.json
python src/evaluate.py --config configs/project_config.json --csv
```

Export deployment artifacts:

```bash
python src/export_to_onnx.py --config configs/project_config.json
```

## Outputs

```text
reports/
  benchmark_results.csv
  benchmark_results.json
  evaluation_metrics.json
  evaluation_metrics_by_model.csv
  evaluation_metrics_by_model.json
  dedicated_nets_metrics.json
  dedicated_nets_by_target.csv
  dedicated_nets_by_target.json
  dedicated_nets_by_architecture.csv
  shared_vs_dedicated_nets.csv
  shared_vs_dedicated_nets.json

artifacts/models/
  tiny.pt
  small.pt
  medium.pt
  large.pt
  best_model.pt
  preprocessor.joblib

artifacts/models/dedicated/
  tiny_HeatingLoad.pt
  tiny_CoolingLoad.pt
  tiny_dedicated_bundle.pt
  small_HeatingLoad.pt
  small_CoolingLoad.pt
  small_dedicated_bundle.pt
  medium_HeatingLoad.pt
  medium_CoolingLoad.pt
  medium_dedicated_bundle.pt
  large_HeatingLoad.pt
  large_CoolingLoad.pt
  large_dedicated_bundle.pt

artifacts/deployment/
  best_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

## Repository Pattern

This repository owns:

- dataset loading and cleaning
- train/validation/test splitting
- preprocessing fit on the training split only
- classical model benchmarking
- shared ANN training and evaluation
- dedicated single-target ANN training and evaluation
- compact deployment-model selection
- export of browser-ready artifacts
- model card, dataset attribution, and responsible-use documentation

The paired web app repository owns:

- static frontend
- local browser inference
- design-space interaction
- sensitivity analysis
- alternative-design search
- privacy and responsible-use communication
- GitHub Pages deployment

## Responsible Use

This is an educational and portfolio-oriented surrogate-model demo. It is not a substitute for professional building-energy simulation, engineering review, code compliance analysis, or production energy modeling.

Before production use, a similar system would require:

- independent validation on relevant buildings and climate assumptions
- review by qualified building-energy professionals
- uncertainty analysis
- scope and domain-boundary documentation
- security and privacy review for any user-entered data
- careful communication that outputs are estimates, not certified engineering results

The paired browser app should clearly state that user inputs stay local in the browser and are not collected, stored, or transmitted.

## Bottom Line

This project demonstrates that minimal deployable ML can scale beyond trivial demos. The training repo evaluates classical models, shared neural networks, and dedicated target-specific neural networks. The most promising deployment result so far is a pair of dedicated Tiny ANNs: small enough for static browser deployment, but strong enough to support meaningful local design-space exploration.
