# Model Card: Building Energy Design Explorer

## Model Overview

This repository trains compact surrogate models for estimating building heating and cooling loads from early-stage design attributes.

The project compares:

1. classical benchmark regressors
2. shared multi-output neural networks
3. dedicated single-target neural networks

The current recommended browser-deployment direction is a **Dedicated Tiny pair**: one compact neural network for `HeatingLoad` and one compact neural network for `CoolingLoad`.

## Intended Use

The models are intended for educational and portfolio demonstration of minimal deployable ML:

- estimate heating and cooling load from simplified building-design inputs
- compare model families and architecture sizes
- export compact artifacts for static browser inference
- support browser-side what-if analysis, sensitivity sweeps, and nearby-design exploration

The downstream browser app should present outputs as approximate surrogate estimates, not engineering-certified results.

## Not Intended For

These models are not intended for:

- production building-energy simulation
- HVAC sizing
- building-code compliance
- architectural certification
- safety-critical or financial decisions
- automated design approval
- replacing professional engineering review
- use outside the dataset's represented design space without validation

## Dataset

Dataset: Energy Efficiency Dataset

Citation:

```text
Tsanas, A. & Xifara, A. (2012). Energy Efficiency [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51307.
```

The dataset contains 768 simulated building-design examples with 8 input features and 2 continuous targets.

Features:

| Project feature | Source column |
|---|---|
| `RelativeCompactness` | `X1` |
| `SurfaceArea` | `X2` |
| `WallArea` | `X3` |
| `RoofArea` | `X4` |
| `OverallHeight` | `X5` |
| `Orientation` | `X6` |
| `GlazingArea` | `X7` |
| `GlazingAreaDistribution` | `X8` |

Targets:

| Project target | Source column |
|---|---|
| `HeatingLoad` | `Y1` |
| `CoolingLoad` | `Y2` |

Current split:

| Split | Rows |
|---|---:|
| Train | 536 |
| Validation | 116 |
| Test | 116 |

## Preprocessing

The training pipeline:

- loads the local Excel dataset from `data/raw/ENB2012_data.xlsx`
- renames raw columns to descriptive project names
- fits preprocessing on the training split only
- applies the same fitted preprocessing to validation and test splits
- exports preprocessing metadata for browser-side reconstruction

Current input dimension after preprocessing: `8`.

## Model Families

### Classical Benchmarks

The classical benchmark suite includes:

- Dummy Mean
- Linear Regression
- Ridge
- Lasso
- KNN
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- RBF SVR

Current best classical benchmark by mean RMSE: **Gradient Boosting**.

### Shared Multi-Output ANNs

Shared models use one neural network with two outputs:

```text
input -> shared hidden layers -> [HeatingLoad, CoolingLoad]
```

Architectures:

| Name | Hidden sizes | Parameters |
|---|---:|---:|
| Tiny | `[32, 16]` | 850 |
| Small | `[64, 32]` | 2,722 |
| Medium | `[128, 64, 32]` | 11,554 |
| Large | `[256, 128, 64, 32]` | 45,602 |

### Dedicated Single-Target ANNs

Dedicated models train one neural network per target:

```text
Heating model: input -> hidden layers -> HeatingLoad
Cooling model: input -> hidden layers -> CoolingLoad
```

The dedicated experiment tests whether compact model capacity is better spent on one shared representation or two specialized target-specific predictors.

## Evaluation Metrics

Primary metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R²

Metrics are reported both as average multi-target metrics and per-target metrics for `HeatingLoad` and `CoolingLoad`.

## Current Results

### Classical Benchmark Summary

| Model | Mean MAE | Mean RMSE | Mean R² | Heating MAE | Cooling MAE |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.580 | 0.841 | 0.9916 | 0.316 | 0.845 |
| Extra Trees | 0.566 | 1.046 | 0.9855 | 0.294 | 0.838 |
| Random Forest | 0.623 | 1.089 | 0.9843 | 0.327 | 0.919 |
| Linear Regression | 2.066 | 2.927 | 0.9124 | 1.860 | 2.273 |
| Dummy Mean | 9.175 | 10.004 | -0.0015 | 9.338 | 9.013 |

### Shared Multi-Output ANN Summary

| Model | Parameters | Checkpoint | Mean MAE | Mean RMSE | Mean R² | Heating MAE | Cooling MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared Tiny | 850 | 5,674 bytes | 0.682 | 0.998 | 0.9882 | 0.439 | 0.925 |
| Shared Small | 2,722 | 13,172 bytes | 0.788 | 1.155 | 0.9857 | 0.639 | 0.938 |
| Shared Medium | 11,554 | 48,948 bytes | 0.713 | 1.002 | 0.9892 | 0.581 | 0.846 |
| Shared Large | 45,602 | 185,564 bytes | 0.661 | 0.923 | 0.9904 | 0.477 | 0.845 |

Best raw shared ANN: **Shared Large** by mean RMSE.

### Dedicated Single-Target ANN Summary

| Architecture | Total Parameters | Bundle Size | Mean MAE | Mean RMSE | Mean R² | Heating MAE | Cooling MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dedicated Tiny pair | 1,666 | 11,410 bytes | 0.642 | 0.936 | 0.9905 | 0.489 | 0.795 |
| Dedicated Small pair | 5,378 | 26,338 bytes | 0.667 | 0.997 | 0.9886 | 0.479 | 0.855 |
| Dedicated Medium pair | 23,042 | 98,214 bytes | 0.685 | 0.960 | 0.9889 | 0.423 | 0.948 |
| Dedicated Large pair | 91,138 | 371,778 bytes | 0.675 | 0.982 | 0.9893 | 0.462 | 0.887 |

Best dedicated architecture: **Dedicated Tiny pair** by mean RMSE.

## Deployment Selection

The current recommended deployment direction is the **Dedicated Tiny pair**.

Rationale:

- It beats the Shared Tiny model on aggregate test metrics.
- It is competitive with the much larger Shared Large model.
- It improves CoolingLoad MAE relative to Shared Tiny.
- It remains extremely small for static browser deployment.
- It supports the project thesis that minimal deployable ML can still include non-trivial architecture comparison and model-selection logic.

Key comparison:

| Candidate | Mean MAE | Mean RMSE | Mean R² | Artifact size |
|---|---:|---:|---:|---:|
| Shared Tiny | 0.682 | 0.998 | 0.9882 | 5,674 bytes |
| Shared Large | 0.661 | 0.923 | 0.9904 | 185,564 bytes |
| Dedicated Tiny pair | 0.642 | 0.936 | 0.9905 | 11,410 bytes bundle |

## Deployment Artifacts

The training repository should export browser-ready artifacts under:

```text
artifacts/deployment/
  best_model.onnx
  preprocessing_schema.json
  deployment_manifest.json
```

For the dedicated Tiny pair, deployment can use either:

1. two ONNX files, one for each target, or
2. one wrapper ONNX model that contains both target-specific subnetworks and returns `[HeatingLoad, CoolingLoad]`.

The wrapper option may be simpler for the browser app because it preserves a single inference contract.

## Limitations

- The dataset is small and simulated.
- Strong test performance is in-distribution only.
- The model does not include weather, climate zone, occupancy, HVAC system, material assemblies, utility rates, or emissions factors.
- The model is not calibrated for real buildings.
- The model does not produce uncertainty intervals.
- The model should not be used for professional design, certification, code compliance, or HVAC sizing.

## Ethical and Responsible Use Considerations

The dataset does not contain personal data. However, building-energy tools can influence decisions involving cost, comfort, sustainability, and infrastructure. The model should be presented as an approximate educational surrogate only.

Any production adaptation would require:

- independent engineering validation
- out-of-distribution testing
- uncertainty estimation
- data provenance and licensing review
- review by qualified building-energy professionals
- security and privacy review for any deployed app

## Recommended User-Facing Caveat

```text
This is an educational portfolio demo. Estimates are generated by a compact surrogate model trained on a small simulated dataset. The tool is not a certified building-energy simulator, HVAC sizing tool, or code-compliance system. Do not use it for production design decisions without independent professional validation.
```
