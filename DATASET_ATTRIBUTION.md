# Dataset Attribution

## Dataset Name

Energy Efficiency Dataset

## Source

Tsanas, A. & Xifara, A. (2012). *Energy Efficiency* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51307

The dataset was introduced alongside:

Tsanas, A., & Xifara, A. (2012). *Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools*. Energy and Buildings, 49, 560-567. https://doi.org/10.1016/j.enbuild.2012.03.003

## Repository Page

UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/242/energy+efficiency

## Dataset Description

The dataset contains simulated building energy-performance records. Each row represents one building-design configuration generated from variations in building geometry, orientation, glazing area, and glazing distribution.

The prediction task is to estimate two continuous targets:

- `Y1` / `HeatingLoad`
- `Y2` / `CoolingLoad`

from eight design attributes:

| Raw column | Project column | Role |
|---|---|---|
| `X1` | `RelativeCompactness` | Feature |
| `X2` | `SurfaceArea` | Feature |
| `X3` | `WallArea` | Feature |
| `X4` | `RoofArea` | Feature |
| `X5` | `OverallHeight` | Feature |
| `X6` | `Orientation` | Feature |
| `X7` | `GlazingArea` | Feature |
| `X8` | `GlazingAreaDistribution` | Feature |
| `Y1` | `HeatingLoad` | Target |
| `Y2` | `CoolingLoad` | Target |

Dataset size used in this project:

- 768 rows
- 8 input features
- 2 continuous targets
- no identifier columns used for modeling

## License / Terms

The UCI Machine Learning Repository page lists the Energy Efficiency dataset under the Creative Commons Attribution 4.0 International license (CC BY 4.0).

CC BY 4.0 allows sharing and adaptation for any purpose, provided appropriate credit is given.

This repository's software code is licensed separately under the repository `LICENSE` file. The dataset remains governed by its own source license and attribution requirements.

## Access Date

Accessed for this project on 2026-05-20.

## Local File Used

The training pipeline expects the dataset at:

```text
data/raw/ENB2012_data.xlsx
```

The project can load the original Excel file directly. During preprocessing, the raw column names are renamed to project-specific readable names using the mapping listed above.

## Processing Notes

This project uses the dataset as a compact surrogate-model deployment case study rather than as a pure benchmark reproduction.

Processing steps:

1. Load the local Excel file.
2. Rename raw columns `X1`-`X8`, `Y1`, and `Y2` to descriptive project names.
3. Split the dataset into train, validation, and test sets using a fixed random seed.
4. Fit preprocessing only on the training split.
5. Train and evaluate classical baselines, shared multi-output neural networks, and dedicated single-target neural networks.
6. Export browser-ready model artifacts and preprocessing metadata for a paired static web app.

Current split sizes:

| Split | Rows |
|---|---:|
| Train | 536 |
| Validation | 116 |
| Test | 116 |

## Redistribution Notes

If this repository includes `data/raw/ENB2012_data.xlsx`, retain this attribution file and cite the UCI dataset and original authors. If the dataset is excluded from the repository, users should obtain it from the UCI Machine Learning Repository and place it at the expected local path.

## Citation

Preferred dataset citation:

```text
Tsanas, A. & Xifara, A. (2012). Energy Efficiency [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51307.
```
