# Notice

This repository contains software and documentation for the **Building Energy Design Explorer** training pipeline, a minimal deployable ML project for estimating building heating and cooling loads from early-stage design attributes.

## Project Scope

This repository is the training-side source of truth. It owns:

- dataset loading and preprocessing
- train/validation/test splitting
- classical benchmark evaluation
- shared multi-output neural-network training
- dedicated single-target neural-network training
- model-size and artifact-size comparison
- browser-ready artifact export
- model card, dataset attribution, and responsible-use documentation

The paired browser application should consume exported artifacts only. It should not train models or depend on Python.

## Dataset Notice

This project uses the Energy Efficiency dataset from the UCI Machine Learning Repository:

```text
Tsanas, A. & Xifara, A. (2012). Energy Efficiency [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51307.
```

The UCI dataset page lists the dataset under the Creative Commons Attribution 4.0 International license (CC BY 4.0). The dataset is not authored by this repository's maintainer. See `DATASET_ATTRIBUTION.md` for dataset source, license, processing, and citation details.

## Software License Notice

Repository source code is licensed under the MIT License unless otherwise noted. See `LICENSE`.

The MIT License applies to this repository's code and project documentation. It does not override third-party dataset licenses, dependency licenses, or source attribution requirements.

## Dependency Notice

This project may use open-source Python packages including, but not limited to:

- NumPy
- pandas
- scikit-learn
- PyTorch
- joblib
- openpyxl
- ONNX / ONNX Runtime for export or validation workflows

Each dependency is governed by its own license. Users are responsible for reviewing dependency licenses before redistribution or production use.

## No Engineering Certification

The models and reports in this repository are educational portfolio artifacts. They are not certified building-energy simulations, engineering calculations, code-compliance tools, or production design recommendations.

Any real-world use would require independent validation by qualified building-energy, mechanical, architectural, and/or sustainability professionals.
