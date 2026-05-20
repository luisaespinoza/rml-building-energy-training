# Responsible Use

## Project

**Building Energy Design Explorer**

This project trains compact surrogate models to estimate building heating and cooling loads from eight early-stage design attributes. The intended downstream app is a static browser-based demo that performs local inference and interactive design-space exploration using exported model artifacts.

## Intended Use

This project is intended for:

- educational demonstration of minimal deployable ML
- portfolio demonstration of browser-ready machine-learning artifacts
- exploration of compact surrogate modeling for building-energy-style data
- comparison of classical baselines, shared multi-output neural networks, and dedicated target-specific neural networks
- non-production what-if exploration of design variables in a static browser app

Appropriate demo outputs include:

- estimated heating load
- estimated cooling load
- total estimated load
- local sensitivity sweeps
- nearby candidate design comparisons
- model-size and performance tradeoff explanations

## Not Intended For

This project is not intended for:

- production building-energy simulation
- HVAC sizing
- mechanical engineering design
- architectural certification
- building-code compliance
- legal, financial, or safety-critical decisions
- automated approval or rejection of building designs
- substitution for EnergyPlus, DOE-2, Ecotect, or professional simulation workflows
- prediction for buildings outside the design space represented by the dataset without validation

## Human Review Requirement

Any real-world use should be reviewed by qualified professionals. Model outputs should be treated as approximate surrogate estimates only, not authoritative engineering results.

For production or professional use, additional review would be required from relevant experts such as:

- building-energy modelers
- mechanical engineers
- architects
- sustainability consultants
- code-compliance reviewers
- security and privacy reviewers for any deployed software system

## Dataset Limitations

The dataset contains simulated examples generated from a constrained design space. It does not represent all residential or commercial buildings, climate zones, occupancy schedules, material assemblies, HVAC systems, operational patterns, or local code requirements.

Important limitations:

- The dataset has 768 samples.
- Inputs are simplified design attributes.
- Targets are simulated heating and cooling loads, not direct field measurements.
- The dataset does not include geography, climate zone, weather file, occupancy schedule, HVAC type, envelope material details, energy prices, emissions factors, or code-compliance information.
- Model performance should not be assumed to generalize outside the dataset's design space.

## Model Limitations

Current experiments show strong test performance on the held-out split, but the split comes from the same simulated dataset distribution. Strong in-distribution metrics do not prove real-world generalization.

Current findings:

- Classical Gradient Boosting is the strongest offline benchmark by mean RMSE.
- Shared multi-output neural networks can predict both targets from one model.
- Dedicated single-target Tiny neural networks currently provide the strongest compact neural deployment direction.
- The dedicated Tiny pair improves over the shared Tiny model while remaining extremely small.

These findings are useful for model-selection and deployment-design decisions, but they do not remove the need for independent validation.

## Privacy

The intended browser app should perform local inference. User-entered values should remain in the browser and should not be collected, stored, or transmitted unless the app is explicitly redesigned to do so and reviewed accordingly.

Recommended privacy language for the paired web app:

```text
User-entered values stay in the browser for local inference. This demo does not collect, store, or transmit user input.
```

## Fairness and Equity Considerations

The dataset does not contain personal demographic attributes. However, building-energy tools can still affect real-world decisions about housing, costs, investment, and sustainability. If adapted for real use, reviewers should consider whether the model or UI could systematically favor certain building types, regions, economic assumptions, or design constraints.

## Safe Presentation Guidelines

The app and documentation should say:

- "estimated load"
- "surrogate model"
- "educational demo"
- "local design-space exploration"
- "not a certified engineering tool"

The app and documentation should avoid saying:

- "optimal building design"
- "engineering-grade prediction"
- "compliance-ready"
- "guaranteed energy savings"
- "certified HVAC sizing"

## Production Checklist

Before any production use, this project would require at least:

1. validation against independent simulation tools and/or real measured data
2. review by qualified building-energy professionals
3. climate-zone and occupancy-schedule modeling
4. uncertainty estimation or prediction intervals
5. data provenance and licensing review
6. security review of any deployed app
7. privacy review if user input is logged or transmitted
8. usability review to prevent overclaiming or misinterpretation
9. documentation of supported and unsupported design spaces
10. monitoring and retraining plan if used on evolving data

## Bottom Line

This project is a rigorous educational and portfolio demonstration of compact ML deployment. It should be used to understand model-selection tradeoffs and browser-side surrogate-model workflows, not to make real building-design, safety, code-compliance, or engineering decisions without independent professional validation.
