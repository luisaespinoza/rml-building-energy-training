# Template Cleanup Checklist

Use this checklist when converting a completed project repo into a reusable template.

## Remove Project-Specific Items

- raw dataset files
- trained checkpoints
- ONNX exports
- generated reports
- benchmark result CSV/JSON files
- domain-specific README sections
- hardcoded feature lists
- hardcoded target names
- personal or project-specific links
- old exploratory scripts

## Keep / Generalize

- training/evaluation/export workflow
- small model family definitions
- preprocessing schema export
- deployment manifest export
- model card template
- dataset attribution template
- responsible-use template
- artifact directory structure
- README section on training/web-app separation

## Replace With Placeholders

- project name
- domain
- dataset source
- target column
- feature columns
- task type
- metrics
- responsible-use limits
- selected deployment model

## Confirm Before Publishing Template

- no private data committed
- no generated model artifacts committed unless intentionally included as examples
- no project-specific claims in README
- no broken commands
- placeholder config is obvious
- license and citation fields are generic
