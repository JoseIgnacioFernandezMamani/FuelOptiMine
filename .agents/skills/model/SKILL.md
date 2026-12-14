---
name: model
description: Inspect or implement FuelOptiMine regression, XGBoost, feature preparation, inference, MLflow logging and prediction reports in model/. Use for model-side contracts and evaluation logic, not fleet-wide training or real artifact access during discovery.
---

# Model

Follow the [shared instructions](../../../AGENTS.md). Distinguish analysis of
model code from authorization to load data, train or register models.

## Source Map

- `model/predictive/linear_regression_multivariable.py` and
  `xgboost_model.py`: regression and dual stage-specific XGBoost workflows.
- `model/predictive/train_all_trucks_mlflow.py` and `mlflow_production.py`:
  training orchestration and MLflow integration; inspect before any execution.
- `model/predictive/get_fuel_consumed_st1.py`: stage-specific fuel calculation.
- `model/predictive/report_generator.py` and `model/utils/`: reporting and
  model/metric utilities. Verify which report implementation a consumer uses.

## Procedure

1. Identify the truck, stage, target and requested model operation. Trace
   feature preparation from its ETL/query origin to training and inference.
2. Check feature names/order, categorical encoding, missing values, units and
   split boundaries. Distinguish measured levels from derived consumption;
   assess leakage and compare metrics only at matching targets and grain.
3. Preserve stage 4/stage 8 separation and the feature/registered-model contract
   consumed by the dashboard. Check actual configuration rather than assuming
   a CPU-only execution: XGBoost constructors request CUDA.
4. For authorized changes, report effects on predictions, metric definitions,
   signatures and reports before altering shared consumers or registry names.

## Validation and Handoffs

Prefer synthetic feature frames and mocked tracking/prediction dependencies;
inspect import, constructor and script side effects before executing anything.
Do not assume `model/predictive/test.py` is an isolated unit test. Avoid training,
real model loads, report generation and MLflow writes during discovery. Follow
the shared Python check for changed Python files and report quality/performance
claims as unverified unless the corresponding authorized checks ran.

Load `etlcore` or `clickhouse` for upstream field semantics, `mlflowserver` for
service lifecycle, and `frontend` for inference consumers. Return source paths,
feature/target contracts, changes, checks and resource or validation limits.
