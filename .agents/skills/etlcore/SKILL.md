---
name: etlcore
description: Route FuelOptiMine ETL work in etl_core/ to nested extract, transform and load skills sharing etl_core/utils contracts. Use for file acquisition, planned SQL Server/PostgreSQL sources and routes, normalization and ClickHouse model-input preparation; distinguish implemented behavior from future design.
paths: "etl_core/*"
---

# ETL Core

Follow the [shared instructions](../../../AGENTS.md). Preserve the separation
between extract, transform and load rather than moving concerns across layers.

## Nested Skills

Load only the child needed for the current layer, not all procedures at once.
These are nested skill definitions under this parent, not files in application
directories and not separate worker agents.

| Layer | Skill and definition | Application scope |
| --- | --- | --- |
| Extract | [extract](extract/SKILL.md) | `etl_core/extract/` |
| Transform | [transform](transform/SKILL.md) | `etl_core/transform/` |
| Load | [load](load/SKILL.md) | `etl_core/load/` |

```text
.agents/skills/etlcore/
  SKILL.md
  extract/SKILL.md
  transform/SKILL.md
  load/SKILL.md
  references/current-pipeline.md
  references/planned-pipeline.md
```

Use the skill tool with the child's name (`extract`, `transform`, `load`) when
discovery supports it. Nested directories group skills; they do not create
automatic inheritance, namespaced names or an execution sequence. Keep skill
names globally unique if another module later adds similarly named children.
If the session catalog is stale, report the limitation and reload the session;
do not change permissions or create duplicate aliases to force discovery. The
linked definitions can be read as reference documents when permitted, but that
is not proof of tool registration or permission to bypass a denied read.

## Shared References

- [Current pipeline and shared contracts](references/current-pipeline.md):
  inspected source capabilities, required fields, joins and validation limits.
- [Planned pipeline](references/planned-pipeline.md): essential-column mappings,
  SQL Server/PostgreSQL adapters, `routes` and consolidated model-contract gates.

All children consume `etl_core/utils/` schemas, equipment constants and DDL.
No separate utils skill, copied schemas, scripts or assets are needed for this
initial guidance-only scope. Add executable helpers only for an established,
authorized reusable procedure, not to simulate unimplemented connectors.

## Source Map

- `etl_core/extract/implementations/local/csv_extractor.py`,
  `extract/interfaces/local.py` and `extract/models/schemas.py`: extraction,
  interface and validation contracts, relative to `etl_core/`.
- `etl_core/transform/core/` and `etl_core/transform/implementation/`: pipeline
  orchestration and cycle, fuel-supply, sensor and time-model transformations.
- `etl_core/transform/utils/`: normalization, datetime and unit conversion.
- `etl_core/utils/`: shared schemas, equipment constants and table declarations.
- `etl_core/load/implementations/data_unifier.py`, `loader.py` and
  `initializer.py`: joins, Arrow loading and database initialization boundaries.

## Current Versus Intended Pipeline

File extraction already handles CSV/TSV, XLS/XLSX and Parquet/Feather with
source-specific assumptions. Database query extraction and `routes` are planned,
not implemented. Preserve the existing singular `sensor` key when discussing
the business group sensors.

The current unifier needs sensor, cycle and `time_model` frames and loads
`xgboost_fuel`; fuel supply is transformed and inserted separately. Do not
silently drop `time_model`, assume supply/routes are already unified, or rename
the existing table to the conceptual `fuel_optimine` model-input dataset.

## Procedure

1. Establish the dataset and layer. Follow actual imports and the applicable
   schema; do not infer a contract from a sample of operational data.
2. Track column names, dtypes, nullability, units, equipment identifiers and
   timestamp timezone/precision through normalization and joins. Record row
   grain, ordering, join tolerance and potential duplication or row loss.
3. For authorized changes, keep existing exception and DataFrame conventions.
   Reconcile Arrow conversion and destination columns before changing a schema.
4. Identify downstream analysis, model or dashboard consumers before altering
    a shared field. Do not silently adjust consumers outside the assigned scope.
5. For source expansion or routes, establish essential fields, canonical grain,
   keys, units, temporal validity and error/replay policy before implementation.
   Schema-required fields alone do not cover all transformation dependencies.
   Use the nested skills sequentially for dependent work; delegate only bounded
   independent research through the existing orchestrator when appropriate.

## Validation and Handoffs

Inspect the relevant tests before execution. `etl_core/extract/tests/` uses
temporary fixtures and monkeypatching; inspect `etl_core/transform/tests/` and
`etl_core/load/test/` for local-file and service requirements. Prefer synthetic
fixtures and mocked clients; never run initializers as tests. Follow the shared
Python check for changed Python files and explicitly report skipped checks.

Load `clickhouse` for read-only definition-to-consumer tracing; use `analytics`,
`model` or `frontend` only for affected consumers. Return layer-specific source
evidence, contract effects, changed paths if any, checks and prerequisites.
