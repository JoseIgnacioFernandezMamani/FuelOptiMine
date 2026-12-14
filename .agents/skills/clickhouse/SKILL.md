---
name: clickhouse
description: Inspect FuelOptiMine ClickHouse table definitions and service boundaries, or trace a column, type, equipment key or timestamp from ETL through Arrow loading to model/dashboard consumers. Use for read-only contract and service-prerequisite questions, not database execution or schema migrations.
---

# ClickHouse

This skill is read-only. Identify definitions, consumers and validation
prerequisites, not fixes or proposed application changes. Follow the repository's
[shared instructions](../../../AGENTS.md) for security and scope.

## Source Map and Boundaries

- Table declarations live in `etl_core/utils/fuel_optimine_table.py` and
  `etl_core/utils/fuel_supply_table.py`, not under `clickhouse/`.
- `clickhouse/init_clickhouse.sh` and `clickhouse/start_services.sh` are
  operational entrypoints, not validation commands. Inspect only the relevant
  non-sensitive source; do not run them or inspect authentication stores.
- Use the `etlcore` skill for authorized extraction/transformation/loading
  changes, `model` for model consumers, and `frontend` for dashboard consumers.
  Report a contract discrepancy before assigning changes to another module.

## Read-Only Contract Trace

1. Establish the dataset and exact field, key or timestamp in the question.
   Search that identifier only in relevant source files; never inspect secrets
   or operational data to infer the contract.
2. Locate the declared contract in `etl_core/utils/`: sensor, cycle, time-model
   and fuel-supply schema modules, equipment constants, and the relevant
   `fuel_optimine_table.py` or `fuel_supply_table.py` ClickHouse definition.
3. Trace the requested field through
   `etl_core/extract/implementations/local/csv_extractor.py` and the applicable
   implementation under `etl_core/transform/`. Follow actual imports rather
   than assuming a directory or implementation exists.
4. Check `etl_core/load/implementations/data_unifier.py`, `loader.py` and
   `initializer.py` only as relevant. Record field naming, type conversion,
   join keys, timestamp handling and Arrow/table destination definitions.
5. Locate the specific consumers in `model/predictive/` or
   `frontend/web/app/app.py`. Distinguish declared types and units from values
   merely inferred by usage; do not invent undocumented units or guarantees.
6. Identify relevant existing tests under `etl_core/extract/tests/`,
   `etl_core/transform/tests/` or `etl_core/load/test/`. Report prerequisites
   and whether tests use temporary data, external files or services. Do not
   execute them, connect to a database, train a model or run initialization scripts.

## Result

Return a concise definition-to-consumer path with source references, observed
types/keys/time semantics, unknowns and existing validation prerequisites.
Separate facts from assumptions. Stop once the requested contract is traced;
do not expand into a code quality audit, schema migration or implementation plan.
