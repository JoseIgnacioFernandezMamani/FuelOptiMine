---
name: load
description: Analyze or implement FuelOptiMine transformed-frame consolidation, Arrow preparation and ClickHouse loading in etl_core/load. Use shared etl_core/utils DDL and keys/time contracts; distinguish xgboost_fuel unification from separate fuel_supply inserts and planned routes enrichment.
---

# ETL Loading

This is a nested procedure of [etlcore](../SKILL.md), scoped to
`etl_core/load/` and shared table contracts. Follow
[AGENTS.md](../../../../AGENTS.md). Never open sensitive connection settings
or run initializers, inserts or database tests for discovery.

## Load Only the Relevant Reference

- [Current pipeline and shared contracts](../references/current-pipeline.md):
  row thresholds, forward joins, Arrow conversion and DDL alignment risks.
- [Planned pipeline](../references/planned-pipeline.md): model-input grain,
  routes/supply integration and replay decisions still to be established.

## Source Map

Inspect `etl_core/load/implementations/data_unifier.py`, `loader.py` and, only
for relevant non-executed lifecycle questions, `initializer.py` in that directory.
Compare with `etl_core/utils/fuel_optimine_table.py` and
`etl_core/utils/fuel_supply_table.py`. Use shared schemas/constants rather than
creating loader-specific copies; credentials and live database state are not
needed to analyze these contracts.

## Procedure

1. Establish input grain and the target. The current unified path combines
   sensor, time-model and cycle frames for `xgboost_fuel`; transformed supply
   has a separate `fuel_supply` insert path. `routes` is not integrated.
2. Inspect validation thresholds, column selection, sorting and every as-of
   join. Current forward joins do not specify an equipment partition; never
   assume multi-truck input is safe. Verify per-equipment scoping, tolerance,
   interval validity, suffixes and future-information effects before changes.
3. Follow unmatched-record reintegration, fill/default logic, stage ordering
   and `SortTimestamp`. Account for output row counts and duplicate/omitted
   events. Do not silently redefine the model dataset's grain or erase
   `time_model` because it was not listed among requested business groups.
4. Compare final names, types, nullability, units and generated keys against
   shared DDL. Check coordinate suffixes, missing sensor values, Float64/Int64
   narrowing and naive/aware UTC-millisecond conversions. Type optimization
   alone does not prove schema compatibility.
5. Treat full-frame `to_arrow()` plus insert block settings as implemented
   Arrow insertion, not verified bounded streaming. Estimate both Polars and
   Arrow memory, especially if future sources broaden extraction volume.
6. For future changes, define deterministic replay, duplicates, partial failure
   and retry behavior. Batch-local IDs/append inserts are not idempotence.
   Adding routes/supply enrichment requires approved keys/cardinality and
   feature contracts before DDL or code changes.

## Validation and Handoff

`etl_core/load/test/` includes real-data, live-connection and DDL workflows;
inspect before selecting future tests. Prefer mocked ClickHouse clients and
synthetic contract frames. The public unifier currently rejects small frames;
design focused tests without disabling production guards or reading real data.
Follow the shared Python check for Python edits. No application code, imports,
tests or services should run for skill-only validation.

Use `clickhouse` for read-only end-to-end stored-contract tracing, not as
authorization for database operations. Use `transform` for upstream
shape changes and `model` for required features. Return contract evidence,
row/precision/replay impacts, changes if authorized, checks and blockers.
