---
name: transform
description: Analyze or implement FuelOptiMine cleaning, schema validation, unit/time normalization and domain transformations in etl_core/transform. Use shared etl_core/utils contracts for sensor, cycle, fuel supply and time model; routes transformation is future work.
---

# ETL Transformation

This is a nested procedure of [etlcore](../SKILL.md), scoped to
`etl_core/transform/` and shared `etl_core/utils/` contracts. Follow
[AGENTS.md](../../../../AGENTS.md) and preserve extract/transform/load
separation. Do not transform real data to validate assistant settings.

## Load Only the Relevant Reference

- [Current pipeline and shared contracts](../references/current-pipeline.md):
  actual cleaning lifecycle, source units, row grains and load dependencies.
- [Planned pipeline](../references/planned-pipeline.md): source equivalence,
  routes design gates and the intended consolidated model contract.

## Source Map

Start with `etl_core/transform/core/base_transformer.py`, applicable
`etl_core/transform/implementation/{sensor,cycle,time_model,fuel_supply}/transformer.py`
and `etl_core/transform/utils/`. Schema fields and equipment constants come from
`etl_core/utils/`, not independent per-reader definitions.
`etl_core/transform/core/fuel_optimine.py` is currently a pass-through placeholder;
do not present it as implemented model-input consolidation.

## Procedure

1. Establish the canonical input frame, required/defaulted fields, source units
   and output grain. Read the actual extractor output before assuming all
   file/database sources are equivalent or that a missing group is empty data.
2. Trace base cleaning, mandatory-field filtering, deduplication, casting and
   validation before domain operations. Account for dropped/defaulted rows;
   do not treat default zeroes as measured data or complete ingestion.
3. Verify datetime parsing, source timezone, durations and ordering. Preserve
   coordinate/elevation conversion only for documented source units; never
   double-convert already normalized database or Parquet values.
4. Preserve sensor motion/fuel calculations, equipment-capacity dependencies
   and filtering semantics unless explicitly changing them. Distinguish fuel
   level, refill volume and consumption. Check windows for cross-equipment or
   future-information leakage when generalizing the current per-truck flow.
5. Preserve cycle-to-eight-stage expansion, stage order and interval fields.
   Track time-model and supply event outputs separately. Generated row-index
   identifiers are not stable source IDs or a replay/deduplication strategy.
6. Agree on `routes` grain, identifiers, units and temporal validity before
   proposing its schema or transformation. Shared canonical contracts belong
   in `etl_core/utils/`; do not infer joins or missing route values.
7. Hand off exact output names, types, nullability, row counts and time semantics
   to `load`. Consolidation currently occurs in load's `DataUnifier`;
   do not move it between layers as an incidental fix.

## Validation and Handoff

Inspect `etl_core/transform/tests/` and scripts for dataset/service side effects
before future execution. Prefer synthetic frames for null/default behavior,
units, timestamps, equipment isolation, stage expansion and generated IDs.
Follow the shared Python CLI check when Python changes. Skill-only validation
must not import transformers, collect tests or process operational datasets.

Return source references, input-to-output contract and row/grain effects,
implemented versus proposed behavior, authorized changes, checks and unknowns.
