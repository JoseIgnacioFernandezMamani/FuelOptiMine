---
name: extract
description: Analyze or implement FuelOptiMine source acquisition in etl_core/extract, using shared etl_core/utils schemas. Use for current file readers, essential-column mapping or planning SQL Server/PostgreSQL query adapters; database extraction and routes are not implemented capabilities.
---

# ETL Extraction

This is a nested procedure of [etlcore](../SKILL.md), scoped to
`etl_core/extract/` and its shared schema dependencies. Follow
[AGENTS.md](../../../../AGENTS.md); a skill grants no access or execution
permission. Keep analysis-only requests read-only.

## Load Only the Relevant Reference

- [Current pipeline and shared contracts](../references/current-pipeline.md):
  implemented readers, source groups, transformations and test prerequisites.
- [Planned pipeline](../references/planned-pipeline.md): essential projections,
  source adapters, `routes` and unresolved model-input contracts.

## Source Map

Start with `etl_core/extract/interfaces/local.py`,
`etl_core/extract/models/schemas.py`,
`etl_core/extract/implementations/local/csv_extractor.py` and
`etl_core/extract/utils/file_utils.py`. Read only applicable schemas and constants
in `etl_core/utils/`. Do not copy schemas into extract or read sensitive settings.

## Procedure

1. Identify source type, group, equipment/time bounds and canonical return
   contract. Inspect the implementation's success/partial-error return paths;
   do not rely solely on the interface annotation or docstring.
2. Separate implemented CSV/TSV, XLS/XLSX, Parquet/Feather readers from planned
   database readers. Check file discovery, column order, header offsets, source
   dtypes and parse-error behavior for each format; declared formats may lack
   a reader. Preserve singular `sensor` keys and current `time_model` inputs.
3. Treat the separate fuel-supply Excel mapping and filtering as a distinct
   branch. Do not assume core group discovery or generic format support applies
   to it. Record missing groups, skipped files and row-count reconciliation.
4. Determine essential fields from shared schemas plus actual transformation,
   join and model dependencies, not only Pydantic-required fields. Map source
   headings and units without inventing observations or silently dropping fields.
5. For future authorized database work, define adapter/output/error contracts
   first. Use explicit projection, bound query values, validated identifiers,
   equipment/time predicates and bounded deterministic retrieval. SSMS is a
   SQL Server client, not a backend; clarify PostgreSQL versus PostgREST before
   choosing a driver or API. Do not install or connect during discovery.
6. Route normalization and domain calculations to `transform`, and
   persistence to `load`. New routes acquisition depends on an agreed
   `routes` grain/schema; this skill does not create that application contract.

## Validation and Handoff

For future code changes, inspect `etl_core/extract/tests/` and select temporary
file fixtures/mocked clients. Cover format equivalence, partial failures,
essential-field projections and return shapes. Preserve concurrency/resource
bounds. Follow the required Python check for Python changes; for skill-only
work check Markdown and discovery without importing or testing project code.

Return source-backed capability status, field mapping and consumer dependency,
error/missing-group behavior, changes if authorized, checks and blockers.
