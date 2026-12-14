# Current ETL Pipeline and Shared Contracts

This reference records inspected behavior, not a guarantee of successful live
execution. All source paths below are relative to the repository root. Use
synthetic inputs for future authorized tests; never inspect operational data or
credentials to infer a contract.

## Source Map

| Layer | Authoritative source |
| --- | --- |
| File extraction interface | `etl_core/extract/interfaces/local.py` |
| Implemented extractor | `etl_core/extract/implementations/local/csv_extractor.py` |
| Format declarations and column mapping | `etl_core/extract/models/schemas.py` |
| File discovery | `etl_core/extract/utils/file_utils.py` |
| Shared input schemas | `etl_core/utils/sensor_schemas.py`, `cycle_schemas.py`, `time_model_schemas.py`, `fuel_supply_schemas.py` in the same directory |
| Shared equipment constants | `etl_core/utils/equipment_constants.py` |
| Base transformation | `etl_core/transform/core/base_transformer.py` |
| Domain transformations | `etl_core/transform/implementation/{sensor,cycle,time_model,fuel_supply}/transformer.py` |
| Conversion helpers | `etl_core/transform/utils/unit_converter.py`, `datetime_processor.py`, `data_normalizer.py` in the same directory |
| Consolidation and insert | `etl_core/load/implementations/data_unifier.py`, `loader.py` in the same directory |
| Target table declarations | `etl_core/utils/fuel_optimine_table.py`, `fuel_supply_table.py` in the same directory |

`etl_core/utils/` is shared by all layers. Layer-local `extract/utils/`,
`transform/utils/` and `load/utils/` have different responsibilities; do not
duplicate shared schemas there or read connection secrets from load configuration.

## Implemented Flow

```text
sensor + cycle + time_model files
  -> CSVExtractor -> per-group transformers -> DataUnifier
  -> ClickHouseLoader.load_unified_data -> xgboost_fuel

fuel-supply Excel files
  -> separate extraction branch -> FuelSupplyTransformer
  -> ClickHouseLoader.load_fuel_supply_data -> fuel_supply
```

The requested consolidated `fuel_optimine` dataset is a conceptual model-input
contract. Its existing table declaration creates `fuel_optimine.xgboost_fuel`;
do not rename that table or claim a complete all-group schema already exists.
`etl_core/transform/core/fuel_optimine.py` contains a pass-through `FuelOptimin`
placeholder, not a completed pipeline orchestrator.

## Extraction Capabilities and Limits

`CSVExtractor` selects the `tabular` formats: CSV, TSV, Parquet, Feather, XLS
and XLSX. Other categories declared in `SUPPORTED_FORMATS` do not demonstrate
implemented JSON/YAML/XML/ORC readers. `DATASET_TYPES` contains `train_data`.
The core mapping uses singular `sensor`, plus `cycle` and `time_model`.

Core discovery follows `{DATA_DIR}/{dataset}_{data_type}/*/{truck}_*.{extension}`.
CSV/TSV sniffing, String ingestion and `ignore_errors=True` differ from direct
Parquet/Feather reads and Excel's `skiprows=1`, `header=None` assumptions.
Equivalent extensions do not imply equivalent field names, order or types.
Reads run concurrently; recoverable errors may skip files or omit groups.
Check the actual `load_data` return paths: the interface's annotation/docstring
and the implementation's data/error reporting are not interchangeable contracts.

Fuel supply separately reads `Veh`, `Descripcion`, `fin_desp`, `volumCorregido`,
normalizes/filter trucks and derives canonical columns. It is not automatically
covered by the three-group `COLUMN_MAPPING` or all generic file readers.

No SQL Server/PostgreSQL query extractor or routes reader/schema/transformer is
implemented in the inspected ETL source. See [planned contracts](planned-pipeline.md).

## Essential Fields and Semantics

| Group | Schema-required input | Additional dependency to verify |
| --- | --- | --- |
| `sensor` | `ShiftDate`, `TimeStamp`, `Equipment`, `Latitude`, `Longitude`, `Elevation` | Fuel, speed and `RecordDuration` are used by derived calculations despite schema defaults. |
| `cycle` | `ShiftDate`, `Equipment`, all eight stage start/end pairs | Stage metrics, material, destination, tonnage and coordinates feed transformation and model features. |
| `time_model` | `ShiftDate`, `TimeStamp`, `Equipment` | Duration/status/category/event support operational enrichment and remain part of the current unifier. |
| `fuel_supply` | `Origin`, `ShiftDate`, `TimeStamp`, `Equipment`, `FuelLevelLiters` | These are canonical extracted fields; original Excel headings differ. |

The cycle timestamp pairs are `E_TravelingStart/End`, `E_WaitingStart/End`,
`E_SpottingStart/End`, `E_LoadingStart/End`, `L_HaulingStart/End`,
`L_WaitingStart/End`, `L_SpottingStart/End`, `L_UnloadingStart/End`.
Required-field lists alone are not safe extraction projections. Trace each
transformer and model consumer before removing defaulted or apparently unused
columns. Do not silently replace missing observations with meaningful zeroes.

Base transformation cleans, drops missing mandatory data, deduplicates, casts
and validates; some invalid casts fall back to defaults. Track rejected,
defaulted and retained rows separately when assessing completeness. Coordinates
documented as milliarcseconds are divided by 3,600,000; elevation in centimeters
is divided by 100. Verify a future source's units before applying conversions.

Sensor transformation derives fuel/refill and motion metrics and applies
domain filters. Cycle transformation expands a source cycle into eight stage
rows. `TimeModelId`, `CycleId` and `FuelSupplyId` are generated during processing;
do not treat them as durable cross-run source identifiers.

## Consolidation and Loading Boundaries

`DataUnifier._validate_dataframes` currently requires more than 10,000 sensor
rows and more than 30 rows each for cycle and time model. Small valid extracts
therefore do not pass its public path unchanged.

`_perform_joins` uses forward as-of joins on sensor/time-model `TimeStamp` and
cycle `TimeStampFin`, with suffixes and a default 365-day tolerance. These calls
do not specify an equipment partition key. Never assume mixed-equipment input
is safe or that forward matching enforces event interval containment. Trace
ordering, per-equipment scoping, unmatched-record reintegration and `SortTimestamp`
before proposing a different join or grain.

Loader `optimize_types` converts booleans/categoricals, narrows Float64/Int64 and
attempts UTC-millisecond datetime normalization. Check precision, range and
naive/aware timestamps against DDL; casting is not schema reconciliation.
`insert_arrow` receives the full frame's `to_arrow()` result with a block-size
setting, not a demonstrated bounded-memory streaming reader.

Compare the final DataFrame against DDL for exact names, suffixes, required
columns, nullability and units. In particular inspect cycle coordinate suffixes,
unmatched-row sensor nulls and required generated identifiers. Source inspection
does not prove an insert failure or successful compatibility. Repeated inserts
and batch-local IDs do not establish idempotence.

## Existing Validation Prerequisites

- `etl_core/extract/tests/`: temporary fixtures and monkeypatching; read the
  individual tests before selecting them for future extraction changes.
- `etl_core/transform/tests/`: inspect for local data, legacy expectations and
  imports before execution; script names do not imply isolated unit tests.
- `etl_core/load/test/`: includes real dataset use, ClickHouse connections and
  DDL operations; not a safe default test target for skills/documentation work.
- For this guidance-only scope, validate Markdown, source references and skill
  discovery only. Future Python edits require the CLI check in `AGENTS.md`.
