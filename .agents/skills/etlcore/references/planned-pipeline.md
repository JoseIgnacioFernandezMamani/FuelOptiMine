# Planned Sources, Routes and Model Input

This is the user's intended direction, not implemented behavior, a finalized
schema or authorization to implement connectors. Read the
[current pipeline](current-pipeline.md) before proposing changes.

## Target Flow

```text
file readers or authorized read-only database queries
  -> essential source fields mapped to canonical group frames
  -> per-group normalization and validation
  -> agreed model-input consolidation (fuel_optimine)
  -> schema-checked ClickHouse loading
```

The requested business groups are `cycle`, `fuel_supply`, `sensors` and the new
`routes` group. Preserve the existing internal `sensor` identifier; the plural
is a business label, not permission to rename keys. Keep current `time_model`
dependencies until their removal or replacement is explicitly designed and
authorized. Do not add fuel-supply or routes rows to the unified dataset without
defining their relationship to the chosen row grain.

## Source Adapter Design Gates

| Source | Current status | Required decisions before implementation |
| --- | --- | --- |
| CSV/TSV | Implemented with format assumptions | Delimiter, encoding, header, names/order, parse-error policy and projection |
| XLS/XLSX | Implemented, including specialized supply handling | Workbook/sheet, header offset, date interpretation, engine prerequisites and canonical mapping |
| Parquet/Feather | Implemented direct reads | Schema equivalence, source units, projection, partition/filter policy |
| Other file formats | Declarations are not reader implementations | Concrete demand, parser, bounded reads and validation fixtures |
| SQL Server | Not implemented | Driver and authorization, server/database/schema, read-only query contract and bounded retrieval |
| PostgreSQL | Not implemented as an ETL source | Driver and authorization, source schema, read-only query contract and bounded retrieval |

SSMS is a client for SQL Server, not the database engine or a Python connector.
Interpret PostgreSQL as the proposed database source; if PostgREST is intended,
establish a separate HTTP API, authentication, filtering and pagination contract
before implementation. The existing MLflow PostgreSQL backend does not establish
an ETL extraction connector or permission to reuse its credentials.

Keep file/database acquisition in extract, business normalization in transform
and ClickHouse persistence in load. Do not invent a new universal interface or
change `IFileExtractor` until return shape, error reporting and consumers are
agreed. An adapter must map its source headings/types into the same canonical
group contract and disclose missing groups and rejected records.

## Essential-Data Contract

For each source/group, record this mapping before writing a query or reader:

| Contract item | Required decision |
| --- | --- |
| Row grain | Observation, source cycle, stage, supply event or route definition/traversal |
| Essential columns | Explicit canonical name, source column/expression and actual consuming calculation |
| Dtype and units | Source type/unit, canonical type/unit, nullability and conversion ownership |
| Identity | Equipment key, stable source record key, duplicates and generated-ID limitations |
| Time | Source timezone, event/interval semantics, precision, filter bounds and ordering |
| Bounds | Equipment and time predicates, projection, batch limit and deterministic pagination |
| Data quality | Missing-group policy, rejected/defaulted rows and count reconciliation |
| Lineage | Non-sensitive source identifier and extraction window; never credentials or raw data dumps |

Do not use `SELECT *` by default. Select fields justified by schemas,
transformation intermediates, joins, model inputs or lineage; schema-required
fields alone are insufficient. Use driver parameter binding for values and
validated identifiers, read-only queries, pushed-down filters and bounded fetches.
Decide transaction consistency and pagination ordering before promising complete
incremental extraction. Query text and error reporting must not leak secrets.

## Routes: Proposed Contract, Not an Existing Schema

Use the English group name `routes`. First decide whether a row describes a
static/versioned route, a route segment or an equipment traversal. These grains
require different keys and must not be conflated.

Candidate concepts to resolve, not approved column names or mandatory fields:

- Stable route/segment identity and version or effective interval.
- Origin and destination identifiers, with mappings to cycle locations.
- Distance/elevation/grade units and coordinate reference system, only where
  justified by the model; full geometry may be unnecessary.
- Equipment and traversal start/end times only if rows represent traversals.
- Source provenance, duplicates, missing assignments and route-direction rules.

Agree on cardinality and temporal validity before joining routes to cycle stages
or sensor observations. Do not infer route assignments from nearest timestamps
alone or create synthetic production records. Add a shared schema in
`etl_core/utils/` only in a later authorized implementation once the contract is
settled; all three layers should consume that contract rather than copy it.

## Consolidated Model Contract

Define the final grain, required features/targets, equipment/time keys, units,
null policy and provenance before deciding which groups join. Decide how supply
events and route versions enrich rows without duplication or future-information
leakage. Distinguish fuel level, supplied volume and consumed volume even when
legacy names overlap. State whether time-model enrichment remains necessary.

Map that contract to the existing `xgboost_fuel` and `fuel_supply` declarations
and model consumers before proposing any DDL change. Preserve existing table
names until a migration is explicitly authorized. Establish deterministic replay,
duplicate handling and failure/retry boundaries rather than assuming append
inserts or row-index identifiers are idempotent.

## Future Acceptance Evidence

Use small synthetic file fixtures and mocked database clients to compare
canonical outputs across sources. Cover source-specific headings/units, empty or
partial groups, multiple equipment, time boundaries, routes cardinality,
schema/Arrow compatibility, rejected-row accounting and repeat extraction/load
semantics. Inspect existing test prerequisites first; do not disable production
thresholds or connect to a database merely to complete an assistant validation.
Live checks and connector installations remain separately authorized work.
