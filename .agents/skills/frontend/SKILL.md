---
name: frontend
description: Inspect or implement the FuelOptiMine Streamlit dashboard in frontend/web/app/, including cached data/model loading, analysis components, metrics and reports. Use for dashboard behavior, not a new frontend stack or live service startup.
---

# Frontend

Follow the [shared instructions](../../../AGENTS.md). Preserve the existing
Streamlit structure and visual language; do not introduce a replacement stack.

## Source Map

- `frontend/web/app/app.py`: actual dashboard entrypoint, lazy imports,
  ClickHouse queries, MLflow model loading, caching and rendering.
- `frontend/web/app/components/eda/`: cycle, sensor, supply and time-model views.
- `frontend/web/app/components/home/` and `components/models/`: supporting
  views; verify imports before assuming these drive the entrypoint.
- `model/predictive/report_generator.py`: a report dependency of the app.

## Procedure

1. Trace the requested visible behavior from `app.py` into the actual view,
   query, model loader or report path. Note user inputs and empty/error states.
2. Preserve query column contracts, equipment filters, stage-specific feature
   names and registered model naming. Check upstream source before changing
   model inputs or metric definitions.
3. Distinguish `st.cache_data` results from `st.cache_resource` shared objects.
   Check cache keys and cross-equipment state; avoid unnecessary heavyweight
   imports, repeated queries and inadvertent global cache invalidation.
4. For authorized UI changes, retain usable narrow/wide layouts, readable
   charts, and clear loading, unavailable-model and missing-data states.

## Validation and Handoffs

Use synthetic inputs or mocked data/model access for isolated tests when
feasible. Follow the shared Python check for Python edits. Starting Streamlit
or exercising a live view can access ClickHouse and MLflow; require separate
authorization and report visual/live checks as unrun if not performed.

Load `analytics` for aggregation outputs, `clickhouse` for stored contracts,
`model` for inference/report contracts, or `mlflowserver` for service boundaries.
Return the rendering path, affected contracts and cache behavior, changes,
checks, and any unverified desktop/mobile or service-dependent behavior.
