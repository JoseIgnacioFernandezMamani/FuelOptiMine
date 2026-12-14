---
name: mlflowserver
description: Inspect or implement FuelOptiMine MLflow service configuration and lifecycle scripts in mlflow_server/. Use for tracking, PostgreSQL backend, artifact paths and startup prerequisites, not training runs or live service operations without authorization.
---

# MLflow Server

Follow the [shared instructions](../../../AGENTS.md). The skill name is
`mlflowserver`; the source directory remains `mlflow_server/`.

## Source Map

- `mlflow_server/start_mlflow.sh`: environment-variable references, PostgreSQL
  backend URI construction, artifact/log directories, PID and health checks.
- `mlflow_server/stop_mlflow.sh`: process shutdown boundaries.
- `mlflow_server/start_streamlit.sh`: dashboard startup wrapper, not training.
- `mlflow_server/config.py`: configuration consumed by the application; inspect
  only non-sensitive declarations needed for the task, never secret values.
- `mlflow_server/requirements.txt`: service dependency declarations.

## Procedure

1. Separate tracking-service availability, backend persistence, artifact
   location and model registration issues. Trace variable names and paths from
   non-sensitive source without opening environment files, logs or stores.
2. Identify service/user prerequisites and script working-directory assumptions.
   Distinguish a constructed configuration from a verified running endpoint.
3. For authorized script changes, preserve existing lifecycle behavior and
   make PID, artifact and path impacts explicit. Do not install dependencies,
   change authentication, migrate databases or kill processes as discovery.
4. Use `model` for training/logging/registry clients and `frontend` for model
   loading consumers. Agree on URI and naming contracts before changing them.

## Validation and Result

Prefer static inspection; shell syntax checks for changed scripts must not
execute them. Follow the shared Python check for Python edits. Live health
checks, service startup/shutdown and database/artifact access require explicit
authorization. No service operation is needed to validate assistant settings.
Return source evidence, lifecycle/contract impacts, changes, static checks,
and unverified environment prerequisites without exposing connection secrets.
