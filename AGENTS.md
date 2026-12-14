# FuelOptiMine

Fuel consumption prediction and analysis for mining trucks, with tabular ETL,
predictive models, a Streamlit dashboard and PDF reports.

## Language Policy

Accept requests in Spanish or English. Respond in English, and use English for all
generated or updated repository content, including plans, documentation,
configuration comments, code comments, docstrings, and test names. Preserve existing
identifiers, data contracts, and verbatim diagnostic output. Do not translate
unrelated legacy files.

## Repository Map

- `etl_core/`: extraction, transformation, loading and shared data contracts.
- `etl_core/utils/`: dataset schemas, equipment constants and ClickHouse table definitions.
- `model/predictive/`: regression, XGBoost, training, MLflow integration and reports.
- `frontend/web/app/app.py`: Streamlit dashboard consuming ClickHouse and MLflow models.
- `analytics/`: analysis material; `clickhouse/`: service-related utilities.
- `mlflow_server/`: MLflow configuration and operational scripts.
- `docs/`: existing documentation; consult [installation context](docs/install.md) only when needed.

## Stack and Conventions

- Python, ClickHouse SQL and shell scripts. Dependencies are pinned in
  [requirements.txt](requirements.txt); [pyproject.toml](pyproject.toml) includes Pyrefly settings.
- Polars/pandas handle data, Arrow supports loading, scikit-learn/XGBoost provide
  models, MLflow tracks them, and Streamlit/SHAP/ReportLab support presentation.
- ClickHouse stores operational tables `xgboost_fuel` and `fuel_supply`;
  PostgreSQL is configured as an MLflow backend.
- Follow the existing extract/transform/load separation and the naming, typing
  and DataFrame conventions of the affected module. Do not invent a new formatter,
  coverage target or new project layout.
- Use actual source paths as evidence. Documentation can describe components
  not present in this checkout; verify entrypoints before suggesting commands.

## Commands and Tests

For changes that add or modify `.py` files, activate the project environment and
run this required CLI check from the repository root:

```bash
python -m pylint --rcfile=pyproject.toml --errors-only <changed-files>
```

Replace `<changed-files>` with explicit paths to all added or modified Python
files, including changed Python test files. Exclude deleted files and generated
artifacts; skip the check when no eligible Python files changed. Do not suppress
rules or use `--exit-zero` to pass. Report failures and blocked checks explicitly.
Full lint on the same files without `--errors-only` is optional, with no initial
score threshold. This is a contribution requirement, not an automatic merge gate:
no CI or hooks enforce it. Editor diagnostics, Black, and Pyrefly are optional and
do not replace the CLI check. Install tooling as described in [README.md](README.md).

For documentation/environment-only changes, validate tooling with temporary,
self-contained fixtures outside the repository, not project code. Do not collect
or run pytest, import project modules, lint or format application files, start
services, connect to databases, load datasets, or train models for this validation.

Run from the repository root in an already prepared environment. These are
reference commands, not authorization to install dependencies or start services.

| Purpose                   | Command or location                                            |
| ------------------------- | -------------------------------------------------------------- |
| Targeted extractor tests  | `python -m pytest etl_core/extract/tests/`                     |
| Dashboard                 | `python -m streamlit run frontend/web/app/app.py`              |
| MLflow service context    | [mlflow_server/start_mlflow.sh](mlflow_server/start_mlflow.sh) |
| Additional test locations | `etl_core/transform/tests/`, `etl_core/load/test/`             |

- Extractor tests use pytest temporary fixtures and monkeypatching. Inspect other
  test files before running them; some require services or local data.
- Select the smallest relevant validation. Do not claim the full suite passes
  without running it; report skipped checks and prerequisites explicitly.
- No dedicated project build command is established here. Do not start training,
  run initialization scripts or connect to databases to validate assistant settings.

## Security and Resources

- Never read, search, expose or copy credentials, OAuth stores, private keys,
  sensitive environment files or real operational datasets into assistant context.
  Do not bypass a file denial with shell commands or other tools.
- Require explicit authorization for service startup, database access, sensitive
  operations, installations or anything that could introduce financial charges.
- Account for concurrent extraction, batched Arrow loading, Streamlit caches and
  CUDA-configured XGBoost before estimating validation requirements. Avoid full
  dataset scans, fleet-wide training and generated artifacts for small tasks.
- Watcher exclusions are not security or context filters. Read only relevant
  source and documentation, not entire directories, lock files or data dumps.

## Assistant Workflow

- Establish scope first; keep analysis and configuration-only requests read-only
  for the application. Do not turn context discovery into an audit or unsolicited fix.
- Preserve user edits and existing application structure. Make only authorized,
  focused changes and describe evidence, assumptions and validation separately.
- Use one session by default. Delegate only independent work that materially
  reduces effort; load skills on demand instead of duplicating their instructions.
- For read-only ETL contract tracing, use
  [clickhouse](.agents/skills/clickhouse/SKILL.md).
- Load module skills on demand from `.agents/skills/`: `analytics`, `clickhouse`,
  `docs`, `etlcore`, `frontend`, `mlflowserver` and `model`. The `mlflowserver`
  skill covers the existing `mlflow_server/` directory; source paths do not change.
- For cross-module coordination, select
  [fueloptimine-orchestrator](.kilo/agent/fueloptimine-orchestrator.md).
  Its agent prompt defines routing and bounded delegation; skills supply module
  procedures, not permissions. Establish shared contracts before parallel work,
  keep one owner per shared file, and integrate results in the parent session.
- Keep all assistant configuration changes repository/workspace-local. Preserve
  account authentication and model choices; do not add paid fallbacks or services.
- Use the existing editor autocomplete provider rather than enabling competing
  inline completion providers. Do not change global settings to resolve a local conflict.

## File Editing and Approval Policy

- Modify only one file per tool invocation.
- Never generate patches that modify multiple files.
- Each file modification must have its own approval request.
- Wait for the user's approval before modifying the next file.
- Prefer the `edit` or `write` tool for individual files.
- If using `apply_patch`, include only one file per patch.
- Never execute parallel file modifications.
- Never use shell commands to bypass file editing permissions.
- If a modification is denied, do not retry it without user approval.
- Read-only operations may be executed in parallel.