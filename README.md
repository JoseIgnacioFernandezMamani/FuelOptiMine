# FuelOptiMine

Fuel consumption prediction and analysis for mining trucks. The repository combines
tabular ETL, ClickHouse data contracts, predictive models, MLflow integration,
a Streamlit dashboard, and PDF reporting. Polars/pandas and Arrow support data
processing; scikit-learn, XGBoost, SHAP, and ReportLab support modeling and reporting.

## Repository Map

| Path | Purpose |
| --- | --- |
| `etl_core/` | Extraction, transformation, loading, and shared data contracts |
| `etl_core/utils/` | Dataset schemas, equipment constants, and ClickHouse definitions |
| `model/predictive/` | Regression, XGBoost, training, MLflow integration, and reports |
| `frontend/web/app/app.py` | Streamlit dashboard |
| `analytics/` | Analysis material |
| `clickhouse/` | Service-related utilities |
| `mlflow_server/` | MLflow configuration and operational scripts |
| `docs/` | Existing operational and installation documentation |

## Development Setup

Use Python 3.12. From the repository root on Linux:

```bash
python3.12 -m venv fueloptimine-env
source fueloptimine-env/bin/activate
python -m pip install -r requirements.txt -r requirements-dev.txt
```

`requirements.txt` declares the application stack, including pytest;
`requirements-dev.txt` pins Pylint. These packages can be large and include
platform-specific dependencies. Use an authorized environment and resolve any
installation errors before claiming the environment is ready. Do not install into
the system interpreter. The existing `uv.lock` does not describe the stack declared
in `requirements.txt`; this setup does not migrate dependency management to `uv`.

Check the active environment without importing application modules:

```bash
python --version
python -m pip check
python -m pylint --version
```

Creating/selecting the environment and installing these dependencies is sufficient
for development-tool adoption. No service startup, database access, dataset load,
training, or application/data migration is part of setup verification.

## Required Python Check

For every change that adds or modifies `.py` files, activate the project environment
and run this command from the repository root:

```bash
python -m pylint --rcfile=pyproject.toml --errors-only <changed-files>
```

Replace `<changed-files>` with explicit paths to all added or modified Python files,
including changed Python tests. Quote paths with spaces. Exclude deleted files and
generated artifacts; skip the check if no eligible Python files changed. Do not
suppress rules or use `--exit-zero` to pass. Report failures and blocked checks.

Full lint on the same files without `--errors-only` is optional, with no initial
score threshold. The CLI check is authoritative; editor diagnostics do not replace
it. This is a contribution requirement, not an automatic merge gate: no CI or hooks
are introduced. Black and Pyrefly are optional.

For environment-only changes, verify Pylint on temporary standalone Python files
outside this repository using the same command and shared TOML. A clean file must
exit zero; an undefined-name fixture must exit nonzero with `E0602`
(`undefined-variable`). Do not import project modules, run or collect pytest, lint
or format application files, start services, connect to databases, load datasets,
or train models for this verification.

## VS Code

1. Open the repository root. In Extensions, search `@recommended` and choose whether
   to install Python (`ms-python.python`), Pylint (`ms-python.pylint`), and Black
   Formatter (`ms-python.black-formatter`). Recommendations do not install them.
2. Run **Python: Select Interpreter** and select the Python executable in your
   project environment. Verify that the integrated terminal uses that environment.
3. If the Pylint extension is installed, open a Python file and view diagnostics in
   **View > Problems**. Pylint runs from the workspace root using `pyproject.toml`.
   `fromEnvironment` prefers the selected environment but can fall back to the
   extension's bundled Pylint. Use the pinned CLI for the required check.
4. If Black Formatter is installed, use **Format Document** for formatting on
   demand. Python format on save is off by default. To opt in locally, change
   `editor.formatOnSave` to `true` inside the `[python]` section.

Only `.vscode/extensions.json` is shared. `.vscode/settings.json` stays local.
For another checkout, merge these settings into existing local settings rather
than replacing other preferences:

```json
{
  "kilo-code.new.autocomplete.enableAutoTrigger": false,
  "kilo-code.new.autocomplete.enableSmartInlineTaskKeybinding": false,
  "pylint.importStrategy": "fromEnvironment",
  "pylint.cwd": "${workspaceFolder}",
  "pylint.args": ["--rcfile=pyproject.toml"],
  "[python]": {
    "editor.defaultFormatter": "ms-python.black-formatter",
    "editor.formatOnSave": false
  }
}
```

Black is not a required development dependency. If you want its optional CLI,
install it explicitly in your development environment and format only intended
files from the repository root:

```bash
python -m pip install black
python -m black --config pyproject.toml <files-to-format>
```

Black targets Python 3.12. Pyrefly is another optional aid, already configured in
`pyproject.toml`; it is not installed or required by this setup. Neither tool
replaces the required Pylint command. Test optional editor tools on disposable
standalone fixtures for environment-only validation, not application sources.

## Assistant Workflow

Accept requests in Spanish or English. Respond in English and use English for all
generated or updated repository content, including plans, documentation,
configuration comments, code comments, docstrings, and test names. Preserve existing
identifiers, data contracts, and verbatim diagnostic output; do not translate
unrelated legacy files. See [AGENTS.md](AGENTS.md) for the complete workflow,
security boundaries, and local ETL contract-tracing skill.

Keep GitHub Copilot for inline suggestions, next-edit suggestions, and inline chat
where available in the selected plan. Use Kilo for agent-assisted planning,
architecture, coding, and debugging. The local workflow notes also distinguish
Sol for those primary tasks and Luna for subagents, queries, documentation, and
context compression through the existing ChatGPT Plus setup. These are workflow
notes, not model/provider changes made by this setup.

The original workflow notes also list custom agents, checkpoints, sandboxing,
context management, indexing, and possible MCP integrations (Context7, GitHub,
Playwright, and databases). They are optional capabilities to evaluate separately,
not integrations installed or enabled here. This setup preserves authentication,
models, providers, permissions, and the two disabled Kilo autocomplete preferences;
it does not change global configuration or enable competing inline providers.

## Application Operations

Development-tool verification is separate from application operation. The dashboard
entrypoint is `frontend/web/app/app.py`; MLflow operational context is in
`mlflow_server/start_mlflow.sh`. Review these paths and obtain the required service,
database, and data authorization before running application tasks. Test locations
and cautions are documented in [AGENTS.md](AGENTS.md).

[docs/install.md](docs/install.md) contains legacy service installation context,
not the development-tool checklist. Review it for your deployment and do not reuse
example credentials or execute service commands as environment validation. No
credentials are needed in this guide.

## References

- [AGENTS.md convention](https://agents.md/)
- [Pylint documentation](https://pylint.readthedocs.io/)
- [VS Code Python linting](https://code.visualstudio.com/docs/python/linting)
- [VS Code Python formatting](https://code.visualstudio.com/docs/python/formatting)
- [Pyrefly](https://pyrefly.org/)
- [Kilo documentation](https://kilo.ai/docs)
