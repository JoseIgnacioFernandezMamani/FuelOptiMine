---
name: docs
description: Review or update FuelOptiMine documentation in docs/, README.md and AGENTS.md. Use for installation guidance, verified commands, source links and contributor instructions without executing application workflows.
---

# Documentation

Follow the [shared instructions](../../../AGENTS.md), including the English
language policy. Do not turn documentation work into application fixes.

## Source Map

- `README.md`: current project overview, development tooling and Python checks.
- `AGENTS.md`: shared assistant scope, security and contribution rules.
- `docs/install.md`: installation context; verify its claims against source.
- `requirements.txt`, `requirements-dev.txt` and `pyproject.toml`: dependency
  and tooling declarations, not permission to install or migrate tooling.

## Procedure

1. Identify the requested audience, affected document and exact claim.
2. Verify entrypoint and directory existence before documenting commands.
   Distinguish declared dependencies from a prepared or validated environment.
3. Keep instructions consistent with `AGENTS.md`; do not duplicate its full
   rules across module guides. Preserve unrelated legacy text and user edits.
4. Label services, credentials, database access and datasets as prerequisites,
   not implicit setup verification. Use placeholders, never actual secrets.
5. For module-specific statements, load only the relevant module skill and
   inspect the smallest source section needed to establish the claim.

## Validation and Result

Check local Markdown links, command paths and internal consistency. Use only
temporary self-contained fixtures outside the repository for tooling checks.
Do not run or collect project tests, import application modules, start services,
or execute training to validate prose. No Python lint is needed for Markdown-only
changes. Return edited/reviewed paths, source evidence, checks and any unverified
operational prerequisites. A docs-only question normally needs no delegation.
