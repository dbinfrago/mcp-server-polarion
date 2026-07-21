<!--
 ~ Copyright DB InfraGO AG and contributors
 ~ SPDX-License-Identifier: MIT
 -->

# RQIS Agent — Repo Guide

## Quality Gates

Run the full gate below before calling work complete.

```bash
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync mypy
uv run --no-sync pytest
```

`ruff` covers formatting and linting; `mypy` runs strict type checks.

## Key Conventions

- Keep changes small and local.
- Add type hints on public functions.
- Do not use `Any` as a type annotation.
- ALL imports at the top of the file, circular imports should be avoided.

## Polarion MCP Conventions

- Configure Polarion access with `POLARION_HOST` and `POLARION_PAT`.
- Runtime dependencies must be pinned to exact versions.
- Use Pydantic models for MCP input/output schemas and configuration.
- Do not implement deletion tools or wrap deletion methods. This includes hard
  deletion, soft-delete-by-status behavior, generated `delete_*` modules, and
  high-level `delete` or `async_delete` client methods.
