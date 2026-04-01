# AGENTS.md

## Cursor Cloud specific instructions

### Overview

OpenSpace is a self-evolving skill engine for AI agents. The repo has two main services:

1. **Python backend** (`openspace` package) — core engine, MCP server, dashboard API, CLI
2. **React frontend** (`frontend/`) — Vite + React + Tailwind dashboard UI

### Running services

- **Dashboard backend**: `openspace-dashboard --port 7788` (Flask, serves `/api/v1/*`)
- **Dashboard frontend**: `cd frontend && npm run dev` (Vite, port 3789 via `package.json`, proxies `/api` to port 7788)
- **MCP server** (stdio): `openspace-mcp` (used by host agents, not typically started manually)
- **CLI**: `python3 -m openspace --help`

Entry-point scripts are installed to `~/.local/bin/` — ensure `PATH` includes `$HOME/.local/bin`.

### Lint / Test / Build

- **Python lint**: `flake8 --max-line-length=120 openspace/` and `black --check openspace/`
- **Python tests**: `pytest tests/ -v` (18 unit tests, no external services needed)
- **Frontend type check**: `cd frontend && npx tsc --noEmit`
- **Frontend build**: `cd frontend && npm run build`

### Gotchas

- The `pyatspi` package (listed under `[linux]` extras) is not installable via pip; use `pip install -e '.[dev]'` instead of `pip install -e '.[dev,linux]'`.
- The frontend dev server port is set to 3789 in `package.json` (`vite --port 3789`), not the default 3888 mentioned in `vite.config.ts` (the CLI flag overrides the config default).
- The Vite config at `frontend/vite.config.ts` proxies `/api` requests to the backend at `http://127.0.0.1:7788`.
- The MCP server `--transport sse` mode has a compatibility issue with the installed `mcp` package version; stdio mode works correctly.
- The `openspace` CLI and Python API require an LLM API key (e.g. `ANTHROPIC_API_KEY`) to execute tasks; dashboard and tests work without one.
