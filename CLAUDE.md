# Project: land_cover_fusion

Synthesizes many existing data sources into one georeferenced raster of
uint8 land cover labels for a region, without hand-drawn training polygons.
The approach and phased plan are in `docs/roadmap.md`; the rules a change
must meet are in `docs/requirements.md`. Read both before starting a phase.

## Tech stack
- Python 3.11+ (developed on 3.13), virtual environment in `.venv/`
- Package `lcf` in `src/lcf/`, installed editable; CLI entry point `lcf`
- Dependencies are listed in `requirements.txt` and `pyproject.toml`. Add new
  ones to both, don't just `pip install`.

## Common commands
- Set up: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .`
- Tests: `pytest -q`
- Lint / format: `ruff check . && ruff format .`
- Empty grid for a test site: `lcf grid --config configs/dayton.yaml`
- Evidence cube and diagnostics: `lcf cube --config configs/melbourne.yaml`

## Project layout
- `src/lcf/` – `grid`, `raster_io`, `scheme`, `config`, `cli`; subpackages
  `sources/` (adapters), `fuse/`, `validate/`, `agents/`
- `schemes/` – label schemes (`v1.yaml`) and maps to other legends
- `crosswalks/` – per-source legend → scheme YAML (Phase 1)
- `catalog/sources.yaml` – every source's licence, access and coverage
- `configs/` – one YAML per test site; `configs/local/` is git-ignored
- `tests/` – pytest, mirroring `src/lcf/`
- `data/`, `runs/`, `cache/` – git-ignored; never commit anything from them

## Rules specific to this project
- Output pixels are never coarser than 2 m (`lcf.grid.MAX_PIXEL_SIZE_M`).
- Outputs are meant for commercial use. A source can be enabled only if
  `catalog/sources.yaml` marks it `commercial_use: "yes"`. When adding a
  source, read its current terms and record licence, share-alike and
  attribution; set `terms_checked: true` only after reading them.
- Share-alike (ODbL) sources stay off unless a config sets
  `use.allow_share_alike: true`. Earth Engine is not used.
- No LLM in the per-pixel path. Agents only write YAML artifacts that pass
  schema tests and human review.
- Runs must be reproducible from config + data versions + git SHA.

## Coding conventions
- Type hints on all public functions; NumPy-style docstrings
- Prefer small, pure functions; keep I/O separate from computation
- Use `pathlib` for paths, `logging` (not `print`) for output
- Vectorize with NumPy rather than writing Python loops over arrays

## Workflow rules
- Run the tests and linter before saying a task is done
- Write or update tests for any behavior you change
- Ask before adding a new dependency or changing the public API

## Git
- Default branch is `master`. Work on `feature/<short-description>` or
  `fix/<short-description>` branches.
- Commit messages: short imperative summary line (≤ 72 chars), blank line,
  then details if needed
- Never commit secrets, API keys, `.env` files, or large data files
- Don't force-push or rewrite history on `master`
