# land_cover_fusion
Dataset synthesis approach to land-cover classification

See [docs/roadmap.md](docs/roadmap.md) for the approach and the phased roadmap,
and [docs/requirements.md](docs/requirements.md) for what each phase must meet.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q
lcf grid --config configs/dayton.yaml      # empty 1 m COG, 3 km x 3 km, UTM 16N
lcf grid --config configs/melbourne.yaml   # empty 2 m COG, 3 km x 3 km, UTM 55S
lcf cube --config configs/melbourne.yaml   # Phase 1 evidence cube + diagnostics
lcf cube --config configs/dayton.yaml --allow-missing   # skips NLCD until data/nlcd/ has it
```

Outputs go to `runs/<aoi>/` (git-ignored): `evidence.zarr`, `manifest.json`
(sources, years, URLs, licences, attributions, crosswalk hashes, git SHA) and
`diagnostics/` (per-source label maps, agreement, entropy, `diagnostics.png`).
Downloaded source windows are cached in `cache/`.

## License

All rights reserved; see [LICENSE](LICENSE). Data sources keep their own
licences, listed in `catalog/sources.yaml`.

## Attribution

`src/lcf/grid.py` and `src/lcf/raster_io.py` include code copied from
[rdmoll/land_cover_tools](https://github.com/rdmoll/land_cover_tools)
(commit `1c899ff`).
