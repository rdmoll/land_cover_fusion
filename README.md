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
```

Outputs go to `runs/<aoi>/` (git-ignored).

## License

All rights reserved; see [LICENSE](LICENSE). Data sources keep their own
licences, listed in `catalog/sources.yaml`.

## Attribution

`src/lcf/grid.py` and `src/lcf/raster_io.py` include code copied from
[rdmoll/land_cover_tools](https://github.com/rdmoll/land_cover_tools)
(commit `1c899ff`).
