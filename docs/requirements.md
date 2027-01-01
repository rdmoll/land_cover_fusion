# Requirements

What every phase of `land_cover_fusion` must satisfy. The roadmap
(`docs/roadmap.md`) says what to build when; this file says what "correct"
means. Decisions behind these are in roadmap section 5 (agreed 2026-12-31).

## Outputs
- R1. A run writes one label raster per AOI: uint8 Cloud Optimized GeoTIFF,
  north-up, square pixels, on the grid the config defines.
- R2. Codes follow `schemes/v1.yaml`: 0 = nodata, 255 = unresolved, other
  codes as defined there. Level-2 codes only where evidence supports them.
- R3. Pixel size is at most 2 m everywhere; 1 m where 1 m sources exist.
- R4. From Phase 2, each run also writes `confidence.tif`, `provenance.tif`,
  `legend.csv` and `run.json` (source versions and years, crosswalk hashes,
  licences and attributions, git SHA).

## Reproducibility
- R5. Same config, same data versions and same git SHA give byte-identical
  label rasters.
- R6. No LLM or other non-deterministic step decides a pixel's label.

## Sources and licences
- R7. Every source has an entry in `catalog/sources.yaml`.
- R8. With `use.commercial: true` (the default for the test sites), only
  sources marked `commercial_use: "yes"` may run; the config check enforces
  this. An entry is marked "yes" only after its current terms are read.
- R9. Share-alike sources need `use.allow_share_alike: true`.
- R10. Earth Engine sources are not used unless a later gate decides
  otherwise.
- R11. Attribution for every source used is written into `run.json`.

## Test sites
- R12. `configs/dayton.yaml`: 3 km × 3 km centered on the National Museum of
  the US Air Force, 1 m, reference year 2024.
- R13. `configs/melbourne.yaml` (tentative): 3 km × 3 km centered on
  Melbourne's CBD, 2 m, reference year 2024.
- R14. Every phase's acceptance criteria are met on both sites.

## Code
- R15. `pytest -q` and `ruff check .` pass on every commit to `master`.
- R16. Source adapters implement the `Source` protocol (roadmap 3.3) and ship
  with a crosswalk whose rows sum to 1 and cover every native code.
