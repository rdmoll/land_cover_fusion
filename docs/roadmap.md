# Land cover by data fusion: approach and roadmap

Draft, 2026-12-31. Phase 0 decisions recorded 2026-12-31 (section 5). Phase 1 built 2027-01-02 (status under Phase 1).

Goal: for any region, synthesize many existing data sources into one georeferenced raster of unsigned-integer land cover labels, without hand-drawn training polygons. AI agents help find, catalogue and map sources; the per-pixel labeling stays deterministic and reproducible.

---

## 1. Where `land_cover_tools` stands today

Read from `rdmoll/land_cover_tools`, `main` at `1c899ff` (PR #1 `feature/unet-landcover`, merged 2026-10-17). About 1,100 lines of `src/`, 500 of tests.

| Module | What it does | Reusable for fusion? |
|---|---|---|
| `imagery.py` | STAC search on Planetary Computer, latest-year NAIP mosaic, warp to snapped 1 m UTM grid (`target_grid`, `utm_epsg`, `merge_first`) | **Yes**, the grid and STAC/warp code is exactly what source adapters need |
| `raster_io.py` | `GeoGrid` dataclass, GeoTIFF read/write with color table | **Yes**, as is |
| `config.py` | YAML config, class table (IDs 1–65535, 0 = nodata, name, color) | Partly; class table yes, the rest is U-Net specific |
| `labels.py` | Burns QGIS polygons to the grid, chip selection | Only `rasterize_labels` pattern |
| `model.py`, `train.py`, `predict.py` | U-Net (ResNet-34, smp) on 256 px chips, tiled prediction | Not for fusion; **useful later** as the 1 m refiner trained on fused pseudo-labels (Phase 5) |

Current classes: `1 water, 2 tree_canopy, 3 low_vegetation, 4 impervious, 5 bare_ground`. NAIP only, so CONUS only, held fully in memory (~50 B/m²).

The repo's `CLAUDE.md` says to ask before adding dependencies or changing the public API, and to use `feature/<name>` branches for non-trivial work.

---

## 2. Recommendation: new repo, not a branch

**Start a separate repo (working name `land_cover_fusion`). Keep `land_cover_tools` as the 1 m U-Net tool, and later teach it to accept a fused label raster in place of QGIS polygons.**

Why:

1. **A branch is for work that merges back.** The fusion pipeline is a different product (label synthesis from many sources vs. supervised segmentation of one image). It would live on a branch indefinitely or replace `main` wholesale. Neither is a good use of a branch.
2. **Different dependency footprint.** Fusion needs many data clients (STAC, OSM/Overpass or Overture, possibly Earth Engine, PDAL/3DEP), xarray/dask for tiling, and an agent layer. It does not need torch. The U-Net repo does. Mixing them makes both heavier.
3. **Cleaner context for coding agents.** Your phased-plan workflow works best when the repo's `CLAUDE.md`/requirements doc describes one thing. Two paradigms in one tree confuse agents and reviewers.
4. **The two compose well as separate tools.** Fusion outputs `labels.tif` + `confidence.tif`. `land_cover_tools` gains one small feature branch (`feature/raster-labels`): read a label raster, mask to confidence > threshold, train as now. That is the only change to the old repo, and it does merge back.
5. **Reuse cost is small.** `GeoGrid`, `target_grid`, `utm_epsg`, `write_raster` and the STAC warp are ~250 lines. Copy them in with attribution in Phase 0. Extract a shared `geogrid` package only if both repos keep changing them (unlikely).

When a branch would be the better call: if you decide the end product is *only* "better training labels for the U-Net" and never a standalone label product. Nothing on the Notion page suggests that.

---

## 3. Design

### 3.1 Target label scheme

Two-level code in `uint8`: tens digit = level 1, units = level 2. `0` = nodata, `255` = unresolved (sources disagree, confidence below threshold). Level 1 is roughly the common denominator of WorldCover / Dynamic World / NLCD, so every source can map to it; level 2 is filled only where a source supports it.

| L1 | Name | L2 examples | Old repo class |
|---|---|---|---|
| 10 | Water | 11 permanent, 12 seasonal | 1 water |
| 20 | Tree cover | 21 deciduous, 22 evergreen | 2 tree_canopy |
| 30 | Shrub | | 3 low_vegetation |
| 40 | Grass / herbaceous | | 3 low_vegetation |
| 50 | Cropland | 51 row crop, 52 orchard/vineyard | 3 low_vegetation |
| 60 | Wetland | 61 herbaceous, 62 woody | 3 |
| 70 | Built | 71 building, 72 road/paved, 73 other impervious | 4 impervious |
| 80 | Bare / sparse | 81 rock, 82 sand, 83 soil | 5 bare_ground |
| 90 | Snow / ice | | n/a |

Stored as `schemes/v1.yaml` (code, name, color, parent, definition text). `schemes/v1_to_land_cover_tools.yaml` maps v1 back to the five `land_cover_tools` classes. Definitions are land **cover**, not land use: OSM `landuse=residential` is evidence of built + trees + grass, not a class.

### 3.2 Candidate sources

Checked 2026-12-31 against the providers' pages where noted.

| Group | Source | Res. | Coverage / years | Role | Access, license |
|---|---|---|---|---|---|
| Global LC priors | ESA WorldCover | 10 m | 2020, 2021 | 11-class prior | Planetary Computer, CC-BY 4.0 |
| | Esri / Impact Observatory annual LULC | 10 m | 2017–2025 | 9-class prior, year match | Planetary Computer / AWS, CC-BY 4.0 |
| | Copernicus LCFM global land cover | 10 m | 2020 out, annual to 2026 planned | newer prior, check classes | CLMS / Copernicus Data Space, free |
| | Google Dynamic World | 10 m | per S2 scene, 2015– | per-class **probabilities**, seasonal | Earth Engine, CC-BY 4.0 |
| US LC | Annual NLCD Coll. 1.3 | 30 m | CONUS 1985–2025 (v1.3, Dec 2026) | 16-class prior, **confidence**, fractional impervious, change | USGS/MRLC, public domain |
| | USDA Cropland Data Layer | 30 m | annual | crop type → 5x | USDA, public domain |
| | NWI wetlands, NHD hydrography | vector | | wetland/water | USFWS / USGS |
| Vector semantics | OpenStreetMap | vector | global, mixed | water, roads (buffered by `highway` type), landuse/natural, buildings | Overpass or Overture/Geofabrik, **ODbL** |
| | MS / Google building footprints, Overture | vector | near-global | 71 building | ODbL / CC-BY variants |
| Structure | USGS 3DEP lidar | 1 m DEM, point clouds | most of CONUS | nDSM → tree/shrub/building height; ASPRS point classes | public domain |
| | Meta/WRI canopy height | 1 m | global | tree vs shrub vs grass | CC-BY 4.0 |
| | Copernicus DEM GLO-30 | 30 m | global | slope, terrain context | free |
| Water | JRC Global Surface Water | 30 m | 1984– | occurrence/seasonality → 11 vs 12 | Planetary Computer |
| EO | NAIP | 0.6–1 m | CONUS | NDVI, texture, 1 m edges | Planetary Computer (already used) |
| | Sentinel-2 L2A, Landsat | 10–30 m | global | spectral indices, phenology | Planetary Computer |
| | Sentinel-1 RTC | 10 m | global | water (low σ⁰), built (double bounce, high VV/VH coherence), roughness | Planetary Computer |
| Embeddings | AlphaEarth Satellite Embedding | 10 m, 64-d | annual 2017–2024 | features for learned fusion | Earth Engine; GCS bucket is provider-pays; CC-BY 4.0 |

Start with sources on Planetary Computer and USGS (no Earth Engine account, no egress cost). Earth Engine is not used (decision 4); revisit only if Phase 4 shows its sources move accuracy, and note that commercial Earth Engine use needs its own licence.

Outputs are planned for **commercial use** from the start (decision 5). Every source's licence, share-alike status and access route is recorded in `catalog/sources.yaml`. A config with `use.commercial: true` can enable only sources marked `commercial_use: "yes"`; sources marked `check` stay off until their current terms are read and the catalog updated (each Phase 1 adapter PR does this for its source). Share-alike (ODbL) sources such as OSM and MS footprints need an explicit `use.allow_share_alike: true`, so whether derived label rasters may carry ODbL duties is a decision to make before they are enabled. The licences in the table above are as found on 2026-12-31 and not yet re-checked.

Note on independence: WorldCover, Esri/IO, Dynamic World and LCFM are all Sentinel-driven ML products. Their errors are correlated (same clouds, same confusions). Treat them as one "family" in the weighting, or the fusion will be overconfident where they agree for the wrong reason. Lidar, OSM, footprints and SAR are the genuinely independent evidence.

### 3.3 Harmonization

Everything lands on one `GeoGrid` per region (reuse `target_grid`, or `grid_from_center` for a square AOI around a point). Output pixels are **never coarser than 2 m** (decision 2): 1 m in CONUS with NAIP/3DEP, up to 2 m elsewhere. 10 m and 30 m sources are resampled onto the grid, never the other way round.

Each **source adapter** (`sources/<name>.py`) implements one interface:

```python
class Source(Protocol):
    name: str
    family: str
    year: int | None

    def fetch(
        self, grid: GeoGrid, cache: Path
    ) -> xr.Dataset: ...  # native values on grid
    def evidence(
        self, ds: xr.Dataset, scheme: Scheme
    ) -> xr.DataArray: ...  # (class, y, x) in [0,1] or NaN
```

- **Legend crosswalk** per source in `crosswalks/<source>.yaml`: native code → soft distribution over target codes (e.g. WorldCover `30 grassland` → `{40: 0.8, 50: 0.2}`). Soft, so ambiguous classes don't force a wrong hard call. Unit-tested: rows sum to 1, every native code covered.
- **Resampling**: categorical coarse → fine by nearest, plus an edge mask (pixels within ½ source pixel of a class boundary get evidence down-weighted). Fine → coarse by class fractions. Continuous (height, NDVI, σ⁰) by bilinear/average.
- **Vector**: rasterize with `all_touched=False`; roads buffered by width per `highway` class; OSM registration error handled by a small erosion before burning.
- **Time**: one reference year per run. Each source's weight decays with |year − ref|; change products (Annual NLCD change, IO year-to-year) flag pixels where older evidence shouldn't count.
- **Output of this stage**: an evidence cube `E[s, k, y, x]` (Zarr, chunked by tile) plus a per-source validity mask.

### 3.4 Fusion

Three stages, each usable on its own so you can ship after stage A.

**A. Rules + weighted opinion pool (deterministic baseline)**
- Hard precedence rules for high-precision evidence, e.g. building footprint ∧ nDSM > 2.5 m → 71; OSM/NHD water ∧ JRC occurrence > 50 % → 11; nDSM > 3 m ∧ NDVI > 0.3 → 20.
- Elsewhere a log-linear pool: `score_k = Σ_s w_{s,k} · log(E_{s,k} + ε) + log π_k`, label = argmax, confidence = softmax margin. Initial `w` from published per-class accuracies (WorldCover/NLCD validation reports).
- Write `labels.tif` (uint8 COG), `confidence.tif` (uint8 0–100), `provenance.tif` (which rule/source family decided), `legend.csv`, `run.json` (source versions, years, crosswalk hashes, git SHA).

**B. Learned source weights (Dawid–Skene)**
- Treat each source as a noisy annotator with its own confusion matrix; fit by EM over the region (optionally stratified by eco-region or terrain). This learns, without hand labels, that e.g. NLCD over-calls grass in sparse suburbs. Group correlated sources by family to soften the independence assumption.

**C. Pseudo-label refinement at full resolution**
- Take pixels with confidence > τ as training labels, fit a model on independent features (NAIP bands + NDVI, nDSM, S1 σ⁰, S2 indices, optionally AlphaEarth embeddings), predict all pixels. Options: LightGBM per pixel (fast, CPU/GPU) or the existing `land_cover_tools` U-Net (sharper 1 m edges).
- Spatial clean-up: sieve, then majority within segments (meanshift or SLIC on NAIP), or a dense CRF using confidence as the unary.

### 3.5 Where AI agents help (and where they shouldn't)

Keep the LLM out of the per-pixel path. Outputs must be reproducible from config + data versions. Agents produce **reviewed artifacts** that get committed:

1. **Source scout**: given an AOI, search STAC catalogs, USGS/state/county GIS portals and OSM tag stats; write a `catalog/<aoi>.yaml` entry (URL, CRS, res, year, license, legend) per candidate. You approve which go in.
2. **Crosswalk drafter**: read a product's legend/ATBD and propose `crosswalks/<source>.yaml` with soft weights and a one-line reason per row. Human sign-off; tests enforce structure.
3. **QA analyst**: after a run, read the disagreement and provenance rasters plus stats, produce a short report of where and why sources conflict, and suggest rules or reference points to sample.
4. **Adapter writer**: the coding agent in your phased-plan workflow writes new `sources/*.py` against the Protocol and its tests.

Your local Gemma agent loop (`gemma-agent-tools`: read_file, list_folder, run_python with y/N) is a reasonable harness for 2 and 3; give it read-only tools over the catalog and the run outputs.

### 3.6 Validation

No hand-drawn training labels does not mean no reference data. Plan:

- **Independent reference points**: Annual NLCD reference data product (CONUS), the IIASA/Geo-Wiki global 10 m reference set, LUCAS in Europe. Map each to the scheme via its own crosswalk.
- **Your own sample**: stratified random points per mapped class (≈50–100 per class per AOI), labeled in QGIS against the best available aerial imagery (NAIP in the US). Small, but it's the only reference at 1–2 m.
- **Metrics**: overall accuracy, per-class user's/producer's accuracy, area estimates with confidence intervals using the stratified estimator (Olofsson et al. 2014 good practice), boundary F-score at 1 m.
- **Leave-one-source-out**: how much each source changes the map and the accuracy; drop sources that add cost but no accuracy.
- **Calibration**: reliability curve of `confidence` vs. observed accuracy, so the threshold τ in 3.4C means something.

### 3.7 Risks

| Risk | Mitigation |
|---|---|
| Correlated errors across Sentinel-based products | Family grouping in weights; lean on lidar, SAR, OSM as independent checks |
| Land use vs land cover confusion (OSM, CDL) | Crosswalks map to cover only; land-use tags become soft evidence over several classes |
| Temporal mismatch (NAIP year ≠ lidar year ≠ 2021 WorldCover) | Reference year, weight decay, change masks; record years in `run.json` |
| Misregistration of vectors and old imagery | Erode before burn; edge down-weighting; check offsets on a test AOI |
| Validation circularity (reference built from the same products) | Prefer reference data not derived from the fused sources; keep your own sample independent |
| Licensing for commercial use: OSM and MS footprints are ODbL (share-alike for derived databases), most others CC-BY, some terms unchecked | Licence per source in `catalog/sources.yaml`; commercial configs block sources not cleared for commercial use; ODbL sources need an explicit opt-in; attribution carried into `run.json` |
| Scale and memory at 1 m | Tile-based processing (xarray/dask, Zarr), one SLURM array task per tile, COG/VRT mosaic |
| Earth Engine dependence | Not used (decision 4); Planetary Computer + USGS first |
| Agent drift / hallucinated legends | Agents only write YAML artifacts that pass schema tests and your review |

---

## 4. Roadmap

Same shape as your coding-agent plans: phases, work packages (WP), acceptance criteria, and a sign-off gate between phases. Test AOIs throughout (decision 6):

- **Dayton, Ohio (US)**: 3 km × 3 km centered on the National Museum of the US Air Force (39.78139° N, 84.11056° W), 1 m, UTM 16N, `configs/dayton.yaml`. NAIP, 3DEP and Annual NLCD all cover it.
- **Melbourne, Australia (non-US, tentative)**: 3 km × 3 km centered on the CBD (37.814° S, 144.963° E), 2 m, UTM 55S, `configs/melbourne.yaml`. Keeps the global path honest from Phase 0 on: no NAIP, 3DEP or NLCD there.

### Phase 0: decisions and skeleton
- WP0.1 Decide: scheme v1 (3.1), reference year, target resolution per AOI, Earth Engine yes/no. **Done 2026-12-31, see section 5.**
- WP0.2 Create `land_cover_fusion` repo: `src/lcf/{grid,raster_io,scheme,config}.py`, `sources/`, `crosswalks/`, `fuse/`, `validate/`, `agents/`, `configs/`, `tests/`. Copy grid/IO code from `land_cover_tools` with attribution. `CLAUDE.md` + requirements doc for the agent workflow.
- WP0.3 Config schema: AOI, grid, ref year, enabled sources, fusion params, output paths.
- WP0.4 Code licence: `LICENSE` is all rights reserved (added 2027-01-01), which keeps every option open for commercial use. Revisit before any public release or outside contributions.
- **Accept**: `pytest` green, `lcf grid --config` writes an empty COG on the right grid for both AOIs (Dayton and Melbourne).
- **Gate**: you sign off scheme and repo layout.

### Phase 1: first five source adapters and the evidence cube
- WP1.1 `Source` protocol, cache layer, evidence cube in Zarr.
- WP1.2 Adapters: ESA WorldCover, Esri/IO annual, Annual NLCD (+ confidence, impervious fraction), JRC GSW, OSM (water, roads, buildings, landuse/natural).
- WP1.3 Crosswalk YAMLs for each (agent-drafted, human-reviewed), with structural tests.
- WP1.4 Diagnostic plots: per-source label maps, agreement count, entropy.
- **Accept**: both AOIs produce a cube; crosswalk tests pass; agreement map looks plausible.
- **Gate**: review crosswalks and the disagreement map.
- **Status (2027-01-02, branch `feature/phase1-sources`)**:
  - Built: `Source` protocol and helpers (`lcf.sources.base`), crosswalks (`lcf.crosswalk`, `crosswalks/*.yaml`), five adapters, the Zarr cube with `manifest.json` (`lcf.cube`), diagnostics (`lcf.diagnostics`) and `lcf cube --config`.
  - Licences read on 2027-01-02 and recorded in `catalog/sources.yaml`: WorldCover and Esri/IO CC BY 4.0; Annual NLCD US public domain; JRC GSW free and without restriction of use, with attribution. All four are cleared for commercial use. OSM is ODbL: a label raster built from it is likely a derivative database that must stay ODbL if shared, so it stays off (share-alike opt-in) until decided.
  - Access: WorldCover, Esri/IO and GSW are read as COGs straight from public buckets (no Planetary Computer). Annual NLCD has no open URL (EarthExplorer, MRLC, ScienceBase, or requester-pays S3), so its paths are set per config (`sources.options.nlcd_annual`). OSM reads a local GeoJSON export.
  - Both AOIs produce a cube from WorldCover, Esri/IO and GSW. NLCD ran only on synthetic test data; Dayton needs its NLCD files in `data/nlcd/`.
  - Crosswalks were drafted by Claude from the published legends and need review at the gate.

### Phase 2: baseline fusion (stage A) and outputs
- WP2.1 Rule engine (YAML rules with precedence, unit-tested on synthetic arrays).
- WP2.2 Log-linear pool with prior weights; confidence; `255` unresolved.
- WP2.3 Writers: `labels.tif`, `confidence.tif`, `provenance.tif`, `legend.csv`, `run.json`; QGIS style file.
- **Accept**: end-to-end `lcf run` on both AOIs; deterministic (same config → identical hash).
- **Gate**: visual review in QGIS.

### Phase 3: structure and fine detail
- WP3.1 3DEP: DEM/DSM → nDSM (PDAL or USGS 1 m DEM + lidar DSM); optional ASPRS point classes.
- WP3.2 Building footprints (MS/Overture), canopy height (Meta/WRI).
- WP3.3 NAIP NDVI/texture; Sentinel-1 RTC σ⁰ (VV, VH, ratio) and Sentinel-2 indices.
- WP3.4 Rules that use structure (tree vs shrub vs grass by height; building vs paved).
- **Accept**: 1 m output where 3DEP exists; building and canopy edges match NAIP by eye.

### Phase 4: validation harness
- WP4.1 Reference loaders (NLCD reference, Geo-Wiki 10 m set) + crosswalks.
- WP4.2 QGIS sampling helper: stratified random points from `labels.tif`, labeling template.
- WP4.3 Metrics, stratified area estimates, confidence calibration, leave-one-source-out report.
- **Accept**: one-command accuracy report per AOI; baseline numbers recorded.
- **Gate**: decide which sources stay, and whether Earth Engine sources are worth adding.

### Phase 5: learned fusion (stages B and C)
- WP5.1 Dawid–Skene EM with source families; compare against prior weights on Phase 4 metrics.
- WP5.2 Pseudo-label refinement: LightGBM baseline on NAIP/nDSM/S1/S2 (± AlphaEarth).
- WP5.3 In `land_cover_tools`, branch `feature/raster-labels`: accept a label raster + confidence mask instead of polygons; train the U-Net on fused labels; compare.
- WP5.4 Spatial regularization (segment majority or CRF).
- **Accept**: beats Phase 2 baseline on per-class accuracy without hurting calibration.
- **Gate**: pick the default fusion path.

### Phase 6: agent layer
- WP6.1 Source scout agent → `catalog/<aoi>.yaml`.
- WP6.2 Crosswalk drafter agent (formalizes what was done by hand in Phase 1).
- WP6.3 QA analyst agent: reads run outputs, writes `qa_report.md`.
- WP6.4 Tool permissions: read-only by default, network only to listed catalogs, no writes outside `catalog/` and `reports/`.
- **Accept**: on a new AOI, the scout + drafter produce a usable source set with one round of your edits.

### Phase 7: scale out
- WP7.1 Tiling (dask, Zarr), per-tile runs as SLURM array jobs, GPU for stage C.
- WP7.2 Mosaic to COG + VRT; output STAC catalog of runs.
- WP7.3 Change mode: two reference years → change raster with confidence.
- **Accept**: a county-size AOI at 1 m runs within your HPC allocation; tile seams invisible.

---

## 5. Phase 0 decisions (agreed 2026-12-31)

1. **Target scheme**: adopt v1 (3.1), with a map back to the five `land_cover_tools` classes.
2. **Resolution**: 2 m is a hard upper limit on output pixel size. 1 m in CONUS first; up to 2 m elsewhere. Resolution is a config value, checked against the limit.
3. **Reference year**: 2024 by default, set per AOI in its config. NAIP years differ by state, so each AOI's source years are checked in Phase 1.
4. **Earth Engine**: not used for now; revisit at the Phase 4 gate.
5. **Use of outputs**: plan for commercial use from the outset. Licences are tracked per source and enforced by the config check (3.2).
6. **Repo**: new repo `land_cover_fusion`, package `lcf`. Test sites are Dayton (US) and Melbourne (non-US, tentative), as in section 4.
7. **Code licence** (2027-01-01): all rights reserved for now (WP0.4). Data-source licences are separate and tracked in `catalog/sources.yaml`.
