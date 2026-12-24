# LoRa Pollution-Priority Planner

**Pollution-priority-aware LoRaWAN gateway placement for any city, from open data alone.**

This repository is the open-source artifact for the paper *"Robust Pollution-Priority-Aware
LoRaWAN Gateway Placement under 3D Propagation Uncertainty"* (Shabani & Selimi). It plans an
air-quality sensor network for a city that has (at most) a single reference monitoring station:

1. **PM2.5 monitoring-priority surface** — an XGBoost meteorological baseline (trained on a
   units-audited public record) extended city-wide by six physics-motivated spatial corrections.
   We treat the result as a robust *ranking*, not a calibrated map: the induced candidate ranking
   retains Spearman ρ ≥ 0.85 under simultaneous ±50% perturbation of every hand-chosen parameter.
2. **3D digital twin & radio simulation** — building obstruction from OSM footprints
   (or your own DSM/DTM fusion), free-space path loss + log-normal shadowing, evaluated by both a
   closed-form oracle and a Monte Carlo engine (NumPy/CuPy) that generalizes to correlated and
   non-Gaussian fading.
3. **Priority-weighted placement** — a coverage-consistent NSGA-II objective in which pollution
   priority appears *explicitly*; benchmarked against uniform-grid, topographic, and greedy
   set-cover baselines, and evaluated under propagation-model uncertainty (RSSI bias sweep).

## Run it on any city

```bash
pip install -r requirements.txt

# the paper's study area (Tetovo, North Macedonia), calibrated operating point:
python scripts/run_pipeline.py --config configs/tetovo.yaml            # joint placement
python scripts/run_pipeline.py --config configs/tetovo.yaml --stage pm-map   # PM2.5 surface
python scripts/run_pipeline.py --config configs/tetovo.yaml --stage gateway  # legacy open-data

# any other city: copy configs/template.yaml, change `place`, and run
python scripts/run_pipeline.py --config configs/my_city.yaml
```

`--stage joint` (default) and `--stage pm-map` are the two notebook-equivalent stages.
`--stage gateway` keeps the original open-data, gateway-only pipeline.

The pipeline needs **zero credentials and zero local data** for a new city: road/industrial/
foliage/building layers come from OpenStreetMap, elevation and slope from AWS Terrain Tiles,
and candidate sensor locations are auto-generated (near-road grid inside the city boundary,
minimum spacing enforced). Air-quality and weather records are *optional* refinements — the
priority **ranking is invariant to the spatially-constant baseline**, so placement decisions
are valid even without them.

Outputs (in `outputs/`): candidate list with priority values, reliability & SF matrices,
and a `deployment_report.json` comparing priority-weighted NSGA-II, uniform NSGA-II, and
greedy set-cover placements (coverage, hotspot coverage, average SF).

## Use it as a library

`aqlora.prior` (exposure prior, hotspot probability), `aqlora.joint` (joint sensor and
gateway placement) and `aqlora.refit` (checking the prior against deployed sensors) work on arrays and geometries. They read no files and need only
NumPy, pandas, SciPy, Shapely and pymoo.

```bash
pip install .            # library core
pip install ".[all]"     # everything the pipeline and figures need
```

Smaller extras are `geo` (rasters, vector files, open-data download), `weather` (the XGBoost
PM2.5 model) and `plots`. Up to version 1.2 a plain `pip install .` installed everything.

```python
from aqlora import joint, prior

# Coordinates and geometries in one metric CRS.
layers = prior.Layers(roads=roads, industrial=industrial, foliage=foliage, building_xy=xy)
model = prior.fit_prior(prior.raw_features(gx, gy, layers, elevation=ge, slope=gs))
sites = model.normalise(prior.raw_features(sx, sy, layers, elevation=se, slope=ss))
values, unit = prior.levels(model, sites)          # "index", or "ug/m3" given a station
hot = prior.robustness(model, sites)["hot_prob"]

data = joint.build_joint_data(ids, lat, lon, values, mean_rssi=rssi, hotspot_prob=hot,
                              gateway_ok=can_host_gateway, locked_sensors=already_deployed)
ctx = joint.make_context(data, delta=0.0)
plan = joint.optimize(ctx, m=15, k=5)
gateways = joint.strengthen_gateways(ctx, plan["S"], plan["G"])   # optional, not in the paper
print(joint.describe(ctx, plan["S"], gateways))
```

- **No station, no µg/m³.** Without a reference station the prior is a relative index.
- **Missing layers** give a zero term, listed in `model.warnings`.
- **Site roles.** `sensor_ok` / `gateway_ok` limit which sites can host what. Locked sites are in
  every plan and count towards M or K.
- **Signal to spare.** The search only asks whether a link is reliable. `strengthen_gateways` keeps
  the sensors and picks, exactly, the gateway sites with the strongest weakest link. No objective
  gets worse.
- **Link matrices** are `[sensor, gateway]` and may be asymmetric. NaN means no link.
- **Measured links.** `measured_rssi` replaces the prediction for links that exist. They get no
  radio-model offset, and only their own variation in time instead of the full shadowing.

Once sensors are deployed, `aqlora.refit` checks the prior against them:

```python
from aqlora import refit

effect, days = refit.site_effects(daily)           # daily[site, day] in µg/m³, NaN = no data
result = refit.check_refit(model, sites, effect)   # the sites with an effect
result["accepted"], result["params"]
```

It compares the sensors with each other on the same days, so season and weather cancel out. The
nine parameters are pulled towards their published values, and the refit is accepted only if it
predicts left-out sites better than chance would explain. Use values that were corrected against
a reference station. This step is not part of the paper.

## Notebook parity (canonical experiments)

The two notebooks used for the paper are committed verbatim in `notebooks/`:

| Notebook | Package equivalent | CLI |
|---|---|---|
| `NSGA_2_LoRa_joint.ipynb` | `aqlora.joint` | `--stage joint` |
| `synthetic_pm_map_v2.ipynb` | `aqlora.pm_map` | `--stage pm-map` |

The package ports keep the notebooks' link model, three objectives, cardinality-preserving
NSGA-II operators, compromise selection rule, units audit, weather model, spatial corrections,
station anchoring, robustness draws, output columns, and summary schema. `joint` also exposes
an optional CuPy backend (`--no-gpu` disables it) that mirrors the notebook's GPU path.

Validate the committed artifacts and the notebook logic at any time:

```bash
python scripts/check_parity.py --config configs/tetovo.yaml            # full
python scripts/check_parity.py --config configs/tetovo.yaml --quick    # smoke test
python scripts/check_parity.py --config configs/tetovo.yaml --strict   # also require GPU site set
```

The harness proves the notebook's saved plan reproduces its exact metrics
(100% sensor coverage, 12 hotspot sensors, 80.8% weighted coverage, average SF 7.10,
representativeness error 0.0866) and that the PM surface/summary match the saved artifacts.

**GPU caveat.** The saved notebook run used CuPy, so its exact Pareto selection
(sensors `5,8,11,15,33,39,40,41,58,60,61,63,65,87,99`; gateways `14,31,36,64,83`) is only
asserted with `--strict`. On CPU the NSGA-II explores a different Pareto frontier and the
compromise plan differs, while the algorithm, link model, and per-plan metrics are identical.

### PM-map raw inputs

`--stage pm-map` needs the raw geospatial layers, which are not shipped (they are large).
Set `export PM_MAP_RAW=/path/to/pm_map_raw` (the config resolves `${PM_MAP_RAW}`), laid out as:

```text
pm_map_raw/
├── AP_01806_FBS_F0820_RT1/AP_01806_FBS_F0820_RT1/AP_01806_FBS_F0820_RT1_reprojected.dem.tif
├── viz/viz.hh_slope.tif
├── roads.geojson
├── industrial_areas.geojson
├── tetovo_buildings.geojson
└── foliage.geojson
```

A rerun on this data reproduces the committed `candidate_locations_with_pm.csv` surface columns
(`predicted_pm`, `pm_p05/p95`, `hotspot`, `hotspot_prob`, `spatial_factor`, all `term_*`)
and the summary's `units`, `spatial`, and `robustness` blocks to numerical precision, along with
the exact layer counts (roads 248, industrial 21, buildings 13,114, foliage 13, grid 168×178,
29,904 points inside the DEM). The committed artifacts are the reference outputs.

The weather-model block is reproducible only with the exact weather export used for the paper:
the public meteostat file in `data/tetovo/` has no dewpoint (`dwpt`) or peak-gust (`wpgt`)
columns, so those features are dropped and the chronological holdout differs. Seasonal scaling
(`pm_winter`, `pm_summer`) and model metrics therefore change, while the station-anchored spatial
surface — the part the optimizer consumes — is unchanged. Supply a weather CSV with `dwpt` and
`wpgt` to reproduce the reference holdout (`R² ≈ 0.709`, `RMSE ≈ 12.84`).

`scripts/run_notebooks.py joint|pm-map` executes a patched temporary copy of a notebook against
the local data without modifying the committed notebook.

## Reproducing the paper's experiments

| Paper section | What | How |
|---|---|---|
| IV — units audit | aqicn exports are AQI sub-indices, not µg/m³ | `air_quality.audit_units` (PM2.5 > PM10 on 99% of days) + EPA breakpoint inversion |
| IV-B — priority surface | baseline-relative spatial forcing | `air_quality.priority_surface` |
| IV-C — robustness | ±50% joint MC over all 9 parameters | `air_quality.sensitivity_analysis` (1,000 draws) |
| V — link model | closed-form oracle vs Monte Carlo engine | `propagation.closed_form` / `propagation.monte_carlo` |
| V-D — weighted objective | hotspot weights (γ threshold) + coverage-consistent f1/f2 | `air_quality.hotspot_weights`, `optimize.GatewayPlacement` |
| VI-D — calibrated evaluation | −12.4 dB operating point / bias sweep | set `rssi_bias_db` in the config and re-run |
| VI — baselines | greedy weighted max-coverage | `optimize.greedy_placement` |

The paper's exact input data for Tetovo ships in `data/tetovo/`: the 99 surveyed candidate
locations (with the corrected node-46 elevation), the MOEPP/aqicn daily record (AQI-encoded —
the pipeline audits and converts it), and the meteostat hourly weather export.

Set `rssi_bias_db: 0` for the optimistic radio model or `-12.4` for the field-calibrated
operating point used in the paper. Sweep it over `{0, -5, -10, -12.4, -15, -20}` to reproduce
the robustness analysis.

## Fading models (why the Monte Carlo engine exists)

`aqlora.fading` provides samplers for models with **no closed-form** link statistics:
spatially **correlated shadowing** (Gudmundson, exponential decorrelation),
**Rician multipath** (K-factor), and an **empirical** sampler that bootstraps
field-measured RSSI residuals. The i.i.d. Gaussian case has an exact closed form
(`propagation.closed_form`), which the engine uses as a correctness oracle; the Monte
Carlo engine is what makes the richer models tractable, on CPU or GPU:

```python
from aqlora import propagation, fading
sampler = fading.correlated_shadowing(coords_xy, sigma_db=8.0, decorrelation_m=150)
rel, sf = propagation.monte_carlo(mu, sens, 8.0, sampler=sampler)  # GPU if cupy present
```

## Notes & provenance

- **Building heights:** by default estimated from OSM `height`/`building:levels` tags with a
  configurable fallback. The paper's Tetovo study used an ALOS PALSAR DSM + FABDEM DTM fusion
  over Microsoft ML footprints; those rasters require (free) registration, so the repo ships the
  OSM path for out-of-the-box replication and documents the fusion as the higher-fidelity option.
- **Air-quality data:** aqicn.org daily exports are AQI sub-indices. The pipeline detects this
  (PM2.5 > PM10 test) and inverts the EPA breakpoints before any training. All model outputs
  are µg/m³.
- **Hardware model:** LilyGO T-Beam v1.2 / Semtech SX1276, EU 868 MHz (Table I of the paper);
  all link-budget parameters are configurable.
- **GPU:** install `cupy-cuda12x` to run the Monte Carlo engine on GPU; the pipeline falls back
  to NumPy (and the closed-form oracle via `--skip-mc` is exact and instant for the i.i.d.
  Gaussian model).

## Citation

```bibtex
@inproceedings{shabani2027lora,
  title     = {Robust Pollution-Priority-Aware LoRaWAN Gateway Placement
               under 3D Propagation Uncertainty},
  author    = {Shabani, Samir and Selimi, Mennan},
  year      = {2027},
  note      = {Under review}
}
```

## License

MIT — see [LICENSE](LICENSE).
