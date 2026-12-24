"""Exposure prior as a library: arrays and geometries in, arrays out.

This is the spatial model of the paper without any file handling.  At a point
``x`` the prior is

    factor(x) = max(0, 1 + road + industrial + density
                         - elevation - slope - foliage)

where the road, industrial and foliage terms decay exponentially with distance
and the other three are normalised over the study grid.  ``pm_map.py`` reads
the paper's rasters and GeoJSON files and calls the functions here.

Typical use::

    layers = Layers(roads=..., industrial=..., foliage=..., building_xy=...)
    raw_grid = raw_features(xg, yg, layers, elevation=eg, slope=sg)
    raw_sites = raw_features(xs, ys, layers, elevation=es, slope=ss)
    prior = fit_prior(raw_grid)
    sites = prior.normalise(raw_sites)
    result = robustness(prior, sites)       # result["hot_prob"] per site

All coordinates and geometries must share one metric CRS.

Without a reference station the values are a dimensionless index (1 = no
correction).  They are only expressed in ug/m3 when both the station's
features and its measured mean are supplied; see ``levels``.
"""
from __future__ import annotations

from dataclasses import astuple, dataclass, field, fields

import numpy as np
import pandas as pd

UNIT_INDEX = "index"
UNIT_UGM3 = "ug/m3"

TERM_NAMES = ("road", "industrial", "density", "elevation", "slope", "foliage")

# Raw feature behind each term, and the terms normalised over the grid.
_TERM_FEATURE = {"road": "d_road", "industrial": "d_ind", "density": "dens",
                 "elevation": "elev", "slope": "slope", "foliage": "d_fol"}
_NORMALISED = ("elev", "slope", "dens")


@dataclass(frozen=True)
class PriorParams:
    """The nine literature parameters: amplitudes and decay lengths (m).

    Amplitudes are magnitudes.  The sign of each term is part of the model:
    elevation, slope and foliage lower the expected concentration.
    """
    a_road: float = 0.21
    a_ind: float = 0.35
    a_dens: float = 0.21
    a_elev: float = 0.21
    a_slope: float = 0.07
    a_fol: float = 0.11
    l_road: float = 500.0
    l_ind: float = 1000.0
    l_fol: float = 300.0

    def __post_init__(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if not np.isfinite(v):
                raise ValueError(f"{f.name} must be finite, got {v}")
            if f.name.startswith("a_") and v < 0:
                raise ValueError(f"{f.name} is a magnitude and must be >= 0, got {v}")
            if f.name.startswith("l_") and v <= 0:
                raise ValueError(f"{f.name} must be > 0 m, got {v}")

    def vector(self) -> np.ndarray:
        return np.array(astuple(self), dtype=float)


PARAM_NAMES = [f.name for f in fields(PriorParams)]


@dataclass(frozen=True)
class Layers:
    """Vector layers in a metric CRS.  An empty layer means "none available"."""
    roads: object = ()
    industrial: object = ()
    foliage: object = ()
    building_xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))


def nearest_distance(x, y, geometries) -> np.ndarray:
    """Distance (m) from each point to the closest geometry.

    With no usable geometry every distance is infinite, so an exponential
    decay term built on it is exactly zero.
    """
    import shapely

    x, y = np.asarray(x, float), np.asarray(y, float)
    geoms = [g for g in geometries if g is not None and not g.is_empty]
    if not geoms:
        return np.full(len(x), np.inf)
    idx, dist = shapely.STRtree(geoms).query_nearest(
        shapely.points(x, y), return_distance=True, all_matches=False)
    d = np.full(len(x), np.nan)
    d[idx[0]] = dist
    return d


def building_density(x, y, building_xy, radius_m: float = 500.0) -> np.ndarray:
    """Number of building centroids within ``radius_m`` of each point."""
    from scipy.spatial import cKDTree

    pts = np.c_[np.asarray(x, float), np.asarray(y, float)]
    xy = np.asarray(building_xy, float).reshape(-1, 2)
    if len(xy) == 0:
        return np.zeros(len(pts))
    return cKDTree(xy).query_ball_point(
        pts, r=radius_m, return_length=True).astype(float)


def raw_features(x, y, layers: Layers, elevation=None, slope=None,
                 density_radius_m: float = 500.0) -> dict:
    """The six features at each point, before normalisation.

    ``elevation`` (m) and ``slope`` (degrees) are sampled by the caller; use
    NaN where the raster has no data, or ``None`` if there is no raster.
    """
    n = len(np.asarray(x))

    def column(values, name):
        if values is None:
            return np.full(n, np.nan)
        values = np.asarray(values, float)
        if values.shape != (n,):
            raise ValueError(f"{name} has shape {values.shape}, expected ({n},)")
        return values

    return {
        "d_road": nearest_distance(x, y, layers.roads),
        "d_ind": nearest_distance(x, y, layers.industrial),
        "d_fol": nearest_distance(x, y, layers.foliage),
        "dens": building_density(x, y, layers.building_xy, density_radius_m),
        "elev": column(elevation, "elevation"),
        "slope": column(slope, "slope"),
    }


def _unit(v, lo, hi):
    return np.clip((v - lo) / (hi - lo + 1e-9), 0.0, 1.0)


@dataclass(frozen=True)
class Prior:
    """A prior fitted to one study area by ``fit_prior``."""
    params: PriorParams
    norms: dict
    fill: dict
    missing: tuple
    amplitude_scale: float = 1.0

    @property
    def warnings(self) -> list[str]:
        """One sentence per term that could not be computed for this area."""
        return [f"No data for the {name} term; it is set to zero everywhere."
                for name in self.missing]

    def normalise(self, raw: dict) -> dict:
        """Scale raw features with this area's ranges.

        Isolated gaps take the area median.  A feature with no data at all
        becomes zero, which removes its term.
        """
        out = {k: raw[k] for k in ("d_road", "d_ind", "d_fol")}
        for k in _NORMALISED:
            if k not in self.norms:
                out[k] = np.zeros(len(raw[k]))
                continue
            z = _unit(raw[k], *self.norms[k])
            out[k] = np.where(np.isnan(z), self.fill[k], z)
        return out

    def terms(self, features: dict, vec=None, scale: float | None = None) -> dict:
        """The six signed terms at normalised ``features``."""
        s = self.amplitude_scale if scale is None else scale
        vec = self.params.vector() if vec is None else vec
        a_road, a_ind, a_dens, a_elev, a_slope, a_fol, l_road, l_ind, l_fol = vec
        return {
            "road": s * a_road * np.exp(-features["d_road"] / l_road),
            "industrial": s * a_ind * np.exp(-features["d_ind"] / l_ind),
            "density": s * a_dens * features["dens"],
            "elevation": -s * a_elev * features["elev"],
            "slope": -s * a_slope * features["slope"],
            "foliage": -s * a_fol * np.exp(-features["d_fol"] / l_fol),
        }

    def factor(self, features: dict, vec=None) -> np.ndarray:
        """Multiplicative correction, clipped at zero."""
        return np.clip(1.0 + sum(self.terms(features, vec).values()), 0.0, None)


def fit_prior(raw_grid: dict, params: PriorParams | None = None,
              robust_norm: bool = True, amplitude_scale: float = 1.0) -> Prior:
    """Take the normalisation ranges from a grid covering the study area.

    ``robust_norm`` uses the 1st-99th percentile instead of the extremes.
    """
    params = params or PriorParams()
    missing = []
    for term in TERM_NAMES:
        v = raw_grid[_TERM_FEATURE[term]]
        available = (v > 0).any() if term == "density" else np.isfinite(v).any()
        if not available:
            missing.append(term)

    norms, fill = {}, {}
    for k, term in (("elev", "elevation"), ("slope", "slope"),
                    ("dens", "density")):
        if term in missing:
            continue
        a = raw_grid[k][np.isfinite(raw_grid[k])]
        lo, hi = ((np.percentile(a, 1), np.percentile(a, 99)) if robust_norm
                  else (a.min(), a.max()))
        norms[k] = (0.0, hi) if k == "dens" else (lo, hi)
        fill[k] = float(np.nanmedian(_unit(raw_grid[k], *norms[k])))
    return Prior(params, norms, fill, tuple(missing), amplitude_scale)


def station_baseline(prior: Prior, station: dict, station_mean: float,
                     vec=None) -> float:
    """Citywide baseline that makes the prior equal the station at its site."""
    f = float(prior.factor(station, vec)[0])
    if f <= 0:
        raise ValueError("The prior is zero at the reference station, so it "
                         "cannot be anchored there.")
    return station_mean / f


def _check_station(station, station_mean):
    if (station is None) != (station_mean is None):
        raise ValueError("Give both the station's features and its measured "
                         "mean, or neither.")


def levels(prior: Prior, features: dict, station: dict | None = None,
           station_mean: float | None = None):
    """Return ``(values, unit)`` at normalised ``features``.

    With a station the unit is ug/m3; without one it is a relative index.
    """
    _check_station(station, station_mean)
    factor = prior.factor(features)
    if station is None:
        return factor, UNIT_INDEX
    return station_baseline(prior, station, station_mean) * factor, UNIT_UGM3


def robustness(prior: Prior, sites: dict, grid: dict | None = None,
               station: dict | None = None, station_mean: float | None = None,
               base: float = 1.0, quantile: float = 0.75,
               n_draws: int = 1000, perturb: float = 0.5, seed: int = 42,
               grid_sample: int = 5000, progress=None) -> dict:
    """Hotspot probability and ranking stability under parameter uncertainty.

    Each draw multiplies all nine parameters by independent
    ``U(1 - perturb, 1 + perturb)`` factors and re-ranks the sites.  A site is
    a hotspot when it is at or above ``quantile``; ``hot_prob`` is the share of
    draws in which that happens.  The station only rescales each draw, so it
    does not change ``hot_prob``.  Levels are in the unit ``levels`` reports.

    ``grid`` adds the same ranking check over a sample of the study grid.
    ``base`` is the level used when there is no station.  ``progress`` is
    called as ``progress(done, total)``; an exception it raises stops the run.
    """
    from scipy.stats import rankdata

    _check_station(station, station_mean)
    if not 0 <= perturb < 1:
        raise ValueError(f"perturb must be in [0, 1), got {perturb}")
    rng = np.random.default_rng(seed)
    vec0 = prior.params.vector()

    def level(vec):
        b = (base if station is None
             else station_baseline(prior, station, station_mean, vec))
        return b * prior.factor(sites, vec)

    def rho(a, b):
        return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])

    sub = f0_sub = None
    if grid is not None:
        n_grid = len(grid["d_road"])
        pick = rng.choice(n_grid, size=min(grid_sample, n_grid), replace=False)
        sub = {k: v[pick] for k, v in grid.items()}
        f0_sub = prior.factor(sub, vec0)

    pm0 = level(vec0)
    q0 = np.quantile(pm0, quantile)
    hot0 = pm0 >= q0

    oat = []
    for i, name in enumerate(PARAM_NAMES):
        row = {"parameter": name}
        for mult in (1 - perturb, 1 + perturb):
            v = vec0.copy()
            v[i] *= mult
            row[f"rho candidates x{mult:g}"] = round(rho(pm0, level(v)), 3)
            if sub is not None:
                row[f"rho grid x{mult:g}"] = round(
                    rho(f0_sub, prior.factor(sub, v)), 3)
        row["min rho"] = min(row[k] for k in row if k.startswith("rho"))
        oat.append(row)
    oat_df = pd.DataFrame(oat).sort_values("min rho").set_index("parameter")

    mult = rng.uniform(1 - perturb, 1 + perturb, size=(n_draws, len(vec0)))
    rho_c = np.zeros(n_draws)
    rho_g = np.zeros(n_draws) if sub is not None else None
    pm_draws = np.zeros((n_draws, len(pm0)))
    hot_count = np.zeros(len(pm0))
    for d in range(n_draws):
        v = vec0 * mult[d]
        p = level(v)
        pm_draws[d] = p
        rho_c[d] = rho(pm0, p)
        if sub is not None:
            rho_g[d] = rho(f0_sub, prior.factor(sub, v))
        hot_count += (p >= np.quantile(p, quantile))
        if progress is not None and ((d + 1) % 50 == 0 or d + 1 == n_draws):
            progress(d + 1, n_draws)
    hot_prob = hot_count / n_draws

    return dict(pm0=pm0, hot0=hot0, q0=q0, oat=oat_df, rho_c=rho_c,
                rho_g=rho_g, hot_prob=hot_prob,
                pm_p05=np.percentile(pm_draws, 5, axis=0),
                pm_p95=np.percentile(pm_draws, 95, axis=0),
                stable=hot0 & (hot_prob >= 0.90), pm_draws=pm_draws)
