"""Refit the exposure prior to a deployed sensor network.

A handful of sensors cannot freely determine nine parameters, so the refit is
a maximum a posteriori estimate: each parameter is pulled towards its published
value, and moves only as far as the sensors insist.  Whether the result is any
better is then tested on sites it was not fitted to (``check_refit``).

What is fitted is the pattern between places, not the level.  ``site_effects``
compares the sensors with each other on the same days, so a cold spell, a
season or a sensor that started late does not look like a clean or dirty place.

Typical use::

    effect, days = site_effects(daily)          # daily[site, day], NaN = none
    result = check_refit(prior, features, effect)
    if result["accepted"]:
        prior = fit_prior(raw_grid, result["params"])

``features`` are the sites' normalised features from ``Prior.normalise``.
"""
from __future__ import annotations

import numpy as np

from .prior import PARAM_NAMES, Prior, PriorParams

#: Spread of a parameter around its published value, on a log scale.  It is
#: the spread of the +-50 % draws in ``prior.robustness``.
PRIOR_SPREAD = 0.29
#: Parameters stay within this factor of their published value.
MAX_FACTOR = 4.0
#: Nine parameters and a level need more sites than this to say anything.
MIN_SITES = 8
MIN_DAYS = 14
#: Daily means below this (ug/m3) are at the noise level of low-cost sensors,
#: and their logarithm would dominate the fit.
FLOOR = 1.0
#: The held-out gain has to exceed this many standard errors.  In simulations
#: with correct published values it lets about 5 % of the refits through.
MIN_GAIN_SE = 1.645
_NOISE_GRID = np.geomspace(0.03, 1.0, 60)


def site_effects(daily: np.ndarray, min_days: int = MIN_DAYS) -> tuple:
    """How much dirtier or cleaner each site is than the others, day by day.

    ``daily`` is ``[site, day]`` in ug/m3 with NaN for missing days.  Returns
    ``(effect, days)``: the log ratio of each site to the network, averaged
    over the days it shares with at least half of the other sites, and the
    number of those days.  Sites with fewer than ``min_days`` of them are NaN.
    """
    daily = np.asarray(daily, float)
    if daily.ndim != 2:
        raise ValueError("daily must be a [site, day] matrix.")
    logs = np.log(np.maximum(daily, FLOOR))
    seen = np.isfinite(logs)
    use = np.ones(len(logs), bool)
    # Dropping a site can leave a day with too few, and the other way round.
    while use.any():
        day = seen[use].sum(axis=0) >= max(2, np.ceil(use.sum() / 2))
        enough = use & (seen[:, day].sum(axis=1) >= min_days)
        if (enough == use).all():
            break
        use = enough
    effect = np.full(len(logs), np.nan)
    days = np.zeros(len(logs), int)
    if use.sum() < 2:
        return effect, days
    y, w = logs[use][:, day], seen[use][:, day]
    y = np.where(w, y, 0.0)
    # Two-way least squares (site + day) by alternating the two means.
    site = np.zeros(len(y))
    for _ in range(500):
        level = ((y - site[:, None]) * w).sum(axis=0) / w.sum(axis=0)
        new = ((y - level) * w).sum(axis=1) / w.sum(axis=1)
        new -= new.mean()
        done = np.abs(new - site).max() < 1e-10
        site = new
        if done:
            break
    effect[use], days[use] = site, w.sum(axis=1)
    return effect, days


def _log_factor(prior: Prior, features: dict, vec=None) -> np.ndarray:
    # The factor is clipped at zero, where a logarithm has no slope.
    return np.log(np.maximum(prior.factor(features, vec), 0.05))


def _subset(features: dict, mask) -> dict:
    return {k: v[mask] for k, v in features.items()}


def _noise(gap: np.ndarray, jac: np.ndarray) -> float:
    """Site-to-site variation that no parameter explains, by the marginal
    likelihood of a linearised model with the level left free (REML)."""
    n = len(gap)
    # An orthonormal basis of the contrasts removes the free level.
    contrasts = np.linalg.svd(np.eye(n) - 1.0 / n)[0][:, :n - 1]
    y, J = contrasts.T @ gap, contrasts.T @ jac
    values, basis = np.linalg.eigh(PRIOR_SPREAD ** 2 * J @ J.T)
    power = (basis.T @ y) ** 2
    var = np.maximum(values, 0.0)[None, :] + _NOISE_GRID[:, None] ** 2
    score = (np.log(var) + power / var).sum(axis=1)
    return float(_NOISE_GRID[np.argmin(score)])


def refit(prior: Prior, features: dict, effect: np.ndarray) -> PriorParams:
    """The parameters that best explain ``effect``, pulled towards ``prior``'s.

    ``effect`` is the log ratio of each site to the others.  A parameter that
    is zero in ``prior``, or whose term has no data, keeps its value.
    """
    from scipy.optimize import least_squares

    effect = np.asarray(effect, float)
    vec0 = prior.params.vector()
    free = np.flatnonzero(vec0 > 0)

    def vector(z):
        vec = vec0.copy()
        vec[free] *= np.exp(z)
        return vec

    def gap(z):
        d = effect - _log_factor(prior, features, vector(z))
        return d - d.mean()

    zero, step = np.zeros(len(free)), 1e-3
    jac = -np.stack([(gap(zero + step * e) - gap(zero - step * e)) / (2 * step)
                     for e in np.eye(len(free))], axis=1)
    noise = _noise(gap(zero), jac)
    limit = np.log(MAX_FACTOR)
    fit = least_squares(lambda z: np.r_[gap(z) / noise, z / PRIOR_SPREAD], zero,
                        bounds=(-limit, limit))
    return PriorParams(*vector(fit.x))


def check_refit(prior: Prior, features: dict, effect: np.ndarray,
                progress=None) -> dict:
    """Refit, and test it by leaving out one site at a time.

    Every site is predicted from a fit to the other sites, and once more with
    ``prior``'s own parameters.  The refit is ``accepted`` when it is closer
    by more than chance would give: the mean gain in squared error has to
    exceed ``MIN_GAIN_SE`` standard errors.  ``error_before`` and ``error_after`` are the
    typical held-out errors as a fraction (0.2 = 20 %).
    """
    effect = np.asarray(effect, float)
    n = len(effect)
    if n < MIN_SITES or not np.isfinite(effect).all():
        raise ValueError(f"A refit needs at least {MIN_SITES} sites with a "
                         "known effect.")

    def miss(vec, i, others):
        d = effect - _log_factor(prior, features, vec)
        return d[i] - d[others].mean()

    old, new = np.empty(n), np.empty(n)
    vec0 = prior.params.vector()
    for i in range(n):
        others = np.arange(n) != i
        fitted = refit(prior, _subset(features, others), effect[others])
        old[i], new[i] = miss(vec0, i, others), miss(fitted.vector(), i, others)
        if progress is not None:
            progress(i + 1, n)
    gain = old ** 2 - new ** 2
    accepted = gain.mean() > MIN_GAIN_SE * gain.std(ddof=1) / np.sqrt(n)

    def typical(misses):
        return float(np.expm1(np.sqrt(np.mean(misses ** 2))))

    params = refit(prior, features, effect)
    return {
        "params": params, "accepted": bool(accepted), "sites": n,
        "error_before": typical(old), "error_after": typical(new),
        "misses_before": old, "misses_after": new,
        "factors": {name: (float(b / a) if a else 1.0) for name, a, b in
                    zip(PARAM_NAMES, vec0, params.vector())},
    }
