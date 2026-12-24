"""Refitting the prior to sensor data, on a synthetic city with known answers."""
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from aqlora import prior as P
from aqlora import refit as R

TRUE = P.PriorParams(a_road=0.45, a_ind=0.35, a_dens=0.05, a_elev=0.4,
                     l_road=900.0)


def city(n, seed=0):
    """The published prior on a small city and the features of ``n`` sites."""
    rng = np.random.default_rng(3)
    layers = P.Layers(
        roads=[LineString([(0, 2000), (4000, 2000)])],
        industrial=[box(3000, 500, 3400, 900)],
        foliage=[Point(500, 3500).buffer(200)],
        building_xy=rng.normal((2000, 2000), 600, size=(800, 2)))

    def raw(x, y):
        return P.raw_features(x, y, layers, elevation=400 + 60 * np.sin(x / 500),
                              slope=np.abs(y - 2000) / 200)

    gx, gy = (a.ravel() for a in np.meshgrid(np.arange(0, 4001, 100.0),
                                             np.arange(0, 4001, 100.0)))
    grid = raw(gx, gy)
    prior = P.fit_prior(grid)
    sites = np.random.default_rng(seed).uniform(0, 4000, (2, n))
    return prior, prior.normalise(raw(*sites)), prior.normalise(grid)


def pattern(prior, features, params):
    return np.log(prior.factor(features, params.vector()))


def test_enough_sensors_recover_the_true_pattern():
    prior, sites, grid = city(80)
    noise = np.random.default_rng(1).normal(0, 0.03, 80)
    out = R.check_refit(prior, sites, pattern(prior, sites, TRUE) + noise)
    assert out["accepted"] and out["error_after"] < 0.5 * out["error_before"]
    for name in ("a_road", "a_dens", "a_elev"):
        old, new, true = (getattr(p, name) for p in
                          (prior.params, out["params"], TRUE))
        assert abs(new - true) < 0.5 * abs(old - true), name
    truth = pattern(prior, grid, TRUE)
    assert (np.std(truth - pattern(prior, grid, out["params"]))
            < 0.4 * np.std(truth - pattern(prior, grid, prior.params)))


def test_a_few_noisy_sensors_hardly_move_the_published_values():
    prior, sites, _ = city(10)
    noise = np.random.default_rng(1).normal(0, 0.2, 10)
    params = R.refit(prior, sites, pattern(prior, sites, prior.params) + noise)
    ratio = params.vector() / prior.params.vector()
    assert np.abs(np.log(ratio)).max() < 0.35


def test_nothing_to_learn_is_seldom_accepted():
    wrong = 0
    for seed in range(20):
        prior, sites, _ = city(15, seed)
        noise = np.random.default_rng(100 + seed).normal(0, 0.15, 15)
        wrong += R.check_refit(
            prior, sites, pattern(prior, sites, prior.params) + noise)["accepted"]
    assert wrong <= 3       # about one is expected


def test_switched_off_and_missing_terms_stay_as_they_are():
    prior, sites, _ = city(20)
    off = P.Prior(P.PriorParams(a_ind=0.0), prior.norms, prior.fill, ("foliage",))
    sites["d_fol"] = np.full(20, np.inf)
    params = R.refit(off, sites, pattern(prior, sites, TRUE))
    assert params.a_ind == 0.0
    assert params.a_fol == pytest.approx(off.params.a_fol)
    assert params.l_ind == pytest.approx(off.params.l_ind)


def test_too_few_sites_are_refused():
    prior, sites, _ = city(5)
    with pytest.raises(ValueError, match="at least 8 sites"):
        R.check_refit(prior, sites, np.zeros(5))


def test_site_effects_ignore_weather_and_missing_days():
    rng = np.random.default_rng(5)
    effect = np.array([0.4, 0.1, 0.0, -0.1, -0.4])
    weather = np.exp(rng.normal(3, 0.6, 60))
    daily = np.exp(effect)[:, None] * weather
    # The dirtiest site only reports in the cleanest half of the days.
    daily[0, weather > np.median(weather)] = np.nan
    daily[3, 20:30] = np.nan
    got, days = R.site_effects(daily)
    np.testing.assert_allclose(got - got.mean(), effect, atol=1e-6)
    assert days.tolist() == [30, 60, 60, 50, 60]


def test_site_effects_leave_out_what_cannot_be_compared():
    daily = np.full((5, 40), 20.0)
    daily[1, 10:] = np.nan                    # ten days only
    daily[2, :20] = np.nan
    got, days = R.site_effects(daily)
    assert np.isnan(got[1]) and days[1] == 0
    assert np.isfinite(got[[0, 2, 3, 4]]).all() and days[2] == 20
    alone = np.full((3, 40), np.nan)
    alone[0] = 20.0
    assert np.isnan(R.site_effects(alone)[0]).all()
    # zeros after a correction are not infinitely clean
    zeros = np.full((4, 20), 5.0)
    zeros[0] = 0.0
    assert np.isfinite(R.site_effects(zeros)[0]).all()
