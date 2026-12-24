"""The exposure prior on a small synthetic city, with no files involved."""
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from aqlora import prior as P


@pytest.fixture
def city():
    rng = np.random.default_rng(3)
    layers = P.Layers(
        roads=[LineString([(0, 2000), (4000, 2000)])],
        industrial=[box(3000, 500, 3400, 900)],
        foliage=[Point(500, 3500).buffer(200)],
        building_xy=rng.normal((2000, 2000), 600, size=(800, 2)))
    gx, gy = (a.ravel() for a in np.meshgrid(np.arange(0, 4001, 100.0),
                                             np.arange(0, 4001, 100.0)))
    sx, sy = rng.uniform(0, 4000, (2, 40))

    def raw(x, y, lay=layers, elevation=True):
        return P.raw_features(
            x, y, lay, elevation=400 + 0.1 * y if elevation else None,
            slope=np.abs(x - 2000) / 200)

    return dict(layers=layers, raw=raw, grid=(gx, gy), sites=(sx, sy))


def test_factor_is_one_plus_the_six_signed_terms(city):
    prior = P.fit_prior(city["raw"](*city["grid"]))
    f = prior.normalise(city["raw"](*city["sites"]))
    t = prior.terms(f)
    assert tuple(t) == P.TERM_NAMES
    assert all((t[k] >= 0).all() for k in ("road", "industrial", "density"))
    assert all((t[k] <= 0).all() for k in ("elevation", "slope", "foliage"))
    np.testing.assert_allclose(prior.factor(f), 1 + sum(t.values()))
    assert prior.missing == () and prior.warnings == []


def test_distance_terms_have_the_documented_size(city):
    prior = P.fit_prior(city["raw"](*city["grid"]))
    f = prior.normalise(city["raw"](np.array([100.0, 100.0]),
                                    np.array([2000.0, 2500.0])))
    np.testing.assert_allclose(prior.terms(f)["road"],
                               [0.21, 0.21 * np.exp(-1)])


def test_missing_layers_give_a_zero_term_and_a_warning(city):
    lay = P.Layers(roads=city["layers"].roads,
                   building_xy=city["layers"].building_xy)
    prior = P.fit_prior(city["raw"](*city["grid"], lay, elevation=False))
    f = prior.normalise(city["raw"](*city["sites"], lay, elevation=False))
    t = prior.terms(f)
    assert set(prior.missing) == {"industrial", "foliage", "elevation"}
    assert len(prior.warnings) == 3
    for name in prior.missing:
        assert not t[name].any()
    assert np.isfinite(prior.factor(f)).all()
    assert np.isfinite(P.robustness(prior, f, n_draws=20)["hot_prob"]).all()


def test_no_buildings_is_reported_as_missing_density(city):
    lay = P.Layers(roads=city["layers"].roads)
    assert "density" in P.fit_prior(city["raw"](*city["grid"], lay)).missing


def test_isolated_raster_gap_takes_the_area_median(city):
    raw = city["raw"](*city["grid"])
    raw["elev"][7] = np.nan
    prior = P.fit_prior(raw)
    assert prior.normalise(raw)["elev"][7] == prior.fill["elev"]
    assert "elevation" not in prior.missing


def test_values_are_an_index_until_a_station_is_given(city):
    prior = P.fit_prior(city["raw"](*city["grid"]))
    f = prior.normalise(city["raw"](*city["sites"]))
    station = prior.normalise(city["raw"](np.array([2000.0]),
                                          np.array([2100.0])))
    values, unit = P.levels(prior, f)
    assert unit == P.UNIT_INDEX
    np.testing.assert_array_equal(values, prior.factor(f))

    values, unit = P.levels(prior, f, station, 35.0)
    assert unit == P.UNIT_UGM3
    at_station, _ = P.levels(prior, station, station, 35.0)
    np.testing.assert_allclose(at_station, 35.0)

    with pytest.raises(ValueError, match="or neither"):
        P.levels(prior, f, station_mean=35.0)
    with pytest.raises(ValueError, match="or neither"):
        P.robustness(prior, f, station=station)


def test_a_station_rescales_levels_but_not_hotspot_probability(city):
    prior = P.fit_prior(city["raw"](*city["grid"]))
    f = prior.normalise(city["raw"](*city["sites"]))
    station = prior.normalise(city["raw"](np.array([2000.0]),
                                          np.array([2100.0])))
    a = P.robustness(prior, f, n_draws=200)
    b = P.robustness(prior, f, station=station, station_mean=35.0, n_draws=200)
    np.testing.assert_array_equal(a["hot_prob"], b["hot_prob"])
    assert b["pm0"].mean() > 10 * a["pm0"].mean()
    # The top quartile holds a quarter of the sites in every draw.
    assert a["hot_prob"].sum() == pytest.approx(10)


def test_progress_reports_and_can_cancel(city):
    prior = P.fit_prior(city["raw"](*city["grid"]))
    f = prior.normalise(city["raw"](*city["sites"]))
    seen = []
    P.robustness(prior, f, n_draws=120,
                 progress=lambda done, total: seen.append((done, total)))
    assert seen == [(50, 120), (100, 120), (120, 120)]

    class Cancelled(Exception):
        pass

    def cancel(done, total):
        raise Cancelled

    with pytest.raises(Cancelled):
        P.robustness(prior, f, progress=cancel)


@pytest.mark.parametrize("bad", [dict(a_ind=-0.1), dict(l_road=0.0),
                                 dict(a_road=float("nan"))])
def test_impossible_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        P.PriorParams(**bad)
