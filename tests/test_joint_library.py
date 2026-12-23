"""The joint optimizer used as a library: arrays, site roles, locked sites."""
import numpy as np
import pytest

from aqlora import joint

N = 30


def city(seed=0, **kwargs):
    """Sites in a 4 km square with a simple log-distance link budget."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 4000, (2, N))
    d = np.hypot(x[:, None] - x, y[:, None] - y)
    rssi = -60 - 35 * np.log10(np.maximum(d, 10) / 10)
    args = dict(node_ids=range(N), lat=42 + y / 111_000, lon=21 + x / 82_000,
                pm=rng.uniform(20, 40, N), mean_rssi=rssi,
                hotspot_prob=rng.uniform(0, 1, N))
    args.update(kwargs)
    return joint.build_joint_data(**args)


def mask(*idx):
    out = np.zeros(N, bool)
    out[list(idx)] = True
    return out


def search(data, m=6, k=3, **kwargs):
    ctx = joint.make_context(data)
    return ctx, joint.optimize(ctx, m, k, pop=40, gens=15, **kwargs)


def test_every_plan_on_the_front_respects_roles_and_locks():
    s_ok, g_ok = mask(*range(0, 24)), mask(*range(18, 30))
    data = city(sensor_ok=s_ok, gateway_ok=g_ok,
                locked_sensors=mask(2, 20), locked_gateways=mask(19))
    _, res = search(data)
    S, G = res["X"][:, :N], res["X"][:, N:]
    assert (S.sum(axis=1) == 6).all() and (G.sum(axis=1) == 3).all()
    assert not (S & G).any()
    assert not S[:, ~s_ok].any() and not G[:, ~g_ok].any()
    assert S[:, [2, 20]].all() and G[:, 19].all()


def test_scarce_gateway_sites_are_kept_free_of_sensors():
    """Three sites can host the three gateways; sensors may use them too."""
    ctx, res = search(city(gateway_ok=mask(4, 5, 6)))
    assert set(joint.ids_of(ctx, res["G"])) == {"4", "5", "6"}
    table = joint.run_baselines(ctx, res["S"], res["G"], 6, 3)
    assert (table["Sensors"] == 6).all() and (table["Gateways"] == 3).all()


def test_every_site_used_exactly_once():
    ctx, res = search(city(sensor_ok=mask(*range(0, 8)),
                           gateway_ok=mask(*range(5, 10))), m=6, k=4)
    assert res["S"].sum() == 6 and res["G"].sum() == 4
    assert not (res["S"] & res["G"]).any()


def test_a_locked_site_counts_as_able_to_host_its_role():
    data = city(sensor_ok=~mask(7), locked_sensors=mask(7))
    _, res = search(data)
    assert res["S"][7]


def test_colocation_with_locks():
    data = city(locked_sensors=mask(3), locked_gateways=mask(3))
    _, res = search(data, allow_colocation=True)
    assert res["S"][3] and res["G"][3]
    with pytest.raises(ValueError, match="allow_colocation"):
        search(data)


@pytest.mark.parametrize("kwargs, m, k, message", [
    (dict(locked_sensors=mask(1, 2, 3)), 2, 2, "3 sensor sites are locked"),
    (dict(gateway_ok=mask(1, 2)), 4, 3, "only 2 sites can host one"),
    (dict(sensor_ok=mask(1, 2, 3, 4), gateway_ok=mask(3, 4)), 3, 2,
     "5 separate sites"),
    ({}, 0, 2, "At least one sensor"),
])
def test_impossible_budgets_are_explained(kwargs, m, k, message):
    with pytest.raises(ValueError, match=message):
        search(city(**kwargs), m=m, k=k)


def test_a_gateway_only_mast_does_not_change_the_sensor_objectives():
    """A far, clean hilltop mast must not act as a place to monitor."""
    base = city()
    keep = mask(*range(N - 1))
    lat, lon, pm = base["LAT"].copy(), base["LON"].copy(), base["PM"].copy()
    lat[-1], lon[-1], pm[-1] = 43.0, 22.0, 1.0
    prob = np.linspace(0, 1, N)

    def build(sel, **kw):
        return joint.make_context(joint.build_joint_data(
            np.arange(N)[sel], lat[sel], lon[sel], pm[sel],
            mean_rssi=base["MEAN_RSSI"][np.ix_(sel, sel)],
            hotspot_prob=prob[sel], **kw))

    with_mast = build(np.ones(N, bool), sensor_ok=keep)
    without = build(keep)
    S, G = mask(1, 5, 9), mask(12, 14)
    a = joint.describe(with_mast, S, G)
    b = joint.describe(without, S[keep], G[keep])
    for key in ("Repr. error", "Max dist to nearest sensor (m)", "Avg SF",
                "Priority-wtd coverage (% of ideal)", "Hotspot sensors (#)"):
        assert a[key] == pytest.approx(b[key]), key


def test_matrices_are_sensor_by_gateway():
    rssi = np.full((N, N), -200.0)
    rssi[0, 1] = -60.0                      # sensor at 0 heard by gateway at 1
    ctx = joint.make_context(city(mean_rssi=rssi))
    covered = "Covered sensors (%)"
    assert joint.describe(ctx, mask(0), mask(1))[covered] == 100
    assert joint.describe(ctx, mask(1), mask(0))[covered] == 0


def test_nan_rssi_means_no_link():
    rssi = np.full((N, N), np.nan)
    ctx = joint.make_context(city(mean_rssi=rssi))
    row = joint.describe(ctx, mask(0, 1), mask(2))
    assert row["Covered sensors (%)"] == 0
    assert row["Avg SF"] == ctx["sf_penalty"]


def test_sensitivities_can_be_replaced_and_survive_a_sweep():
    better = [s - 6 for s in joint.SENS.values()]
    data = city()
    a = joint.make_context(data, delta=-6.0, sens=better)
    b = joint.make_context(data, delta=0.0)
    np.testing.assert_allclose(a["R"], b["R"], atol=1e-6)
    np.testing.assert_array_equal(joint.with_offset(a, 3.0)["R"],
                                  joint.make_context(data, 3.0, sens=better)["R"])
    with pytest.raises(ValueError, match="fall"):
        joint.make_context(data, sens=[-120] * 6)
    with pytest.raises(ValueError):
        joint.make_context(data, sens=[-123, -126])


def test_offset_change_keeps_the_shadowing_and_penalty():
    ctx = joint.make_context(city(), shadowing_sigma_db=4.0, sf_penalty=15.0)
    moved = joint.with_offset(ctx, -5.0)
    assert moved["shadowing_sigma_db"] == 4.0 and moved["sf_penalty"] == 15.0


def test_progress_reports_and_can_cancel():
    seen = []
    search(city(), progress=lambda gen, gens: seen.append((gen, gens)))
    assert [g for g, _ in seen] == list(range(1, 16))
    assert {t for _, t in seen} == {15}

    class Cancelled(Exception):
        pass

    def cancel(gen, gens):
        if gen == 3:
            raise Cancelled

    with pytest.raises(Cancelled):
        search(city(), progress=cancel)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        city(node_ids=[0] * N)
    with pytest.raises(ValueError, match="Link data missing"):
        city(mean_rssi=None)
    with pytest.raises(ValueError, match="finite"):
        city(pm=np.full(N, np.nan))
    with pytest.raises(ValueError, match="boolean"):
        city(sensor_ok=np.arange(N))
