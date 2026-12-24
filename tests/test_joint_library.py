"""The joint optimizer used as a library: arrays, site roles, locked sites."""
import itertools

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


# --------------------------------------------------- gateways with signal to spare
def weakest(ctx, S, G, rows=None):
    level = ctx["MEAN_RSSI"][np.ix_(np.flatnonzero(S), np.flatnonzero(G))].max(axis=1)
    return level[rows].min() if rows is not None else level.min()


def objectives(ctx, S, G):
    return joint.evaluate_batch(ctx, S[None, :], G[None, :])[0][0]


def test_stronger_gateways_are_the_best_there_are():
    """Against every possible pair of gateways, under the same rules."""
    gained = []
    for seed in range(8):
        ctx = joint.make_context(city(seed), delta=28)     # most sensors connect
        S, G = joint.random_plan(joint.search_space(ctx, 8, 2),
                                 np.random.default_rng(seed))
        before = objectives(ctx, S, G)
        s = np.flatnonzero(S)
        on = ctx["ROK_NP"][np.ix_(s, np.flatnonzero(G))].any(axis=1)
        assert on.sum() >= 5
        options = []
        for pair in itertools.combinations(np.flatnonzero(~S), 2):
            g = mask(*pair)
            sf = objectives(ctx, S, g)[2]
            if (ctx["ROK_NP"][np.ix_(s, pair)].any(axis=1)[on].all()
                    and sf <= before[2] + 1e-6):
                options.append((weakest(ctx, S, g, on), -sf))
        got = joint.strengthen_gateways(ctx, S, G)
        level, sf = max(options)
        assert weakest(ctx, S, got, on) == level
        assert objectives(ctx, S, got)[2] == pytest.approx(-sf, abs=1e-5)
        gained.append(level - weakest(ctx, S, G, on))
    assert min(gained) >= 0 and np.median(gained) > 2


@pytest.mark.parametrize("allow", [False, True])
def test_stronger_gateways_cost_nothing_and_respect_the_rules(allow):
    data = city(gateway_ok=mask(*range(8, 30)), locked_gateways=mask(9))
    for seed in range(5):
        ctx, res = search(data, seed=seed, allow_colocation=allow)
        S, G = res["S"], res["G"]
        got = joint.strengthen_gateways(ctx, S, G, allow)
        assert got.sum() == G.sum() and got[9] and not got[:8].any()
        assert allow or not (S & got).any()
        old, new = objectives(ctx, S, G), objectives(ctx, S, got)
        assert (new <= old + 1e-5).all() and new[1] == old[1]
        if not allow:
            assert weakest(ctx, S, got) >= weakest(ctx, S, G)
        again = joint.strengthen_gateways(ctx, S, got, allow)
        assert (joint.evaluate_batch(ctx, S[None], again[None])[0][0]
                == pytest.approx(new, abs=1e-5))


def test_a_sensor_out_of_reach_does_not_hold_the_others_back():
    data = city()
    data["MEAN_RSSI"][3, :] = np.nan
    ctx = joint.make_context(data, delta=25)
    S, G = mask(3, 5, 7, 11, 13), mask(0, 1)
    others = np.array([False, True, True, True, True])
    on = ctx["ROK_NP"][np.ix_(np.flatnonzero(S), [0, 1])].any(axis=1)
    assert (on == others).all()
    got = joint.strengthen_gateways(ctx, S, G)
    assert weakest(ctx, S, got, others) > weakest(ctx, S, G, others)

    data["MEAN_RSSI"][:] = np.nan
    ctx = joint.make_context(data)
    assert (joint.strengthen_gateways(ctx, S, G) == G).all()


def test_stronger_gateways_need_signal_levels():
    rel = np.ones((N, N))
    ctx = joint.make_context(city(mean_rssi=None, reliability=rel, mean_sf=7 * rel))
    with pytest.raises(ValueError, match="mean-RSSI"):
        joint.strengthen_gateways(ctx, mask(1, 2), mask(3))


# ---------------------------------------------------------------- measured links
def measured(**levels):
    """A matrix with a few measured links, e.g. ``s2g5=-120``."""
    out = np.full((N, N), np.nan)
    for name, level in levels.items():
        s, g = name[1:].split("g")
        out[int(s), int(g)] = level
    return out


def test_a_measured_link_needs_no_safety_margin():
    data = city(measured_rssi=measured(s2g5=-120.0, s3g5=-135.0))
    plain, ctx = joint.make_context(city(), -60), joint.make_context(data, -60)
    # 17 dB above the SF12 limit is plenty for a known link, 2 dB is not
    assert ctx["R"][2, 5] > 0.999 and ctx["ROK_NP"][2, 5]
    assert not ctx["ROK_NP"][3, 5] and 0.5 < ctx["R"][3, 5] < 0.9
    others = np.ones((N, N), bool)
    others[2, 5] = others[3, 5] = False
    assert (ctx["R"] == plain["R"])[others].all()
    assert (ctx["FEFF_NP"] == plain["FEFF_NP"])[others].all()
    # and it survives a change of the radio-model offset
    assert joint.with_offset(ctx, -90)["R"][2, 5] == ctx["R"][2, 5]


def test_spare_signal_agrees_with_what_counts_as_reliable():
    data = city(measured_rssi=measured(s2g5=-120.0, s3g5=-135.0, s4g6=-127.0))
    ctx = joint.make_context(data, -25)
    off = ~np.eye(N, dtype=bool)
    assert ((joint.link_spare_db(ctx) > 0) == ctx["ROK_NP"])[off].all()
    assert 0 < ctx["ROK_NP"][off].mean() < 1


def test_gateways_are_strengthened_by_spare_signal_not_level():
    """A measured link can be weaker than a predicted one and still safer."""
    rssi = np.full((N, N), np.nan)
    rssi[0, [1, 2]] = -113.0, -108.0
    known = np.full((N, N), np.nan)
    known[0, 1] = -113.0
    S, G = mask(0), mask(2)
    ctx = joint.make_context(city(mean_rssi=rssi, measured_rssi=known), sf_penalty=13)
    assert joint.link_spare_db(ctx)[0, 1] > joint.link_spare_db(ctx)[0, 2] > 0
    got = joint.strengthen_gateways(ctx, S, G)
    ctx_plain = joint.make_context(city(mean_rssi=rssi))
    assert joint.strengthen_gateways(ctx_plain, S, G)[2]
    assert got[1] and got.sum() == 1


def test_measured_links_are_checked():
    with pytest.raises(ValueError, match="needs mean_rssi"):
        rel = np.ones((N, N))
        city(mean_rssi=None, reliability=rel, mean_sf=7 * rel, measured_rssi=rel)
    with pytest.raises(ValueError, match="must be > 0"):
        city(measured_rssi=measured(), measured_sigma_db=0)
