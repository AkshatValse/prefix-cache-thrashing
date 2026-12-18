"""Fleet router (FLEET, paper_icml/fleet_2026-12-03/SPEC.md Sec. 1.3, 2, 8): each policy on a fake engine state, the aimed burst, the
escape condition at its boundaries, the router's own stream, the ``fleet`` config block and its validation, and the CLI's
``--fleet`` flag. The end-to-end runs against four mock servers are tests/test_fleet_router_e2e.py."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from agentload import cli
from agentload.config import FLEET_POLICIES, config_from_dict, load_config
from agentload.router import ROUTERS, Engine, Router, make_router
from agentload.workload import ORIGIN_CODE, S_ROUTE, SessionPlan, build_open_plan, make_rng

BASE = {
    "research_question": "fleet router test",
    "server": {"base_url": "http://127.0.0.1:1", "model": "mock"},
    "workload": {"prompt_mode": "tokens", "initial_context_tokens": 100, "new_prompt_tokens": 30, "decode_tokens": 6,
                 "mean_turns": 3, "max_turns": 6, "tool_time_mean_s": 0.1},
    "arrivals": {"kind": "constant", "rate": 2.0, "burst": {"n": 20, "t_s": 5.0, "width_s": 1.0}},
    "run": {"duration_s": 30.0, "seed": 3},
    "meta": {"hardware": "test", "engine_label": "mock-test"},
}


def fleet(n=4, policy="sticky_weighted", gate="none", caps=None, rates=None, weights=None, aimed=None, **router):
    servers = []
    for i in range(n):
        s = {"name": f"e{i}", "base_url": f"http://127.0.0.1:{30001 + i}"}
        if weights is not None:
            s["weight"] = weights[i]
        if rates is not None:
            s["all_miss_tokens_per_s"] = rates[i]
        if caps is not None:
            s["n_cap"] = caps[i]
        servers.append(s)
    return {"servers": servers, "router": {"policy": policy, **router}, "aimed_burst": aimed, "gate": gate}


def raw_with(fl, **sections):
    raw = copy.deepcopy(BASE)
    raw["fleet"] = fl
    for k, v in sections.items():
        raw[k] = {**raw.get(k, {}), **v} if isinstance(v, dict) else v
    return raw


def sp(idx, origin="base"):
    return SessionPlan(sid=idx, origin=origin, idx=idx, arrival_s=float(idx), n_turns=3, tool_times_s=(0.1, 0.1))


def engines(n=4, weights=None, rates=None):
    return [Engine(index=i, name=f"e{i}", weight=(weights[i] if weights else 1.0),
                   all_miss_tokens_per_s=(rates[i] if rates else None)) for i in range(n)]


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- policies
def test_registry_lists_exactly_the_configured_policies():
    assert set(ROUTERS) == set(FLEET_POLICIES)
    for p in FLEET_POLICIES:
        assert isinstance(make_router(p, engines(), 0), Router)
    with pytest.raises(ValueError):
        make_router("failover", engines(), 0)


def test_sticky_weighted_draw_is_the_route_stream_rule_and_order_free():
    w = [1.0, 3.0, 2.0, 2.0]
    r = make_router("sticky_weighted", engines(weights=w), seed=11)
    cum = [1 / 8, 4 / 8, 6 / 8, 1.0]
    homes = {}
    for idx in range(500):
        for origin in ("base", "burst"):
            v = make_rng(11, S_ROUTE, ORIGIN_CODE[origin], idx).random()
            want = next(i for i, c in enumerate(cum) if v < c)
            homes[(origin, idx)] = r.admit(sp(idx, origin))
            assert homes[(origin, idx)] == want
    r2 = make_router("sticky_weighted", engines(weights=w), seed=11)     # reverse call order: same homes
    for idx in reversed(range(500)):
        assert r2.admit(sp(idx)) == homes[("base", idx)]


def test_sticky_weighted_shares_follow_the_weights():
    w = [1.0, 3.0, 2.0, 2.0]
    r = make_router("sticky_weighted", engines(weights=w), seed=0)
    n = 40000
    counts = [0] * 4
    for idx in range(n):
        counts[r.admit(sp(idx))] += 1
    for i in range(4):
        p = w[i] / sum(w)
        assert abs(counts[i] / n - p) < 4 * (p * (1 - p) / n) ** 0.5 + 1e-3


def test_sticky_weighted_and_controls_never_move():
    for p in ("sticky_weighted", "round_robin", "least_outstanding"):
        es = engines(rates=[100.0] * 4)
        r = make_router(p, es, 0, )
        es[0].outstanding_tokens = 10 ** 9
        assert r.before_turn(sp(1), 0, 2) == 0


def test_round_robin_counts_admission_calls_and_skips_aimed_burst_sessions():
    r = make_router("round_robin", engines(4), 0, aimed=2)
    got = [r.admit(sp(i)) for i in range(6)]
    assert got == [0, 1, 2, 3, 0, 1]
    assert r.admit(sp(0, "burst")) == 2 and r.admit(sp(1, "burst")) == 2
    assert r.admit(sp(6)) == 2                    # the counter did not advance on the aimed sessions
    assert r.n_admit_calls == 7


def test_least_outstanding_picks_fewest_inflight_lowest_index_on_ties():
    es = engines(4)
    r = make_router("least_outstanding", es, 0)
    assert r.admit(sp(0)) == 0
    es[0].inflight, es[1].inflight, es[2].inflight, es[3].inflight = 3, 1, 1, 2
    assert r.admit(sp(1)) == 1
    es[1].inflight = 5
    assert r.admit(sp(2)) == 2


def test_aimed_burst_homes_every_burst_session_on_the_target_and_leaves_base_sessions_alone():
    w = [1.0, 1.0, 1.0, 1.0]
    plain = make_router("sticky_weighted", engines(weights=w), 5)
    aimed = make_router("sticky_weighted", engines(weights=w), 5, aimed=3)
    for idx in range(200):
        assert aimed.admit(sp(idx, "burst")) == 3
        assert aimed.admit(sp(idx, "base")) == plain.admit(sp(idx, "base"))


# ---------------------------------------------------------------- sticky_escape on a fake state
def _escape(rates=(100.0, 100.0, 100.0, 100.0), rel=2.0, gap=30.0):
    es = engines(4, rates=list(rates))
    return es, make_router("sticky_escape", es, 0, rel_factor=rel, abs_gap_s=gap)


def test_expected_wait_is_outstanding_tokens_over_the_all_miss_rate():
    es, r = _escape(rates=(100.0, 50.0, 200.0, 1000.0))
    es[1].outstanding_tokens = 5000
    assert r.expected_wait(1) == 100.0
    assert r.expected_wait(0) == 0.0
    r2 = make_router("sticky_weighted", engines(2), 0)
    assert r2.expected_wait(0) != r2.expected_wait(0)        # NaN without a rate


@pytest.mark.parametrize("home_tok,best_tok,moves", [
    (10000, 0, True),         # 100 s vs 0 s
    (2000, 0, False),         # 20 s vs 0: gap 20 < 30
    (3000, 0, True),          # gap exactly 30 s: >= holds
    (12000, 6000, False),     # 120 = 2 * 60: rel needs strict >
    (12100, 6000, True),      # 121 > 120 and gap 61
    (9000, 6000, False),
])
def test_escape_condition_at_its_boundaries(home_tok, best_tok, moves):
    es, r = _escape()
    es[0].outstanding_tokens = home_tok
    for e in es[1:]:
        e.outstanding_tokens = best_tok + 1000
    es[2].outstanding_tokens = best_tok
    got = r.before_turn(sp(0), 0, 2)
    assert got == (2 if moves else 0)


def test_escape_goes_to_the_least_wait_lowest_index_and_respects_eligible():
    es, r = _escape(gap=0.0)
    es[0].outstanding_tokens = 50000
    es[1].outstanding_tokens = 100
    es[2].outstanding_tokens = 0
    es[3].outstanding_tokens = 0
    assert r.before_turn(sp(0), 0, 2) == 2                   # tie 2 / 3: lowest index
    assert r.before_turn(sp(0), 0, 2, eligible=[0, 1, 3]) == 3
    assert r.before_turn(sp(0), 0, 2, eligible=[0]) == 0      # no other engine admits: stay
    es[0].outstanding_tokens = 0
    assert r.before_turn(sp(0), 0, 2) == 0                   # home is (one of) the best: stay


def test_escape_with_unequal_rates_compares_seconds_not_tokens():
    es, r = _escape(rates=(1000.0, 10.0, 100.0, 100.0), gap=1.0)
    es[0].outstanding_tokens = 20000     # 20 s
    es[1].outstanding_tokens = 100       # 10 s
    es[2].outstanding_tokens = 900       # 9 s
    es[3].outstanding_tokens = 2000      # 20 s
    assert r.before_turn(sp(0), 0, 2) == 2


def test_escape_decisions_on_a_fake_clock_follow_the_state_at_each_call():
    """A fake clock drives a sequence of states; the decision at each tick is a function of that tick's state only."""
    clock = FakeClock()
    es, r = _escape(gap=5.0)
    load = {0.0: (0, 0, 0, 0), 1.0: (5000, 0, 0, 0), 2.0: (5000, 4000, 4000, 4000), 3.0: (9000, 4000, 4000, 4000)}
    got = {}
    for t, toks in load.items():
        clock.t = t
        for e, k in zip(es, toks):
            e.outstanding_tokens = k
        got[clock()] = r.before_turn(sp(0), 0, 2)
    assert got == {0.0: 0, 1.0: 1, 2.0: 0, 3.0: 1}


# ---------------------------------------------------------------- config
def test_fleet_absent_or_null_is_the_single_server_config():
    raw = copy.deepcopy(BASE)
    assert config_from_dict(raw).fleet is None
    raw["fleet"] = None
    assert config_from_dict(raw).fleet is None


def test_fleet_block_builds_with_defaults():
    cfg = config_from_dict(raw_with(fleet()))
    fl = cfg.fleet
    assert [s.name for s in fl.servers] == ["e0", "e1", "e2", "e3"]
    assert fl.router.policy == "sticky_weighted" and fl.router.rel_factor == 2.0 and fl.router.abs_gap_s == 30.0
    assert fl.gate == "none" and fl.aimed_burst is None and fl.servers[0].weight == 1.0


@pytest.mark.parametrize("mut,msg", [
    (lambda f, r: f["servers"].append(dict(f["servers"][0])), "unique"),
    (lambda f, r: f["servers"][1].update(base_url=f["servers"][0]["base_url"]), "unique"),
    (lambda f, r: f["servers"][0].update(name="bad name"), "name"),
    (lambda f, r: f["servers"][0].update(weight=0), "weight"),
    (lambda f, r: f["servers"][0].update(all_miss_tokens_per_s=-1), "all_miss"),
    (lambda f, r: f["router"].update(policy="random"), "policy"),
    (lambda f, r: f["router"].update(policy="sticky_escape"), "all_miss_tokens_per_s"),
    (lambda f, r: f["router"].update(rel_factor=3.0), "only apply"),
    (lambda f, r: f.update(aimed_burst="e9"), "aimed_burst"),
    (lambda f, r: (f.update(aimed_burst="e1"), r["arrivals"].update(burst=None)), "arrivals.burst"),
    (lambda f, r: f.update(gate="global"), "gate.n_cap"),
    (lambda f, r: r.update(gate={"n_cap": 5}), "gate=none"),
    (lambda f, r: f["servers"][0].update(n_cap=3), "gate=none"),
    (lambda f, r: f.update(gate="per_engine"), "n_cap on every server"),
    (lambda f, r: (f.update(gate="per_engine"), [s.update(n_cap=2) for s in f["servers"]], r.update(gate={"n_cap": 4})),
     "gate.n_cap must be null"),
    (lambda f, r: (f.update(gate="global"), r.update(gate={"n_cap": 4}), f["servers"][0].update(n_cap=2)), "must be null"),
    (lambda f, r: r.update(arrivals={"kind": "closed", "closed_n": 4}), "closed"),
    (lambda f, r: f.update(gate="mixed"), "fleet.gate"),
    (lambda f, r: f["servers"][0].update(color="red"), "unknown config key"),
    (lambda f, r: f.update(servers=[]), "servers"),
    (lambda f, r: (f["router"].update(policy="sticky_escape"), [s.update(all_miss_tokens_per_s=1000.0) for s in f["servers"]],
                   r["workload"].update(prompt_mode="text", allow_text_mode=True)), "prompt_mode=tokens"),
])
def test_fleet_validation_refuses(mut, msg):
    raw = raw_with(fleet())
    mut(raw["fleet"], raw)
    with pytest.raises((ValueError, KeyError), match=msg):
        config_from_dict(raw)


def test_fleet_valid_gate_shapes():
    config_from_dict(raw_with(fleet(gate="per_engine", caps=[2, 3, "x.json:n_cap", 4])))
    config_from_dict(raw_with(fleet(gate="global"), gate={"n_cap": 5}))
    config_from_dict(raw_with(fleet(gate="global"), gate={"n_cap": 5, "mode": "rescue", "t_on_s": 10.0,
                                                          "pause_at_turns": True}))
    config_from_dict(raw_with(fleet(policy="sticky_escape", rates=[1e4, 1e4, "c.json:k", 2e4], rel_factor=1.5,
                                    abs_gap_s=0.0, aimed="e1")))
    config_from_dict(raw_with(fleet(n=1)))


def test_fleet_file_flag_replaces_the_block_before_set_applies(tmp_path):
    cfg_p = tmp_path / "configs" / "c.yaml"
    cfg_p.parent.mkdir()
    cfg_p.write_text(yaml.safe_dump(BASE, sort_keys=False))
    fl_p = tmp_path / "fleet_run.yaml"
    fl_p.write_text("# written by the glue\n" + json.dumps(fleet(policy="round_robin")))
    cfg, raw = load_config(cfg_p, ["fleet.router.policy=least_outstanding"], fleet=fl_p)
    assert cfg.fleet.router.policy == "least_outstanding" and raw["fleet"]["servers"][0]["name"] == "e0"
    fl_p.write_text(yaml.safe_dump({"fleet": fleet(n=2)}))          # a wrapped block is unwrapped
    cfg2, _ = load_config(cfg_p, [], fleet=fl_p)
    assert len(cfg2.fleet.servers) == 2


def test_cli_plan_accepts_fleet_and_the_plan_does_not_change(tmp_path, capsys):
    cfg_p = tmp_path / "configs" / "c.yaml"
    cfg_p.parent.mkdir()
    cfg_p.write_text(yaml.safe_dump(BASE, sort_keys=False))
    fl_p = tmp_path / "fleet.yaml"
    fl_p.write_text(yaml.safe_dump(fleet(policy="sticky_escape", rates=[1e4] * 4, aimed="e2")))
    assert cli.main(["plan", "--config", str(cfg_p)]) == 0
    a = capsys.readouterr().out
    assert cli.main(["plan", "--config", str(cfg_p), "--fleet", str(fl_p)]) == 0
    b = capsys.readouterr().out
    assert a == b


def test_engine_flag_points_probe_and_canary_at_one_server(tmp_path):
    cfg = config_from_dict(raw_with(fleet()))
    c2 = cli._engine_cfg(cfg, "e2")
    assert c2.server.base_url == "http://127.0.0.1:30003" and cfg.server.base_url == "http://127.0.0.1:1"
    assert cli._engine_cfg(cfg, None) is cfg
    with pytest.raises(SystemExit):
        cli._engine_cfg(cfg, "e9")
    with pytest.raises(SystemExit):
        cli._engine_cfg(config_from_dict(copy.deepcopy(BASE)), "e0")


def test_routing_reads_no_plan_stream():
    """The plan is built before any routing and no router draw touches streams 0-8: routing every session (any policy) and
    building the plan again gives the same plan."""
    cfg = config_from_dict(raw_with(fleet(policy="sticky_escape", rates=[1e4] * 4, aimed="e1")))
    plan = build_open_plan(3, cfg.workload, cfg.arrivals, cfg.run.duration_s, 2.0, [])
    for p in FLEET_POLICIES:
        r = make_router(p, engines(rates=[1e4] * 4), 3, aimed=1)
        for s in plan:
            r.admit(s)
    again = build_open_plan(3, cfg.workload, cfg.arrivals, cfg.run.duration_s, 2.0, [])
    assert again == plan
