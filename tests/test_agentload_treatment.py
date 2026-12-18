"""Per-session treatment with a schedule (workload.treatment, exploratory P2): validation, the assignment stream, the schedule
lookup, the prefix property between the arms, planned counts, and end-to-end runs against the in-process mock server.

With the block unset the client, its files and its meta keys are those of the client before the option (the registered configs
depend on it); the tests of the last section pin that."""
import csv
import io
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml

from agentload.cli import main as cli_main
from agentload.client import PLAN_FIELDS, REQ_FIELDS, SESSION_FIELDS, TREATMENT_FIELDS, LoadGenerator, write_plan_csv
from agentload.config import TreatmentCfg, config_from_dict, load_config, treatment_p, treatment_schedule
from agentload.explore_spec import parse_runs
from agentload.mock_server import MockConfig
from agentload.workload import (ARM_CONTROL, ARM_TREATED, ORIGIN_CODE, S_ASSIGN, ContentGen, SessionPlan, assign_uniform,
                                build_open_plan, burst_times, make_closed_session, make_rng, poisson_times, session_spec,
                                session_spec_capped, treatment_plan_stats)
from conftest import REPO, make_raw, run_gen

FAST = dict(kv_capacity_tokens=10**7, slots=64, fixed_s=0.01, per_uncached_token_s=1e-6, per_completion_token_s=1e-4,
            log_requests=False)
# the planned experiment's arms: the standard law (mean 15) with cap 20 (control) and cap 40 (treated)
STD = {"mean_turns": 15.0, "max_turns": 20, "tool_time_mean_s": 5.0}


def _trt(schedule, max_turns=40, **kw):
    return {"max_turns": max_turns, "schedule": schedule, **kw}


def _cfg(schedule=None, max_turns=40, workload=None, **sections):
    """A 2000 s config of the standard law with cap 20; ``schedule`` adds the treatment block (treated cap ``max_turns``)."""
    wl = dict(STD, **(workload or {}))
    if schedule is not None:
        wl["treatment"] = _trt(schedule, max_turns)
    sections.setdefault("run", {"duration_s": 2000.0})
    return config_from_dict(make_raw(workload=wl, **sections))


def _plan(cfg, seed=0, rate=0.5, dur=2000.0):
    return build_open_plan(seed, cfg.workload, cfg.arrivals, dur, rate, [])


def _treated(plan):
    return {(p.origin, p.idx) for p in plan if p.arm == ARM_TREATED}


def load(out):
    d = out.out_dir
    rt = dict(float_precision="round_trip")                 # the logged uniforms and arrival times are compared exactly
    return (pd.read_csv(d / "requests.csv"), pd.read_csv(d / "sessions.csv", **rt), pd.read_csv(d / "plan.csv", **rt),
            json.loads((d / "meta.json").read_text()))


# ------------------------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("trt,exc,frag", [
    (_trt([[0, 0.5]], max_turns=0), ValueError, "max_turns"), (_trt([[0, 0.5]], max_turns=2.5), ValueError, "max_turns"),
    (_trt([[0, 0.5]], max_turns=True), ValueError, "max_turns"), (_trt([[0, 0.5]], max_turns="40"), ValueError, "max_turns"),
    (_trt([]), ValueError, "non-empty"), (_trt(None), ValueError, "non-empty"), (_trt("0,0.5"), ValueError, "non-empty"),
    (_trt([[1, 0.5]]), ValueError, "start at t_start_s = 0"),                       # the first step must start at 0
    (_trt([[0, 0.5], [0, 0.6]]), ValueError, "strictly increasing"), (_trt([[0, 0.5], [3, 0.6], [2, 0.7]]), ValueError,
                                                                      "strictly increasing"),
    (_trt([[0, -0.1]]), ValueError, r"p must be in \[0, 1\]"), (_trt([[0, 1.1]]), ValueError, r"p must be in \[0, 1\]"),
    (_trt([[0, float("nan")]]), ValueError, "two finite numbers"), (_trt([[0, float("inf")]]), ValueError, "two finite numbers"),
    (_trt([[0, True]]), ValueError, "two finite numbers"), (_trt([[0, "0.5"]]), ValueError, "two finite numbers"),
    (_trt([[0, 0.5, 1]]), ValueError, "two finite numbers"), (_trt([[0]]), ValueError, "two finite numbers"),
    (_trt([0, 0.5]), ValueError, "two finite numbers"),                              # a flat pair is not a list of steps
    (_trt([[0, 0.5], [8.0, 0.2]]), ValueError, "could never take effect"),           # a step at or after run.duration_s
    ([[0, 0.5]], ValueError, "must be a mapping"), ("on", ValueError, "must be a mapping"),
    ({"schedule": [[0, 0.5]]}, KeyError, "max_turns"), ({"max_turns": 40}, KeyError, "schedule"),
    (_trt([[0, 0.5]], bogus=1), KeyError, "bogus"), (_trt([[0, 0.5]], p=0.5), KeyError, "unknown"),
])
def test_treatment_validation(trt, exc, frag):
    with pytest.raises(exc, match=frag):
        config_from_dict(make_raw(workload={"treatment": trt}, run={"duration_s": 8.0}))


@pytest.mark.parametrize("kind_sections", [
    {"arrivals": {"kind": "constant", "rate": 2.0}}, {"arrivals": {"kind": "closed", "closed_n": 3}},
    {"arrivals": {"kind": "constant", "rate": 2.0, "burst": {"n": 5, "t_s": 1.0, "width_s": 1.0}}},
    {"arrivals": {"kind": "ramp", "ramp": [[0, 1.0], [5, 2.0]]}}, {"arrivals": {"kind": "batch", "rate": None, "batch": {"n": 3}}},
    {"arrivals": {"kind": "constant", "rate": 2.0}, "gate": {"n_cap": 4}},
    {"arrivals": {"kind": "constant", "rate": 2.0}, "workload": {"context_reset": {"first_s": 1.0, "period_s": 1.5, "pause_s": 0.3}}}])
def test_treatment_validates_with_every_arrival_kind_and_the_other_options(kind_sections):
    raw = make_raw(**kind_sections)
    raw["workload"]["treatment"] = _trt([[0, 0.25], [2, 1], [3, 0]], max_turns=9)
    tr = config_from_dict(raw).workload.treatment
    assert isinstance(tr, TreatmentCfg) and tr.max_turns == 9
    assert treatment_schedule(tr) == [(0.0, 0.25), (2.0, 1.0), (3.0, 0.0)]


def test_treatment_is_off_by_default_and_null_switches_it_off(tmp_path):
    assert config_from_dict(make_raw()).workload.treatment is None
    assert config_from_dict(make_raw(workload={"treatment": None})).workload.treatment is None
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(make_raw(workload={"treatment": _trt([[0, 0.5]])})))
    assert load_config(p)[0].workload.treatment.schedule == [[0, 0.5]]
    assert load_config(p, ["workload.treatment=null"])[0].workload.treatment is None
    # the override path: a block built from --set alone, and one step list replaced by another
    q = tmp_path / "plain.yaml"
    q.write_text(yaml.safe_dump(make_raw(run={"duration_s": 100.0})))
    cfg, raw = load_config(q, ["workload.treatment.max_turns=40", "workload.treatment.schedule=[[0, 0.3], [20, 0.5]]"])
    assert cfg.workload.treatment.max_turns == 40 and treatment_schedule(cfg.workload.treatment) == [(0.0, 0.3), (20.0, 0.5)]
    assert raw["workload"]["treatment"] == {"max_turns": 40, "schedule": [[0, 0.3], [20, 0.5]]}
    with pytest.raises(KeyError):
        load_config(q, ["workload.treatment.max_turns=40"])                         # schedule missing
    with pytest.raises(KeyError):
        load_config(p, ["workload.treatment.fraction=0.5"])                         # unknown key through --set


def test_an_explore_job_runs_field_with_a_schedule_parses():
    spec = ("configs/icml_explore/x1_batch.yaml;--set workload.treatment.max_turns=40;"
            "--set workload.treatment.schedule=[[0, 0.3], [3000, 0.5]];cell=p2_mix")
    (r,) = parse_runs(spec, REPO)
    assert r.cell == "p2_mix" and r.args[1] == "workload.treatment.max_turns=40"
    assert r.args[3] == "workload.treatment.schedule=[[0, 0.3], [3000, 0.5]]"
    (d,) = parse_runs(spec.replace(";cell=p2_mix", ""), REPO)                         # the default cell name is a clean label
    assert d.cell == "x1_batch-workload.treatment.max_turns-40-workload.treatment.schedule-0-0.3-3000-0.5"
    with pytest.raises(ValueError):
        parse_runs("configs/icml_explore/x1_batch.yaml;--set workload.treatment.max_turns=40;"
                   "--set workload.treatment.schedule=[[0, 1.3]]", REPO)


# ------------------------------------------------------------------------------------------------ the schedule lookup
def test_schedule_lookup_is_piecewise_constant_and_a_step_takes_effect_at_its_start():
    s = [(0.0, 0.25), (100.0, 0.5), (200.0, 0.0), (300.0, 1.0)]
    for t, p in ((0.0, 0.25), (99.999, 0.25), (100.0, 0.5), (150.0, 0.5), (200.0, 0.0), (299.0, 0.0), (300.0, 1.0),
                 (1e9, 1.0), (-1.0, 0.25)):
        assert treatment_p(s, t) == p, t
    assert treatment_p([(0.0, 0.7)], 0.0) == 0.7 == treatment_p([(0.0, 0.7)], 12345.6)


# ------------------------------------------------------------------------------------------------ the assignment stream
def test_assignment_uniform_depends_on_seed_and_session_identity_only():
    u = np.array([assign_uniform(0, "base", i) for i in range(4000)])
    assert (u >= 0).all() and (u < 1).all() and len(set(u)) == 4000
    assert abs(u.mean() - 0.5) < 0.02 and abs((u < 0.3).mean() - 0.3) < 0.03          # uniform on [0, 1)
    assert assign_uniform(0, "base", 7) == float(make_rng(0, S_ASSIGN, ORIGIN_CODE["base"], 7).random())
    assert assign_uniform(0, "base", 7) == assign_uniform(0, "base", 7)
    assert len({assign_uniform(0, o, 7) for o in ("base", "burst", "closed")}) == 3   # keyed by origin
    assert assign_uniform(1, "base", 7) != assign_uniform(0, "base", 7)               # and by the run seed
    # not the spec stream: u is independent of the session's own turn count
    raw = np.array([session_spec_capped(0, "base", i, _cfg().workload, 10**6)[0] for i in range(4000)])
    assert abs(np.corrcoef(u, raw)[0, 1]) < 0.05


def test_assignment_does_not_change_with_salt_rate_burst_gate_schedule_or_cap(tmp_path):
    ref = {(p.origin, p.idx): p.assign_u for p in _plan(_cfg([[0, 0.5]]))}
    assert len(ref) > 800 and all(v == assign_uniform(0, *k) for k, v in ref.items())
    variants = [
        (_cfg([[0, 0.5]], workload={"content_salt": 12345}), 0.5),                    # the job glue's per-run salt
        (_cfg([[0, 0.1], [500, 0.9], [1500, 0.0]], max_turns=33), 0.5),                # another schedule and treated cap
        (_cfg([[0, 0.5]], workload={"max_turns": 7, "mean_turns": 4.0}), 0.5),         # another control law
        (_cfg([[0, 0.5]]), 0.9),                                                      # another rate: other arrivals, same u per idx
        (_cfg([[0, 0.5]], arrivals={"kind": "constant", "rate": 0.5, "burst": {"n": 50, "t_s": 900.0, "width_s": 60.0}}), 0.5),
    ]
    for cfg, rate in variants:
        got = {(p.origin, p.idx): p.assign_u for p in _plan(cfg, rate=rate)}
        common = set(got) & set(ref)
        assert len(common) > 800 and all(got[k] == ref[k] for k in common)
    # the plan of a gated run is the plan of the ungated one, arms included
    plans = []
    for cap in (None, 3):
        raw = make_raw(workload=dict(STD, treatment=_trt([[0, 0.5]])), gate={"n_cap": cap}, run={"duration_s": 300.0})
        plans.append(LoadGenerator(config_from_dict(raw), raw, tmp_path, REPO).build_plan())
    assert plans[0] == plans[1] and {p.arm for p in plans[0]} == {ARM_CONTROL, ARM_TREATED}


def test_content_salt_changes_the_content_but_not_the_arms():
    a, b = _cfg([[0, 0.5]]), _cfg([[0, 0.5]], workload={"content_salt": 99})
    pa, pb = _plan(a), _plan(b)
    assert pa == pb                                                                   # arms, turn counts, tool times, uniforms
    sp = next(p for p in pa if p.arm == ARM_TREATED)
    assert not np.array_equal(ContentGen(0, a.workload).initial(sp), ContentGen(0, b.workload).initial(sp))


# ------------------------------------------------------------------------------------------------ monotone in p
def test_treated_sets_are_nested_in_p_and_the_extremes_are_the_pure_arms():
    ps = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
    plans = {p: _plan(_cfg([[0, p]])) for p in ps}
    sets = [_treated(plans[p]) for p in ps]
    n = len(plans[0.0])
    assert n > 800 and all(len(pl) == n for pl in plans.values())
    for small, big in zip(sets, sets[1:]):
        assert small < big                                                            # strictly nested at these sizes
    assert sets[0] == set() and len(sets[-1]) == n
    for p, s in zip(ps, sets):
        assert s == {(q.origin, q.idx) for q in plans[p] if q.assign_u < p}           # the rule itself
        assert abs(len(s) / n - p) < 0.05
        assert [q.arrival_s for q in plans[p]] == [q.arrival_s for q in plans[0.0]]   # the arrivals never move
    # p = 0 and p = 1 are the pure-arm plans of workload.max_turns 20 and 40 (the route that needs no new code)
    for p, cap in ((0.0, 20), (1.0, 40)):
        pure = _plan(_cfg(workload={"max_turns": cap}))
        assert [(q.sid, q.origin, q.idx, q.arrival_s, q.n_turns, q.tool_times_s) for q in plans[p]] == \
               [(q.sid, q.origin, q.idx, q.arrival_s, q.n_turns, q.tool_times_s) for q in pure]
    # a session untreated at p keeps its control spec at every p; one treated at p keeps its treated spec at every larger p
    by_p = {p: {(q.origin, q.idx): q for q in plans[p]} for p in ps}
    for small, big in zip(ps, ps[1:]):
        for k, q in by_p[small].items():
            if q.arm == ARM_TREATED:
                assert by_p[big][k] == q


# ------------------------------------------------------------------------------------------------ schedule by arrival time
def test_arms_follow_the_schedule_at_each_sessions_arrival_time_including_a_rollback():
    sched = [[0, 0.0], [400, 0.25], [800, 0.75], [1200, 1.0], [1600, 0.0]]            # staged rollout, then a rollback to 0
    cfg = _cfg(sched)
    plan = _plan(cfg, rate=1.0)
    assert len(plan) > 1800
    steps = treatment_schedule(cfg.workload.treatment)
    for q in plan:
        p = [pp for t0, pp in steps if t0 <= q.arrival_s][-1]
        assert (q.arm == ARM_TREATED) == (q.assign_u < p)
        assert q.n_turns == min(q.n_turns_raw, 40 if q.arm == ARM_TREATED else 20)
    stage = lambda a, b: [q for q in plan if a <= q.arrival_s < b]
    assert not any(q.arm == ARM_TREATED for q in stage(0, 400))
    assert all(q.arm == ARM_TREATED for q in stage(1200, 1600)) and len(stage(1200, 1600)) > 300
    assert not any(q.arm == ARM_TREATED for q in stage(1600, 2000)) and len(stage(1600, 2000)) > 300      # the rollback
    for a, b, p in ((400, 800, 0.25), (800, 1200, 0.75)):
        frac = np.mean([q.arm == ARM_TREATED for q in stage(a, b)])
        assert abs(frac - p) < 0.08
    # sessions keep their arm: a session planned before the rollback and still running after it stays treated (plan-time arms)
    assert any(q.arm == ARM_TREATED and q.arrival_s + sum(q.tool_times_s) > 1600 for q in stage(1200, 1600))


def test_a_step_takes_effect_for_the_session_arriving_exactly_at_its_start():
    raw = make_raw(arrivals={"kind": "batch", "rate": None, "batch": {"n": 4, "t_s": 0.0, "width_s": 4.0}},
                   run={"duration_s": 50.0}, workload={"treatment": _trt([[0, 1.0], [2.0, 0.0], [3.0, 1.0]], max_turns=9)})
    cfg = config_from_dict(raw)
    plan = build_open_plan(0, cfg.workload, cfg.arrivals, 50.0, None, [])
    assert [q.arrival_s for q in plan] == [0.0, 1.0, 2.0, 3.0]                        # batch arrivals: by their own times
    assert [q.arm for q in plan] == [ARM_TREATED, ARM_TREATED, ARM_CONTROL, ARM_TREATED]


def test_burst_sessions_are_assigned_by_their_own_arrival_time_from_their_own_stream():
    burst = {"n": 200, "t_s": 1000.0, "width_s": 60.0}
    cfg = _cfg([[0, 0.0], [1000, 1.0], [1060, 0.3]], arrivals={"kind": "constant", "rate": 0.5, "burst": burst})
    plan = _plan(cfg)
    b = [q for q in plan if q.origin == "burst"]
    assert len(b) == 200 and all(q.arm == ARM_TREATED for q in b)                     # all arrive in [1000, 1060): p = 1
    assert all(q.assign_u == assign_uniform(0, "burst", q.idx) for q in b)
    assert [q.arrival_s for q in sorted(b, key=lambda q: q.idx)] == list(burst_times(0, 200, 1000.0, 60.0))
    base = [q for q in plan if q.origin == "base"]
    assert not any(q.arm == ARM_TREATED for q in base if q.arrival_s < 1000)
    assert all(q.arm == ARM_TREATED for q in base if 1000 <= q.arrival_s < 1060)
    late = [q for q in base if q.arrival_s >= 1060]
    assert 0.2 < np.mean([q.arm == ARM_TREATED for q in late]) < 0.4
    # adding the burst changes no base session (arm, uniform, spec), as without the option
    nob = {q.idx: q for q in _plan(_cfg([[0, 0.0], [1000, 1.0], [1060, 0.3]])) if q.origin == "base"}
    assert all(replace(q, sid=0) == replace(nob[q.idx], sid=0) for q in base)


def test_a_closed_session_is_assigned_at_its_start_time():
    wl = _cfg([[0, 1.0], [100, 0.0], [200, 0.4]], arrivals={"kind": "closed", "closed_n": 4}).workload
    first = [make_closed_session(0, wl, i, i, 0.001 * i) for i in range(50)]
    assert all(q.arm == ARM_TREATED and q.origin == "closed" for q in first)
    assert all(make_closed_session(0, wl, i, i, 150.0).arm == ARM_CONTROL for i in range(50))
    later = [make_closed_session(0, wl, i, i, 250.0) for i in range(400)]
    assert all((q.arm == ARM_TREATED) == (assign_uniform(0, "closed", q.idx) < 0.4) for q in later)
    assert 0.3 < np.mean([q.arm == ARM_TREATED for q in later]) < 0.5
    # the same replacement session started in another step is the same session under the other cap
    a, b = make_closed_session(0, wl, 9, 9, 0.0), make_closed_session(0, wl, 9, 9, 150.0)
    assert (a.assign_u, a.n_turns_raw) == (b.assign_u, b.n_turns_raw) and b.tool_times_s == a.tool_times_s[:len(b.tool_times_s)]


# ------------------------------------------------------------------------------------------------ the prefix property
@pytest.mark.parametrize("dist", ["exp", "lognormal", "const"])
def test_the_longer_session_is_the_shorter_one_continued(dist):
    wl = _cfg(workload={"tool_time_dist": dist}).workload
    n_diff = 0
    for origin in ("base", "burst", "closed"):
        for idx in range(3000 if origin == "base" else 300):
            specs = {cap: session_spec_capped(0, origin, idx, wl, cap) for cap in (20, 40, 60)}
            raw = specs[20][0]
            assert raw >= 1 and all(s[0] == raw for s in specs.values())              # one turn draw, whatever the cap
            for cap, (_, n, tools) in specs.items():
                assert n == min(raw, cap) and len(tools) == n - 1
                assert (n, tools) == session_spec(0, origin, idx, replace(wl, max_turns=cap))     # = the pure-arm spec
            assert specs[40][2][:len(specs[20][2])] == specs[20][2]                   # cap 40 extends cap 20 ...
            assert specs[60][2][:len(specs[40][2])] == specs[40][2]                   # ... and cap 60 extends cap 40
            n_diff += origin == "base" and specs[40][1] != specs[20][1]
    assert 0.22 < n_diff / 3000 < 0.29                                                # (14/15)^20 = 25.2% of sessions exceed 20 turns


def test_the_arms_of_a_mixed_plan_share_prompts_and_tool_times_with_the_pure_control_plan():
    mixed = _cfg([[0, 0.5]])
    ctl = {(q.origin, q.idx): q for q in _plan(_cfg())}                               # the all-control plan, option unset
    cg_m, cg_c = ContentGen(0, mixed.workload), ContentGen(0, _cfg().workload)
    n_longer = 0
    for q in _plan(mixed):
        c = ctl[(q.origin, q.idx)]
        assert q.arrival_s == c.arrival_s and q.sid == c.sid
        if q.arm == ARM_CONTROL:
            assert (q.n_turns, q.tool_times_s) == (c.n_turns, c.tool_times_s)
            continue
        assert q.n_turns >= c.n_turns and q.tool_times_s[:c.n_turns - 1] == c.tool_times_s
        assert (q.n_turns > c.n_turns) == (q.n_turns_raw > 20)
        if q.n_turns > c.n_turns and n_longer < 25:                                   # the first 20 prompts' own content is equal
            n_longer += 1
            assert np.array_equal(cg_m.initial(q), cg_c.initial(c))
            assert all(np.array_equal(cg_m.delta(q, t), cg_c.delta(c, t)) for t in range(2, c.n_turns + 1))
            assert np.array_equal(cg_m.synthetic_output(q, 3), cg_c.synthetic_output(c, 3))
    assert n_longer == 25


def test_a_smaller_treated_cap_truncates_the_control_session():
    plan = _plan(_cfg([[0, 1.0]], max_turns=5))
    ctl = _plan(_cfg())
    assert all(q.n_turns == min(c.n_turns, 5) and q.tool_times_s == c.tool_times_s[:q.n_turns - 1] for q, c in zip(plan, ctl))


# ------------------------------------------------------------------------------------------------ planned counts, plan CLI
def test_plan_stats_count_sessions_and_turns_per_arm_and_per_step():
    cfg = _cfg([[0, 0.3], [1000, 0.6], [1500, 0.0]])
    plan = _plan(cfg)
    st = treatment_plan_stats(plan, cfg.workload)
    assert list(st["arms"]) == [ARM_CONTROL, ARM_TREATED]
    for arm, cap in ((ARM_CONTROL, 20), (ARM_TREATED, 40)):
        ss = [q for q in plan if q.arm == arm]
        a = st["arms"][arm]
        assert a["max_turns"] == cap and a["n_sessions"] == len(ss) > 100
        assert a["n_turns_total"] == sum(q.n_turns for q in ss)
        assert a["n_sessions_cut_by_cap"] == sum(q.n_turns == cap and q.n_turns_raw > cap for q in ss) > 0
        assert a["expected_turns_per_session"] == pytest.approx((1 - (14 / 15) ** cap) * 15)
    assert st["arms"][ARM_CONTROL]["expected_turns_per_session"] == pytest.approx(11.23, abs=0.005)       # the gap report's
    assert st["arms"][ARM_TREATED]["expected_turns_per_session"] == pytest.approx(14.05, abs=0.005)       # 11.23 and 14.05
    assert sum(a["n_sessions"] for a in st["arms"].values()) == len(plan)
    assert [(s["t_start_s"], s["t_end_s"], s["p"]) for s in st["steps"]] == [(0.0, 1000.0, 0.3), (1000.0, 1500.0, 0.6),
                                                                              (1500.0, None, 0.0)]
    assert sum(s["n_sessions"] for s in st["steps"]) == len(plan)
    assert sum(s["n_treated"] for s in st["steps"]) == st["arms"][ARM_TREATED]["n_sessions"]
    assert st["steps"][2]["n_treated"] == 0 and st["steps"][2]["n_sessions"] > 100
    assert 0.2 < st["steps"][0]["n_treated"] / st["steps"][0]["n_sessions"] < 0.4
    # what the treatment changes against the all-control plan of the same seed
    ctl_total = sum(q.n_turns for q in _plan(_cfg()))
    assert st["n_turns_added_by_treatment"] == sum(q.n_turns for q in plan) - ctl_total > 0
    assert st["n_treated_sessions_changed"] == sum(q.arm == ARM_TREATED and q.n_turns_raw > 20 for q in plan) > 0
    # an empty plan (a closed population has none) gives zeros, not an error
    empty = treatment_plan_stats([], cfg.workload)
    assert empty["arms"][ARM_TREATED]["n_sessions"] == 0 and empty["n_turns_added_by_treatment"] == 0


def test_plan_cli_reports_the_arms_and_is_unchanged_without_the_block(tmp_path, capsys):
    base = make_raw(workload=dict(STD), arrivals={"kind": "constant", "rate": 0.5}, run={"duration_s": 2000.0})
    p = tmp_path / "plain.yaml"
    p.write_text(yaml.safe_dump(base))
    assert cli_main(["plan", "--config", str(p)]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert list(plain) == ["kind", "seed", "resolved_rate", "n_sessions", "n_burst_sessions", "n_turns_total",
                           "mean_turns_per_session", "expected_turns_per_session", "all_miss_prompt_tokens_total",
                           "max_prompt_tokens"]                                       # exactly the keys before the option
    assert cli_main(["plan", "--config", str(p), "--set", "workload.treatment.max_turns=40", "--set",
                     "workload.treatment.schedule=[[0, 0.5], [1000, 0]]"]) == 0
    out = json.loads(capsys.readouterr().out)
    t = out["treatment"]
    assert t["schedule"] == [[0.0, 0.5], [1000.0, 0.0]]
    assert out["n_sessions"] == plain["n_sessions"] == t["arms"]["control"]["n_sessions"] + t["arms"]["treated"]["n_sessions"]
    assert out["n_turns_total"] == t["arms"]["control"]["n_turns_total"] + t["arms"]["treated"]["n_turns_total"]
    assert out["n_turns_total"] - plain["n_turns_total"] == t["n_turns_added_by_treatment"] > 0
    assert t["steps"][1]["n_treated"] == 0 and t["steps"][0]["n_treated"] == t["arms"]["treated"]["n_sessions"] > 100
    L0, D, d = (base["workload"][k] for k in ("initial_context_tokens", "new_prompt_tokens", "decode_tokens"))
    assert plain["max_prompt_tokens"] == L0 + 19 * (D + d) and out["max_prompt_tokens"] == L0 + 39 * (D + d)
    assert out["expected_turns_per_session"] == plain["expected_turns_per_session"]  # still the control law's
    # p = 0 everywhere: the plan statistics of the plain config, plus the block
    assert cli_main(["plan", "--config", str(p), "--set", "workload.treatment.max_turns=40", "--set",
                     "workload.treatment.schedule=[[0, 0]]"]) == 0
    zero = json.loads(capsys.readouterr().out)
    assert {k: zero[k] for k in plain if k != "max_prompt_tokens"} == {k: plain[k] for k in plain if k != "max_prompt_tokens"}


# ------------------------------------------------------------------------------------------------ end to end (mock server)
E2E_WL = {"mean_turns": 1000, "max_turns": 2, "tool_time_mean_s": 0.05}              # nearly every session hits its arm's cap


@pytest.fixture(scope="module")
def mixed_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("mixed")
    raw = make_raw(arrivals={"kind": "constant", "rate": 8.0}, run={"duration_s": 5.0},
                   workload=dict(E2E_WL, treatment=_trt([[0, 0.5], [2.0, 0.0]], max_turns=5)))
    out, truth = run_gen(raw, MockConfig(**FAST), root)
    return out, raw


def test_e2e_two_step_schedule_arm_columns_and_counts(mixed_run):
    out, raw = mixed_run
    req, ses, plan, meta = load(out)
    assert meta["outcome"]["abort_reason"] is None
    assert list(plan.columns) == PLAN_FIELDS + TREATMENT_FIELDS and list(ses.columns) == SESSION_FIELDS + TREATMENT_FIELDS
    assert list(req.columns) == REQ_FIELDS                                            # requests.csv is unchanged: join on sid
    assert set(plan["arm"]) == {"control", "treated"} and len(plan) > 25
    # the arm is the rule applied to the planned arrival time: p = 0.5 before 2 s, 0 from 2 s on
    p_t = np.where(plan["arrival_s"] < 2.0, 0.5, 0.0)
    assert ((plan["arm"] == "treated") == (plan["assign_u"] < p_t)).all()
    assert (plan[plan["arrival_s"] >= 2.0]["arm"] == "control").all() and (plan["arrival_s"] >= 2.0).sum() > 10
    assert (plan[plan["arm"] == "treated"]["arrival_s"] < 2.0).all() and (plan["arm"] == "treated").sum() >= 3
    assert all(u == assign_uniform(0, o, i) for u, o, i in zip(plan["assign_u"], plan["origin"], plan["idx"]))
    assert (plan["n_turns"] == np.minimum(plan["n_turns_raw"], np.where(plan["arm"] == "treated", 5, 2))).all()
    # sessions.csv carries the plan's columns for every started session
    m = ses.merge(plan, on="sid", suffixes=("", "_plan"))
    assert len(m) == len(ses) > 20
    assert (m["arm"] == m["arm_plan"]).all() and (m["assign_u"] == m["assign_u_plan"]).all()
    assert (m["n_turns_raw"] == m["n_turns_raw_plan"]).all() and (m["n_turns"] == m["n_turns_plan"]).all()
    # meta.json: the block, the planned counts and the realized counts per arm
    t = meta["treatment"]
    assert t["max_turns"] == {"control": 2, "treated": 5} and t["schedule"] == [[0.0, 0.5], [2.0, 0.0]]
    assert t["assigned_at"] == "the planned arrival time" and "content_salt" in t["assignment"]
    for arm in ("control", "treated"):
        assert t["planned"]["arms"][arm]["n_sessions"] == (plan["arm"] == arm).sum()
        assert t["planned"]["arms"][arm]["n_turns_total"] == plan[plan["arm"] == arm]["n_turns"].sum()
        o = meta["outcome"]["treatment"][arm]
        assert o["sessions_started"] == (ses["arm"] == arm).sum()
        assert o["sessions_completed"] == ((ses["arm"] == arm) & (ses["status"] == "completed")).sum()
        assert o["turns_completed"] == ses[ses["arm"] == arm]["turns_completed"].sum()
    assert [s["n_treated"] for s in t["planned"]["steps"]] == [(plan["arm"] == "treated").sum(), 0]
    assert meta["n_sessions_planned"] == len(plan) and meta["expected_turns_per_session"] == pytest.approx(2.0, abs=0.01)


def test_e2e_treated_sessions_really_run_to_the_treated_cap(mixed_run):
    out, raw = mixed_run
    req, ses, plan, meta = load(out)
    done = ses[ses["status"] == "completed"]
    trt, ctl = done[done["arm"] == "treated"], done[done["arm"] == "control"]
    assert len(trt) >= 3 and len(ctl) >= 10
    assert (trt["turns_completed"] == 5).all() and (trt["n_turns"] == 5).all()        # mean_turns 1000: raw > 5 for all of them
    assert (ctl["turns_completed"] == 2).all() and (ctl["n_turns"] == 2).all()
    ok = req[req["status"] == "ok"]
    last = ok.groupby("sid")["turn"].max()
    assert (last.reindex(trt["sid"]) == 5).all() and (last.reindex(ctl["sid"]) == 2).all()
    arm_of = ses.set_index("sid")["arm"]
    assert (ok["n_turns"] == np.where(arm_of.reindex(ok["sid"]).to_numpy() == "treated", 5, 2)).all()
    # turns 3..5 exist only in the treated arm, and a treated session's prompts keep growing by Delta + d per turn
    assert set(arm_of.reindex(ok[ok["turn"] >= 3]["sid"])) == {"treated"}
    w = raw["workload"]
    L0, D, d = w["initial_context_tokens"], w["new_prompt_tokens"], w["decode_tokens"]
    assert (ok["prompt_tokens_client"] == L0 + (ok["turn"] - 1) * (D + d)).all()
    fu = ok[ok["turn"] >= 2]
    assert ((fu["prompt_tokens"] - fu["cached_tokens"]) == D).all()                   # every follow-up extends a cached prefix


def test_e2e_a_treated_session_starts_as_the_control_session_of_the_unset_run(mixed_run, tmp_path):
    """The same seed without the block: same arrivals and sids, and the same turn-1 prompts (the first prompts of a treated
    session are the control session's)."""
    out, raw = mixed_run
    req, ses, plan, _ = load(out)
    plain = make_raw(arrivals={"kind": "constant", "rate": 8.0}, run={"duration_s": 5.0}, workload=dict(E2E_WL))
    out0, _ = run_gen(plain, MockConfig(**FAST), tmp_path)
    req0, ses0, plan0, meta0 = load(out0)
    assert list(plan0.columns) == PLAN_FIELDS and list(ses0.columns) == SESSION_FIELDS and "treatment" not in meta0
    assert plan0[["sid", "origin", "idx", "arrival_s"]].equals(plan[["sid", "origin", "idx", "arrival_s"]])
    ctl = plan[plan["arm"] == "control"]["sid"]
    assert plan0.set_index("sid").loc[ctl, PLAN_FIELDS[1:]].equals(plan.set_index("sid").loc[ctl, PLAN_FIELDS[1:]])
    h = req[req["turn"] == 1].set_index("sid")["prompt_hash"]
    h0 = req0[req0["turn"] == 1].set_index("sid")["prompt_hash"]
    common = h.index.intersection(h0.index)
    assert len(common) > 20 and (h.loc[common] == h0.loc[common]).all()
    assert set(plan[plan["arm"] == "treated"]["sid"]) & set(common)


def test_e2e_closed_population_assigns_replacements_at_their_start_time(tmp_path):
    raw = make_raw(arrivals={"kind": "closed", "closed_n": 3}, run={"duration_s": 3.0},
                   workload=dict(E2E_WL, treatment=_trt([[0, 1.0], [1.5, 0.0]], max_turns=4)))
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    req, ses, plan, meta = load(out)
    assert len(plan) == 0 and meta["treatment"]["planned"] is None                    # a closed population has no plan
    assert meta["treatment"]["assigned_at"] == "the session's start time (closed population)"
    assert list(ses.columns) == SESSION_FIELDS + TREATMENT_FIELDS and (ses["origin"] == "closed").all()
    early, late = ses[ses["arrival_s"] < 1.5], ses[ses["arrival_s"] >= 1.5]
    assert len(early) >= 3 and len(late) >= 3
    assert (early["arm"] == "treated").all() and (late["arm"] == "control").all()     # p = 1, then the rollback to 0
    assert (early["n_turns"] == 4).all() and (late["n_turns"] == 2).all()
    assert (ses[(ses["status"] == "completed") & (ses["arm"] == "treated")]["turns_completed"] == 4).all()
    assert all(u == assign_uniform(0, "closed", i) for u, i in zip(ses["assign_u"], ses["idx"]))
    o = meta["outcome"]["treatment"]
    assert o["treated"]["sessions_started"] == len(early) and o["control"]["sessions_started"] == len(late)


# ------------------------------------------------------------------------------------------------ the option unset
def _plan_before_the_option(seed, wl, arr, duration_s, rate):
    """The open plan as build_open_plan built it before workload.treatment existed (constant arrivals plus a burst)."""
    base = poisson_times(make_rng(seed, 0), rate, 0.0, duration_s)
    parts = [("base", i, float(t)) for i, t in enumerate(base)]
    if arr.burst is not None and arr.burst.n > 0:
        parts += [("burst", i, float(t)) for i, t in enumerate(burst_times(seed, arr.burst.n, arr.burst.t_s, arr.burst.width_s))]
    parts.sort(key=lambda p: p[2])
    plan = []
    for sid, (origin, idx, t) in enumerate(parts):
        n_turns, tools = session_spec(seed, origin, idx, wl)
        plan.append(SessionPlan(sid=sid, origin=origin, idx=idx, arrival_s=t, n_turns=n_turns, tool_times_s=tools))
    return plan


def _plan_csv_before_the_option(plan):
    """plan.csv as write_plan_csv wrote it before the option (the same csv module calls)."""
    fh = io.StringIO(newline="")
    w = csv.DictWriter(fh, fieldnames=["sid", "origin", "idx", "arrival_s", "n_turns", "tool_time_total_s"])
    w.writeheader()
    for sp in plan:
        w.writerow({"sid": sp.sid, "origin": sp.origin, "idx": sp.idx, "arrival_s": sp.arrival_s,
                    "n_turns": sp.n_turns, "tool_time_total_s": float(sum(sp.tool_times_s))})
    return fh.getvalue().encode()


@pytest.mark.parametrize("seed,burst", [(0, None), (1, {"n": 200, "t_s": 900.0, "width_s": 60.0}), (2, None)])
def test_unset_the_plan_and_plan_csv_are_those_of_the_client_before_the_option(tmp_path, seed, burst):
    cfg = config_from_dict(make_raw(workload={"mean_turns": 15.0, "max_turns": 60, "tool_time_mean_s": 5.0},
                                    arrivals={"kind": "constant", "rate": 0.5, "burst": burst}))
    assert cfg.workload.treatment is None
    plan = build_open_plan(seed, cfg.workload, cfg.arrivals, 2000.0, 0.5, [])
    ref = _plan_before_the_option(seed, cfg.workload, cfg.arrivals, 2000.0, 0.5)
    assert plan == ref and len(plan) > 800
    assert all((q.arm, q.assign_u, q.n_turns_raw) == ("", None, None) for q in plan)
    write_plan_csv(tmp_path / "plan.csv", plan)
    write_plan_csv(tmp_path / "plan_explicit.csv", plan, treatment=False)
    want = _plan_csv_before_the_option(ref)
    assert (tmp_path / "plan.csv").read_bytes() == want == (tmp_path / "plan_explicit.csv").read_bytes()
    c = make_closed_session(seed, cfg.workload, 5, 17, 3.25)
    n_turns, tools = session_spec(seed, "closed", 17, cfg.workload)
    assert c == SessionPlan(sid=5, origin="closed", idx=17, arrival_s=3.25, n_turns=n_turns, tool_times_s=tools)


def test_unset_the_spec_stream_is_untouched_by_the_assignment_stream():
    """Drawing the assignment uniform consumes nothing from the spec, arrival or content streams (it has its own stream id)."""
    assert S_ASSIGN == 7                                                              # 0..5 the original streams, 6 context_reset
    wl = _cfg().workload
    before = session_spec(0, "base", 3, wl)
    assign_uniform(0, "base", 3)
    assert session_spec(0, "base", 3, wl) == before


META_KEYS_BEFORE_THE_OPTION = {
    # runmeta.build_meta
    "experiment", "status", "argv", "git", "seeds", "versions", "hostname", "hardware", "start_time", "end_time", "wall_s",
    "slurm_env",
    # client meta_extra of a run with no optional block
    "config_effective_file", "n_sessions_planned", "resolved_rate_sessions_per_s", "ramp_knots", "engine_label", "notes",
    "expected_turns_per_session", "duration_s_configured", "time_convention", "rlimit_nofile", "force_close_connections",
    "output_feedback_configured", "prompt_mode", "request_token_ids", "content_salt", "start_state_verified",
    "start_state_detail", "arm", "analysis_t_burst_s", "gate_n_cap_configured", "gate_n_cap_resolved", "lambda_ref_resolved",
    "uncached_tokens_ref_resolved", "prereg_sha256", "prereg_file", "server_models", "t0_unix", "t0_utc", "t0_monotonic_s",
    "first_metrics_scrape_unix", "first_metrics_scrape_t_s", "outcome"}
OUTCOME_KEYS_BEFORE_THE_OPTION = {
    "abort_reason", "t_abort_s", "t_end_s", "t_end_incl_cancel_s", "sessions_planned", "sessions_started", "sessions_completed",
    "sessions_failed", "sessions_cancelled", "sessions_never_admitted", "requests_total", "requests_ok", "requests_error",
    "requests_cancelled", "max_inflight_seen", "metrics_scrapes", "metrics_scrape_failures", "metrics_skipped_ticks",
    "errors_by_kind", "gate", "output_ids_source_counts", "prompt_tokens_mismatch", "prompt_tokens_missing_in_response"}


def test_unset_nothing_changes_in_the_files_and_meta_keys(tmp_path):
    raw = make_raw(arrivals={"kind": "constant", "rate": 5.0, "burst": {"n": 6, "t_s": 0.5, "width_s": 0.5}},
                   run={"duration_s": 2.0})
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    d = out.out_dir
    assert (d / "requests.csv").read_text().splitlines()[0] == ",".join(REQ_FIELDS)
    assert (d / "sessions.csv").read_text().splitlines()[0] == ",".join(SESSION_FIELDS)
    assert (d / "plan.csv").read_text().splitlines()[0] == ",".join(PLAN_FIELDS)
    assert SESSION_FIELDS == ["sid", "origin", "idx", "arrival_s", "n_turns", "t_first_send", "t_end", "turns_completed",
                              "status", "t_admit", "gate_wait_s", "gate_censored", "n_pauses", "pause_s_total", "pause_censored"]
    assert PLAN_FIELDS == ["sid", "origin", "idx", "arrival_s", "n_turns", "tool_time_total_s"]
    cfg = config_from_dict(raw)
    ref = _plan_before_the_option(0, cfg.workload, cfg.arrivals, 2.0, 5.0)
    assert (d / "plan.csv").read_bytes() == _plan_csv_before_the_option(ref)          # byte for byte
    ses = pd.read_csv(d / "sessions.csv", float_precision="round_trip")
    by_sid = {q.sid: q for q in ref}
    assert all(by_sid[s].n_turns == n and by_sid[s].arrival_s == a for s, n, a in zip(ses["sid"], ses["n_turns"], ses["arrival_s"]))
    meta = json.loads((d / "meta.json").read_text())
    assert set(meta) == META_KEYS_BEFORE_THE_OPTION and set(meta["outcome"]) == OUTCOME_KEYS_BEFORE_THE_OPTION
    assert sorted(p.name for p in d.iterdir()) == sorted(["requests.csv", "sessions.csv", "plan.csv", "metrics.csv",
                                                          "metrics_first.txt", "metrics_last.txt", "meta.json", "config.yaml",
                                                          "config_effective.yaml", "events.log"])


def test_the_registered_configs_carry_no_treatment_and_their_plans_are_the_old_ones():
    for name in ("agentload_e2_burst.yaml", "agentload_e2_mirror_k20.yaml", "agentload_c_closed.yaml", "agentload_e0_cap.yaml"):
        cfg, raw = load_config(REPO / "configs" / name)
        assert cfg.workload.treatment is None and "treatment" not in (raw.get("workload") or {})
    cfg, _ = load_config(REPO / "configs" / "agentload_e2_burst.yaml")
    for seed in (0, 1):
        plan = build_open_plan(seed, cfg.workload, cfg.arrivals, cfg.run.duration_s, 0.1180, [])
        assert plan == _plan_before_the_option(seed, cfg.workload, cfg.arrivals, cfg.run.duration_s, 0.1180)
