"""Exploratory harness options (X1 synchronous batch, X2 cache-invalidation events): arrivals.kind batch, run.end_when_drained,
workload.context_reset. Unit tests of the plan / remap / validation and end-to-end runs against the in-process mock server.

With the options unset the client is byte-identical to the one before them (the registered configs and their tests depend on
it); the last test of this file pins that."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from agentload.cli import main as cli_main
from agentload.client import REQ_FIELDS
from agentload.config import (config_from_dict, context_reset_times, load_config)
from agentload.mock_server import MockConfig
from agentload.workload import ContentGen, SessionPlan, batch_times, build_open_plan
from conftest import REPO, make_raw, run_gen

FAST = dict(kv_capacity_tokens=10**7, slots=64, fixed_s=0.01, per_uncached_token_s=1e-6, per_completion_token_s=1e-4,
            log_requests=False)


def _cfg(**sections):
    return config_from_dict(make_raw(**sections))


def _batch(n=10, t_s=0.0, width_s=0.0, **kw):
    return make_raw(arrivals={"kind": "batch", "rate": None, "batch": {"n": n, "t_s": t_s, "width_s": width_s}}, **kw)


def _reset(first_s=1.0, period_s=1.5, pause_s=0.3, **kw):
    d = {"first_s": first_s, "period_s": period_s, "pause_s": pause_s}
    d.update(kw)
    return d


def load(out):
    d = out.out_dir
    return (pd.read_csv(d / "requests.csv"), pd.read_csv(d / "sessions.csv"), pd.read_csv(d / "plan.csv"),
            json.loads((d / "meta.json").read_text()))


# ------------------------------------------------------------------------------------------------ F1: batch plans
def test_batch_times_are_evenly_spaced_in_the_window():
    t = batch_times(10, 2.0, 5.0)
    assert np.allclose(t, 2.0 + 0.5 * np.arange(10)) and t[0] == 2.0 and t[-1] < 7.0
    assert np.all(batch_times(7, 3.0, 0.0) == 3.0) and len(batch_times(7, 3.0, 0.0)) == 7


def test_batch_plan_is_exactly_the_batch_and_nothing_else():
    cfg = config_from_dict(_batch(n=9, t_s=1.0, width_s=3.0, run={"duration_s": 50.0}))
    plan = build_open_plan(0, cfg.workload, cfg.arrivals, 50.0, None, [])
    assert len(plan) == 9 and [p.sid for p in plan] == list(range(9)) and {p.origin for p in plan} == {"base"}
    assert np.allclose([p.arrival_s for p in plan], 1.0 + np.arange(9) / 3.0)
    assert all(p.n_turns >= 1 and len(p.tool_times_s) == p.n_turns - 1 for p in plan)


def test_batch_session_specs_equal_those_of_the_same_seed_in_any_other_kind():
    """Common random numbers: session (base, i) has the same turn count and tool times whatever surrounds it."""
    b = config_from_dict(_batch(n=8, t_s=0.0, width_s=0.0, run={"duration_s": 60.0}))
    c = _cfg(arrivals={"kind": "constant", "rate": 5.0}, run={"duration_s": 60.0})
    pb = build_open_plan(0, b.workload, b.arrivals, 60.0, None, [])
    pc = {p.idx: p for p in build_open_plan(0, c.workload, c.arrivals, 60.0, 5.0, []) if p.origin == "base"}
    for p in pb:
        assert (p.n_turns, p.tool_times_s) == (pc[p.idx].n_turns, pc[p.idx].tool_times_s)


def test_the_plan_does_not_depend_on_the_gate(tmp_path):
    """Same seed, different gate settings: identical plans (arrivals, turn counts, tool times)."""
    from agentload.client import LoadGenerator
    plans = []
    for cap in (None, 3, 32):
        raw = _batch(n=40, width_s=0.0, run={"duration_s": 60.0}, gate={"n_cap": cap})
        cfg = config_from_dict(raw)
        plans.append(LoadGenerator(cfg, raw, tmp_path, REPO).build_plan())
    assert plans[0] == plans[1] == plans[2] and len(plans[0]) == 40


def test_gate_n_cap_is_accepted_with_a_batch_and_closed_still_refuses_it():
    assert config_from_dict(_batch(n=5, gate={"n_cap": 2})).gate.n_cap == 2
    with pytest.raises(ValueError):
        _cfg(arrivals={"kind": "closed", "closed_n": 4}, gate={"n_cap": 2})


@pytest.mark.parametrize("raw,exc", [
    (make_raw(arrivals={"kind": "batch", "rate": None}), ValueError),                                   # no batch block
    (_batch(n=0), ValueError), (_batch(n=2.5), ValueError), (_batch(n=3, t_s=-1.0), ValueError),
    (_batch(n=3, width_s=-1.0), ValueError), (_batch(n=3, t_s=float("nan")), ValueError),
    (_batch(n=3, t_s=3.0, width_s=1.0, run={"duration_s": 4.0}), ValueError),             # window must end inside the run
    (make_raw(arrivals={"kind": "batch", "batch": {"t_s": 0}}), KeyError),                # n missing
    (make_raw(arrivals={"kind": "batch", "batch": {"n": 3, "bogus": 1}}), KeyError),      # unknown key
    (make_raw(arrivals={"kind": "batch", "batch": {"n": 3}, "burst": {"n": 5, "t_s": 1, "width_s": 1}}), ValueError),
    (make_raw(arrivals={"kind": "batch", "batch": {"n": 3}, "rate": 1.0}), ValueError),
    (make_raw(arrivals={"kind": "constant", "rate": 1.0, "batch": {"n": 3}}), ValueError),  # batch block, wrong kind
])
def test_batch_validation(raw, exc):
    with pytest.raises(exc):
        config_from_dict(raw)


# ------------------------------------------------------------------------------------------------ F3: validation, times
@pytest.mark.parametrize("cr,frag", [
    (_reset(period_s=0.0), "period_s"), (_reset(period_s=-1.0), "period_s"), (_reset(pause_s=-0.1), "pause_s"),
    (_reset(period_s=1.0, pause_s=1.0), "pause_s"), (_reset(period_s=1.0, pause_s=2.0), "pause_s"),
    (_reset(first_s=float("inf")), "first_s"), (_reset(first_s=float("nan")), "first_s"), (_reset(first_s=-1.0), "first_s"),
    (_reset(pause_s=float("nan")), "pause_s"), (_reset(until_s=float("inf")), "until_s"),
    (_reset(first_s=2.0, until_s=2.0), "until_s"), (_reset(first_s=9.0), "no reset falls inside"),
])
def test_context_reset_validation(cr, frag):
    with pytest.raises(ValueError, match=frag):
        _cfg(workload={"context_reset": cr}, run={"duration_s": 8.0})


def test_context_reset_missing_keys_and_unknown_keys_are_rejected():
    with pytest.raises(KeyError):
        _cfg(workload={"context_reset": {"first_s": 1.0, "period_s": 2.0}})
    with pytest.raises(KeyError):
        _cfg(workload={"context_reset": _reset(bogus=1)})
    with pytest.raises(ValueError):
        _cfg(workload={"context_reset": [1, 2, 3]})


def test_context_reset_times_respect_until_and_duration():
    cr = _cfg(workload={"context_reset": _reset(first_s=1.0, period_s=2.0, pause_s=0.5)}, run={"duration_s": 8.0})
    assert context_reset_times(cr.workload.context_reset, 8.0) == [1.0, 3.0, 5.0, 7.0]
    cu = _cfg(workload={"context_reset": _reset(first_s=1.0, period_s=2.0, pause_s=0.5, until_s=5.0)}, run={"duration_s": 8.0})
    assert context_reset_times(cu.workload.context_reset, 8.0) == [1.0, 3.0]            # t_r < until_s
    assert context_reset_times(None, 8.0) == []


@pytest.mark.parametrize("kind_sections", [
    {"arrivals": {"kind": "constant", "rate": 2.0}}, {"arrivals": {"kind": "closed", "closed_n": 3}},
    {"arrivals": {"kind": "ramp", "ramp": [[0, 1.0], [5, 2.0]]}}, {"arrivals": {"kind": "batch", "rate": None, "batch": {"n": 3}}}])
def test_context_reset_validates_with_every_arrival_kind(kind_sections):
    assert _cfg(workload={"context_reset": _reset()}, **kind_sections).workload.context_reset.pause_s == 0.3


def test_end_when_drained_needs_a_finite_plan():
    assert config_from_dict(_batch(n=3, run={"end_when_drained": True})).run.end_when_drained
    assert _cfg(arrivals={"kind": "constant", "rate": 1.0}, run={"end_when_drained": True}).run.end_when_drained
    with pytest.raises(ValueError, match="closed"):
        _cfg(arrivals={"kind": "closed", "closed_n": 3}, run={"end_when_drained": True})
    with pytest.raises(ValueError):
        config_from_dict(_batch(n=3, run={"end_when_drained": "yes"}))


# ------------------------------------------------------------------------------------------------ F3: remap unit tests
def test_remap_keeps_the_length_shares_no_prefix_and_is_deterministic():
    cfg = _cfg()
    cg = ContentGen(7, cfg.workload)
    sp = SessionPlan(sid=3, origin="base", idx=3, arrival_s=0.0, n_turns=4, tool_times_s=(0.1, 0.1, 0.1))
    ctx = np.concatenate([cg.initial(sp), cg.delta(sp, 2)])
    r0, r1 = cg.remap(sp, 0, ctx), cg.remap(sp, 1, ctx)
    assert r0.shape == ctx.shape == r1.shape and r0.dtype == np.int32
    assert np.array_equal(r0, cg.remap(sp, 0, ctx))                       # deterministic in (seed, session, reset)
    assert not np.array_equal(r0, r1)                                     # a new stream per reset
    for r in (r0, r1):
        assert not np.array_equal(r[:1], ctx[:1]) and (r[:16] != ctx[:16]).all()
        assert r.min() >= cfg.workload.token_id_low and r.max() < cfg.workload.token_id_high
    other = SessionPlan(sid=4, origin="base", idx=4, arrival_s=0.0, n_turns=2, tool_times_s=(0.1,))
    assert not np.array_equal(cg.remap(other, 0, ctx), r0)                # and per session
    assert ContentGen(8, cfg.workload).remap(sp, 0, ctx).tolist() != r0.tolist()


def test_remap_in_text_mode_keeps_the_word_count():
    cfg = _cfg(workload={"prompt_mode": "text"}, meta={"engine_label": "mock-test"})
    cg = ContentGen(1, cfg.workload)
    sp = SessionPlan(sid=0, origin="closed", idx=0, arrival_s=0.0, n_turns=2, tool_times_s=(0.1,))
    ctx = cg.initial(sp) + cg.delta(sp, 2)
    out = cg.remap(sp, 2, ctx)
    assert len(out.split()) == len(ctx.split()) and out != ctx


# ------------------------------------------------------------------------------------------------ F2 / X1 end to end
def _x1(tmp_path, cap, name, **run):
    raw = _batch(n=12, width_s=0.0, run={"duration_s": 40.0, "end_when_drained": True, **run},
                 workload={"mean_turns": 3, "max_turns": 4, "tool_time_mean_s": 0.15},
                 output={"root": "results", "name": name}, gate={"n_cap": cap})
    return run_gen(raw, MockConfig(**FAST), tmp_path / name)


def test_x1_batch_drains_early_and_the_cap_lengthens_the_makespan(tmp_path):
    out_u, _ = _x1(tmp_path, None, "unc")
    out_c, _ = _x1(tmp_path, 3, "cap")
    ru, su, pu, mu = load(out_u)
    rc, sc, pc, mc = load(out_c)
    for out, ses, meta in ((out_u, su, mu), (out_c, sc, mc)):
        assert meta["outcome"]["abort_reason"] is None and meta["end_when_drained"] is True
        assert (ses["status"] == "completed").all() and len(ses) == 12
        drained = meta["drained_at_s"]
        assert drained is not None and 0 < drained < 20 and meta["outcome"]["drained_at_s"] == drained
        assert out.drained_at_s == drained and drained <= out.t_end_s < drained + 1.0     # the run ended at the drain
        assert meta["outcome"]["sessions_completed"] == 12 and meta["outcome"]["requests_cancelled"] == 0
        assert (pd.to_numeric(ses["t_end"]).max()) <= drained + 1e-6                  # nothing outlived the drain
        assert meta["time_convention"] and meta["duration_s_configured"] == 40.0
    assert (su["arrival_s"] == 0.0).all() and (sc["arrival_s"] == 0.0).all()            # all released together at t_s
    assert mc["drained_at_s"] > mu["drained_at_s"]                                      # the cap costs makespan here
    assert mc["outcome"]["gate"]["n_cap"] == 3 and mc["outcome"]["gate"]["max_active_seen"] == 3
    assert (sc["gate_wait_s"] > 0).sum() >= 5 and (su["gate_wait_s"] == 0).all()
    # common random numbers: the capped and uncapped plans, and every turn-1 prompt, are identical
    assert pu.equals(pc)
    assert su[["sid", "n_turns", "arrival_s"]].equals(sc[["sid", "n_turns", "arrival_s"]])
    h1u = ru[ru["turn"] == 1].sort_values("sid")["prompt_hash"].tolist()
    h1c = rc[rc["turn"] == 1].sort_values("sid")["prompt_hash"].tolist()
    assert h1u == h1c and len(h1u) == 12


def test_duration_is_still_a_hard_cap_and_drained_at_is_then_null(tmp_path):
    raw = _batch(n=6, run={"duration_s": 1.0, "end_when_drained": True},
                 workload={"mean_turns": 50, "max_turns": 50, "tool_time_mean_s": 0.2})
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    _, ses, _, meta = load(out)
    assert meta["drained_at_s"] is None and meta["outcome"]["drained_at_s"] is None and out.drained_at_s is None
    assert 0.95 <= meta["outcome"]["t_end_s"] < 1.6 and (ses["status"] != "completed").any()


def test_end_when_drained_with_an_open_kind_ends_after_the_last_arrival(tmp_path):
    raw = make_raw(arrivals={"kind": "constant", "rate": 3.0, "burst": None}, run={"duration_s": 30.0, "end_when_drained": True},
                   workload={"mean_turns": 2, "max_turns": 3, "tool_time_mean_s": 0.1})
    raw["arrivals"]["rate"] = 0.0                      # no base arrivals ...
    raw["arrivals"]["burst"] = {"n": 5, "t_s": 0.5, "width_s": 0.5}                       # ... only a burst: a finite plan
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    _, ses, _, meta = load(out)
    assert len(ses) == 5 and (ses["status"] == "completed").all()
    assert 1.0 < meta["drained_at_s"] < 10.0


# ------------------------------------------------------------------------------------------------ F3 / X2 end to end
@pytest.fixture(scope="module")
def x2_closed(tmp_path_factory):
    root = tmp_path_factory.mktemp("x2")
    raw = make_raw(arrivals={"kind": "closed", "closed_n": 4}, run={"duration_s": 5.0},
                   workload={"mean_turns": 50, "max_turns": 50, "tool_time_mean_s": 0.15,
                             "context_reset": _reset(first_s=1.5, period_s=2.0, pause_s=0.5)})
    out, truth = run_gen(raw, MockConfig(**FAST), root)
    return out, truth, raw


def test_x2_two_resets_are_logged_and_their_pause_is_respected(x2_closed):
    out, _, raw = x2_closed
    req, ses, plan, meta = load(out)
    ev = pd.read_csv(out.out_dir / "context_resets.csv")
    assert list(ev.columns) == ["k", "t_r", "t_actual_s", "pause_s", "sessions_reset", "context_tokens_invalidated",
                               "drain_s"]
    assert ev["t_r"].tolist() == [1.5, 3.5] and (ev["pause_s"] == 0.5).all()          # 1.5, 3.5 < 5.0 (5.5 is past the run)
    assert (ev["t_actual_s"] >= ev["t_r"]).all() and (ev["t_actual_s"] - ev["t_r"] < 0.2).all()
    assert (ev["sessions_reset"] == 4).all()                                          # a closed population of 4: all alive
    assert (ev["context_tokens_invalidated"] > 0).all()
    # no NEW request is sent in [t_r, t_r + pause_s); requests in flight at t_r run to completion
    for t_a in ev["t_actual_s"]:            # a send before the controller task woke (t_actual_s) is legitimately in flight
        assert not ((req["t_send"] >= t_a + 0.01) & (req["t_send"] < t_a + 0.5)).any()
    assert (req["reset_wait_s"] > 0).any() and (req["reset_wait_s"] <= 0.5 + 0.05).all()
    waited = req[req["reset_wait_s"] > 0]
    assert (waited["t_send"] >= ev["t_actual_s"].iloc[0] + 0.5 - 1e-6).all()
    o = meta["outcome"]["context_reset"]
    assert meta["context_reset"]["reset_times_s"] == [1.5, 3.5] and o["n_events"] == 2 == o["n_events_planned"]
    assert o["sessions_reset_total"] == 8
    assert o["turns_sent_with_remapped_context"] == int(req["ctx_remapped"].sum()) > 0   # counted per turn sent
    assert o["turns_sent_after_first_remap"] == int((req["ctx_epoch"] > 0).sum())
    assert "context_reset" in (out.out_dir / "events.log").read_text()


def test_x2_remapped_turns_miss_completely_and_lengths_are_unchanged(x2_closed):
    out, _, raw = x2_closed
    req = load(out)[0]
    req = req[req["status"] == "ok"]
    w = raw["workload"]
    L0, D, d = w["initial_context_tokens"], w["new_prompt_tokens"], w["decode_tokens"]
    assert (req["prompt_tokens_client"] == L0 + (req["turn"] - 1) * (D + d)).all()    # every per-turn count is the no-reset plan's
    assert (req["prompt_tokens"] == req["prompt_tokens_client"]).all() and (req["completion_tokens"] == d).all()
    rm = req[req["ctx_remapped"] == 1]
    assert len(rm) >= 6 and (rm["turn"] >= 2).all()
    assert (rm["cached_tokens"] <= 1).all()                                           # shares no prefix with anything cached
    nxt = req[(req["ctx_epoch"] > 0) & (req["ctx_remapped"] == 0)]
    assert len(nxt) > 4
    assert ((nxt["prompt_tokens"] - nxt["cached_tokens"]) == D).all()                 # the rebuilt prefix hits again
    # sessions untouched by a reset keep hitting: turns before the first reset and never remapped
    pre = req[(req["ctx_epoch"] == 0) & (req["turn"] >= 2)]
    assert ((pre["prompt_tokens"] - pre["cached_tokens"]) == D).all()


def test_sessions_arriving_after_the_last_reset_are_unaffected(tmp_path):
    raw = make_raw(arrivals={"kind": "constant", "rate": 4.0}, run={"duration_s": 5.0},
                   workload={"mean_turns": 8, "max_turns": 8, "tool_time_mean_s": 0.2,
                             "context_reset": _reset(first_s=1.0, period_s=1.5, pause_s=0.2)})
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    req, ses, plan, meta = load(out)
    ev = pd.read_csv(out.out_dir / "context_resets.csv")
    last = ev["t_actual_s"].max()
    late = set(ses[ses["arrival_s"] > last]["sid"])
    first = set(ses[ses["arrival_s"] < ev["t_r"].iloc[0]]["sid"])
    assert len(late) >= 3 and len(first) >= 2
    assert (req[req["sid"].isin(late)]["ctx_epoch"] == 0).all() and (req[req["sid"].isin(late)]["ctx_remapped"] == 0).all()
    assert (req[req["sid"].isin(first)]["ctx_epoch"] > 0).any()                       # early sessions were hit
    # a session that arrived between two resets is hit by the later one only
    mid = set(ses[(ses["arrival_s"] > ev["t_actual_s"].iloc[0]) & (ses["arrival_s"] < ev["t_actual_s"].iloc[1])]["sid"])
    assert mid and req[req["sid"].isin(mid)]["ctx_epoch"].max() <= len(ev) - 1


def test_resets_work_with_a_batch_and_a_gate(tmp_path):
    raw = _batch(n=8, run={"duration_s": 6.0}, gate={"n_cap": 3},
                 workload={"mean_turns": 10, "max_turns": 10, "tool_time_mean_s": 0.15,
                           "context_reset": _reset(first_s=1.0, period_s=2.0, pause_s=0.4)})
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    req, ses, _, meta = load(out)
    ev = pd.read_csv(out.out_dir / "context_resets.csv")
    assert len(ev) == 3 and 4 <= ev["sessions_reset"].iloc[0] <= 8                        # gated sessions are alive too
    assert meta["outcome"]["abort_reason"] is None
    for t_a in ev["t_actual_s"]:
        assert not ((req["t_send"] >= t_a + 0.01) & (req["t_send"] < t_a + 0.4)).any()


def test_pause_larger_than_the_think_time_still_lets_every_request_through(tmp_path):
    raw = make_raw(arrivals={"kind": "ramp", "ramp": [[0, 2.0], [5, 4.0]]}, run={"duration_s": 4.0},
                   workload={"mean_turns": 5, "max_turns": 5, "tool_time_mean_s": 0.05,
                             "context_reset": _reset(first_s=0.5, period_s=1.0, pause_s=0.9)})
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    req = load(out)[0]
    ev = pd.read_csv(out.out_dir / "context_resets.csv")
    assert len(ev) == 4 and (req["status"] == "ok").sum() > 20
    for t_a in ev["t_actual_s"]:
        assert not ((req["t_send"] >= t_a + 0.01) & (req["t_send"] < t_a + 0.9)).any()


def _slow_x2(tmp_path, in_flight):
    slow = dict(FAST, fixed_s=0.4)                                        # a request lasts ~0.4 s: many are in flight at t_r
    raw = make_raw(arrivals={"kind": "closed", "closed_n": 6}, run={"duration_s": 5.0},
                   workload={"mean_turns": 50, "max_turns": 50, "tool_time_mean_s": 0.05,
                             "context_reset": _reset(first_s=1.5, period_s=2.0, pause_s=0.5, in_flight=in_flight)})
    out, _ = run_gen(raw, MockConfig(**slow), tmp_path)
    return out, load(out)[0], pd.read_csv(out.out_dir / "context_resets.csv")


def test_drain_pauses_the_engine_run_on_does_not(tmp_path):
    out, req, ev = _slow_x2(tmp_path / "d", "drain")
    assert json.loads((out.out_dir / "meta.json").read_text())["context_reset"]["in_flight"] == "drain"
    assert (ev["drain_s"] > 0).all()
    for _, e in ev.iterrows():
        a = e["t_actual_s"] + e["drain_s"]                                # the engine is idle in [a, a + pause_s)
        assert not ((req["t_send"] < a + e["pause_s"] - 1e-3) & (req["t_complete"] > a + 1e-3)).any()
        assert not ((req["t_send"] >= e["t_r"]) & (req["t_send"] < a + e["pause_s"] - 1e-3)).any()
    out2, req2, ev2 = _slow_x2(tmp_path / "r", "run_on")
    assert (ev2["drain_s"] == 0).all()
    assert any(((req2["t_send"] < e["t_r"]) & (req2["t_complete"] > e["t_r"] + 0.05)).any() for _, e in ev2.iterrows())


def test_in_flight_is_validated():
    with pytest.raises(ValueError, match="in_flight"):
        _cfg(workload={"context_reset": _reset(in_flight="abort")}, run={"duration_s": 8.0})


# ------------------------------------------------------------------------------------------------ the options unset
def test_nothing_changes_when_the_options_are_unset(tmp_path):
    raw = make_raw(arrivals={"kind": "constant", "rate": 5.0}, run={"duration_s": 2.0})
    out, _ = run_gen(raw, MockConfig(**FAST), tmp_path)
    d = out.out_dir
    assert list(pd.read_csv(d / "requests.csv").columns) == REQ_FIELDS
    assert not (d / "context_resets.csv").exists()
    meta = json.loads((d / "meta.json").read_text())
    for k in ("end_when_drained", "drained_at_s", "context_reset"):
        assert k not in meta
    assert "drained_at_s" not in meta["outcome"] and "context_reset" not in meta["outcome"]
    assert out.drained_at_s is None


def test_plan_cli_handles_a_batch_config(tmp_path, capsys):
    p = tmp_path / "b.yaml"
    p.write_text(yaml.safe_dump(_batch(n=17, run={"duration_s": 30.0})))
    assert cli_main(["plan", "--config", str(p)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kind"] == "batch" and out["n_sessions"] == 17


# ------------------------------------------------------------------------------------------------ F5: the shipped configs
def test_explore_configs_validate_and_have_the_registered_shape():
    d = REPO / "configs" / "icml_explore"
    x1, raw1 = load_config(d / "x1_batch.yaml")
    mirror, _ = load_config(REPO / "configs" / "agentload_e2_mirror_k20.yaml")
    burst, _ = load_config(REPO / "configs" / "agentload_e2_burst.yaml")
    assert (x1.arrivals.kind, x1.arrivals.batch.n, x1.arrivals.batch.t_s, x1.arrivals.batch.width_s) == ("batch", 256, 0.0, 0.0)
    assert x1.run.end_when_drained is True and x1.run.duration_s == 7200 and x1.gate.n_cap is None
    assert (x1.workload.mean_turns, x1.workload.max_turns) == (1000, 20) and x1.workload.context_reset is None
    for cls in ("server", "workload"):                                     # all else as the MIRROR / E2 workload
        a, b = getattr(x1, cls), getattr(mirror, cls)
        assert a == b, cls
    assert x1.run.seed == burst.run.seed and x1.canary == burst.canary and x1.metrics == burst.metrics
    assert next(iter(raw1)) == "research_question"
    x2, raw2 = load_config(d / "x2_closed_reset.yaml")
    closed, _ = load_config(REPO / "configs" / "agentload_c_closed.yaml")
    cr = x2.workload.context_reset
    assert (x2.arrivals.kind, x2.arrivals.closed_n, x2.run.duration_s) == ("closed", 64, 3300)
    assert (cr.first_s, cr.period_s, cr.pause_s, cr.until_s) == (1200.0, 300.0, 20.0, None) and cr.in_flight == "drain"
    assert x2.server == closed.server
    from dataclasses import replace
    assert replace(x2.workload, context_reset=None) == closed.workload                   # the standard workload otherwise
    assert context_reset_times(cr, x2.run.duration_s) == [1200.0, 1500.0, 1800.0, 2100.0, 2400.0, 2700.0, 3000.0]
    assert next(iter(raw2)) == "research_question"


def test_repo_dir_is_the_parent_of_configs_for_nested_configs_too(tmp_path):
    from agentload.cli import _repo_dir
    assert _repo_dir(str(REPO / "configs" / "agentload_c_closed.yaml")) == REPO
    assert _repo_dir(str(REPO / "configs" / "icml_explore" / "x1_batch.yaml")) == REPO
    assert _repo_dir(str(tmp_path / "c.yaml")) == tmp_path.parent                            # no configs/ above: as before
