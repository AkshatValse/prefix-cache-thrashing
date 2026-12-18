"""workload.classes (FLEET, paper_icml/fleet_2026-12-03/SPEC.md Sec. 1.2, 2, 3): config validation, the class draw and its shares,
the plan's independence of the gate (and of anything but the session's identity), the per-turn tuples of a law class, and a mixed
law + replay run against the mock server end to end. The default path's byte identity is tests/test_fleet_default_path.py."""
from __future__ import annotations

import asyncio
import copy
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import pytest

from agentload.client import LoadGenerator, write_plan_csv
from agentload.config import config_from_dict
from agentload.mock_server import MockConfig, MockServer
from agentload.runmeta import new_result_dir
from agentload.workload import (S_CLASS, ContentGen, build_open_plan, class_draw, effective_mean_turns, make_closed_session,
                                make_rng, prompt_len, resolve_classes, session_decode_len, session_prompt_len, session_spec)

REPO = Path(__file__).resolve().parents[1]

BASE = {
    "research_question": "fleet classes test",
    "server": {"base_url": "http://127.0.0.1:1", "model": "mock", "request_timeout_s": 30,
               "extra_body": {"ignore_eos": True}, "request_token_ids": True},
    "workload": {"prompt_mode": "tokens", "initial_context_tokens": 100, "new_prompt_tokens": 30, "decode_tokens": 6,
                 "mean_turns": 3, "max_turns": 6, "tool_time_mean_s": 0.02, "tool_time_dist": "exp", "output_feedback": "auto"},
    "arrivals": {"kind": "constant", "rate": 0.5, "burst": {"n": 40, "t_s": 300.0, "width_s": 60.0}},
    "run": {"duration_s": 2000.0, "seed": 7, "max_inflight": 500, "max_errors": 50, "preflight_wait_s": 5},
    "metrics": {"enabled": False},
    "meta": {"hardware": "test", "engine_label": "mock-test"},
    "output": {"root": "results", "name": "fleet_classes"},
}


def write_table(path: Path, trajs) -> str:
    """A small replay table: trajs = [[(prompt, decode, append, tool), ...], ...] (append/tool None on the last turn)."""
    lines = ["traj_id,turn,prompt_tokens,decode_tokens,append_after,tool_after_s"]
    for j, tr in enumerate(trajs):
        for t, (p, d, a, z) in enumerate(tr):
            lines.append(f"{j},{t},{p},{d},{'' if a is None else a},{'' if z is None else z}")
    data = ("\n".join(lines) + "\n").encode("ascii")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


SMALL_TRAJS = [
    [(50, 4, 10, 0.01), (64, 5, 7, 0.02), (76, 3, None, None)],
    [(80, 6, None, None)],
    [(40, 2, 3, 0.015), (45, 7, None, None)],
]


@pytest.fixture
def small_table(tmp_path):
    p = tmp_path / "small_replay.csv"
    return str(p), write_table(p, SMALL_TRAJS)


def mixed_raw(table, sha, shares=(0.6, 0.4)):
    raw = copy.deepcopy(BASE)
    raw["workload"]["classes"] = [
        {"name": "chat", "share": shares[0], "kind": "law",
         "law": {"initial_context_tokens": 70, "new_prompt_tokens": 20, "decode_tokens": 4, "mean_turns": 2.0, "max_turns": 5}},
        {"name": "swe", "share": shares[1], "kind": "replay", "replay": {"table": table, "sha256": sha}}]
    return raw


# ---------------------------------------------------------------- config
def test_config_without_classes_is_the_old_workload():
    cfg = config_from_dict(copy.deepcopy(BASE))
    assert cfg.workload.classes == [] and cfg.workload.burst_class is None and cfg.workload.kind == "law"
    assert resolve_classes(cfg.workload) is None


@pytest.mark.parametrize("mutate, err", [
    (lambda w: w["classes"][0].update(share=0.5), "sum to 1"),
    (lambda w: w["classes"][0].update(share=0.0), "share"),
    (lambda w: w["classes"][1].update(name="chat"), "unique"),
    (lambda w: w["classes"][0].update(name="bad name"), "name"),
    (lambda w: w["classes"][0]["law"].update(bogus=1), "unknown law key"),
    (lambda w: w["classes"][0]["law"].update(tool_time_dist="gamma"), "tool_time_dist"),
    (lambda w: w["classes"][0]["law"].update(mean_turns=0.5), "mean_turns"),
    (lambda w: w["classes"][0]["law"].update(decode_tokens=0), "decode_tokens"),
    (lambda w: w["classes"][0].update(replay={"table": "x.csv", "sha256": "0" * 64}), "forbids replay"),
    (lambda w: w["classes"][1].update(law={"decode_tokens": 3}), "forbids law"),
    (lambda w: w["classes"][1].update(replay=None), "requires replay"),
    (lambda w: w["classes"][1].update(replay={"table": "x.csv", "sha256": "abc"}), "sha256"),
    (lambda w: w["classes"][1].update(kind="mix"), "kind"),
    (lambda w: w.update(burst_class="nope"), "burst_class"),
    (lambda w: w.update(prompt_mode="text", allow_text_mode=True), "prompt_mode=tokens"),
    (lambda w: w.update(treatment={"max_turns": 2, "schedule": [[0, 0.5]]}), "treatment"),
    (lambda w: w.update(kind="replay", replay={"table": "x.csv", "sha256": "0" * 64}), "refused with workload.classes"),
])
def test_class_config_refusals(mutate, err):
    raw = mixed_raw("x.csv", "0" * 64)
    mutate(raw["workload"])
    with pytest.raises((ValueError, KeyError), match=err):
        config_from_dict(raw)


def test_burst_class_needs_classes():
    raw = copy.deepcopy(BASE)
    raw["workload"]["burst_class"] = "chat"
    with pytest.raises(ValueError, match="needs workload.classes"):
        config_from_dict(raw)


def test_unknown_class_key_is_refused():
    raw = mixed_raw("x.csv", "0" * 64)
    raw["workload"]["classes"][0]["weight"] = 1
    with pytest.raises(KeyError, match="unknown config key"):
        config_from_dict(raw)


# ---------------------------------------------------------------- the draw
def test_class_draw_is_the_specified_uniform():
    shares = [0.2, 0.3, 0.5]
    for origin, o in (("base", 0), ("burst", 1), ("closed", 2)):
        for idx in range(50):
            u = make_rng(11, S_CLASS, o, idx).random()
            k = class_draw(11, origin, idx, shares)
            cum = [0.2, 0.5, 1.0]
            assert k == next(i for i, c in enumerate(cum) if u < c)


def test_class_shares_come_out_as_configured(small_table):
    table, sha = small_table
    raw = mixed_raw(table, sha)
    raw["workload"]["classes"].insert(0, {"name": "tiny", "share": 0.15, "kind": "law", "law": {"max_turns": 2}})
    raw["workload"]["classes"][1]["share"] = 0.45
    raw["arrivals"] = {"kind": "batch", "batch": {"n": 8000, "t_s": 0.0, "width_s": 100.0}}
    cfg = config_from_dict(raw)
    plan = build_open_plan(3, cfg.workload, cfg.arrivals, 2000.0, None, [])
    n = len(plan)
    for c in cfg.workload.classes:
        p_hat = sum(sp.session_class == c.name for sp in plan) / n
        assert abs(p_hat - c.share) < 4.5 * math.sqrt(c.share * (1 - c.share) / n), (c.name, p_hat)


def test_burst_class_takes_every_burst_session_and_draws_nothing_for_them(small_table):
    table, sha = small_table
    raw = mixed_raw(table, sha)
    raw["workload"]["burst_class"] = "swe"
    cfg = config_from_dict(raw)
    plan = build_open_plan(5, cfg.workload, cfg.arrivals, 2000.0, 0.5, [])
    burst = [sp for sp in plan if sp.origin == "burst"]
    assert len(burst) == 40 and all(sp.session_class == "swe" for sp in burst)
    base = [sp for sp in plan if sp.origin == "base"]
    assert {sp.session_class for sp in base} == {"chat", "swe"}
    raw2 = mixed_raw(table, sha)                         # without burst_class the base sessions keep their classes
    plan2 = build_open_plan(5, config_from_dict(raw2).workload, cfg.arrivals, 2000.0, 0.5, [])
    assert [sp for sp in plan2 if sp.origin == "base"] == base


# ---------------------------------------------------------------- the plan of a class session
def test_law_class_plan_carries_its_lengths_and_the_session_spec_of_its_law(small_table):
    table, sha = small_table
    cfg = config_from_dict(mixed_raw(table, sha))
    cls = {c.name: c for c in resolve_classes(cfg.workload)}
    plan = build_open_plan(9, cfg.workload, cfg.arrivals, 2000.0, 0.5, [])
    chat = [sp for sp in plan if sp.session_class == "chat"]
    swe = [sp for sp in plan if sp.session_class == "swe"]
    assert chat and swe
    w = cls["chat"].wl
    assert (w.initial_context_tokens, w.new_prompt_tokens, w.decode_tokens, w.max_turns) == (70, 20, 4, 5)
    assert w.tool_time_mean_s == cfg.workload.tool_time_mean_s          # unset law keys take the top-level values
    for sp in chat:
        assert (sp.n_turns, sp.tool_times_s) == session_spec(9, sp.origin, sp.idx, w)
        assert sp.prompt_tokens == tuple(prompt_len(w, t) for t in range(1, sp.n_turns + 1))
        assert sp.decode_tokens == (4,) * sp.n_turns and sp.append_tokens == (20,) * (sp.n_turns - 1)
        assert sp.traj_id is None
    for sp in swe:
        tr = SMALL_TRAJS[sp.traj_id]
        assert sp.n_turns == len(tr) and sp.prompt_tokens == tuple(r[0] for r in tr)
        assert sp.decode_tokens == tuple(r[1] for r in tr) and sp.append_tokens == tuple(r[2] for r in tr[:-1])
        assert sp.tool_times_s == tuple(r[3] for r in tr[:-1])
    # content lengths follow the plan
    cg = ContentGen(9, cfg.workload)
    for sp in chat[:5] + swe[:5]:
        n = len(cg.initial(sp))
        for t in range(2, sp.n_turns + 1):
            n += len(cg.synthetic_output(sp, t - 1)) + len(cg.delta(sp, t))
            assert n == session_prompt_len(cfg.workload, sp, t)
        assert all(session_decode_len(cfg.workload, sp, t) == sp.decode_tokens[t - 1] for t in range(1, sp.n_turns + 1))


def test_a_class_equal_to_the_top_level_law_gives_the_default_specs():
    raw = copy.deepcopy(BASE)
    raw["workload"]["classes"] = [{"name": "same", "share": 1.0, "kind": "law"}]
    cfg = config_from_dict(raw)
    old = build_open_plan(4, config_from_dict(copy.deepcopy(BASE)).workload, cfg.arrivals, 2000.0, 0.5, [])
    new = build_open_plan(4, cfg.workload, cfg.arrivals, 2000.0, 0.5, [])
    assert [(p.sid, p.origin, p.idx, p.arrival_s, p.n_turns, p.tool_times_s) for p in old] == \
           [(p.sid, p.origin, p.idx, p.arrival_s, p.n_turns, p.tool_times_s) for p in new]
    assert effective_mean_turns(cfg.workload) == pytest.approx(effective_mean_turns(config_from_dict(copy.deepcopy(BASE)).workload))


def test_expected_turns_is_the_share_weighted_mean(small_table):
    table, sha = small_table
    cfg = config_from_dict(mixed_raw(table, sha))
    p = 1.0 / 2.0
    e_chat = (1 - (1 - p) ** 5) / p
    e_swe = (3 + 1 + 2) / 3
    assert effective_mean_turns(cfg.workload) == pytest.approx(0.6 * e_chat + 0.4 * e_swe)


def test_default_plan_has_no_class_fields():
    cfg = config_from_dict(copy.deepcopy(BASE))
    for seed in (0, 1, 2, 301):
        for sp in build_open_plan(seed, cfg.workload, cfg.arrivals, 2000.0, 0.5, []):
            assert sp.session_class is None and sp.traj_id is None and sp.prompt_tokens is None
            assert sp.decode_tokens is None and sp.append_tokens is None
    sp = make_closed_session(3, cfg.workload, 0, 0, 0.0)
    assert sp.session_class is None and sp.prompt_tokens is None


# ---------------------------------------------------------------- a seed's plan is common to every arm
def _plan_bytes(raw, tmp_path, tag) -> bytes:
    cfg = config_from_dict(raw)
    gen = LoadGenerator(cfg, raw, tmp_path, REPO)
    p = tmp_path / f"plan_{tag}.csv"
    write_plan_csv(p, gen.build_plan(), classes=True)
    return p.read_bytes()


def test_the_plan_of_a_seed_does_not_depend_on_gate_salt_or_burst(small_table, tmp_path):
    table, sha = small_table
    raw = mixed_raw(table, sha)
    ref = _plan_bytes(raw, tmp_path, "ref")
    variants = []
    r = copy.deepcopy(raw); r["gate"] = {"n_cap": 3}; variants.append(r)
    r = copy.deepcopy(raw); r["gate"] = {"n_cap": 3, "mode": "rescue", "t_on_s": 100.0, "pause_at_turns": True}
    r["meta"]["arm"] = "rescue"; variants.append(r)
    r = copy.deepcopy(raw); r["workload"]["content_salt"] = 17; variants.append(r)
    r = copy.deepcopy(raw); r["meta"]["arm"] = "capped"; variants.append(r)
    for i, v in enumerate(variants):
        assert _plan_bytes(v, tmp_path, str(i)) == ref, i
    # no burst: the burst arm's plan minus its burst sessions (sids re-ranked), every other field equal
    nb = copy.deepcopy(raw); nb["arrivals"]["burst"] = None
    cfg_b, cfg_n = config_from_dict(raw), config_from_dict(nb)
    pb = [sp for sp in build_open_plan(7, cfg_b.workload, cfg_b.arrivals, 2000.0, 0.5, []) if sp.origin == "base"]
    pn = build_open_plan(7, cfg_n.workload, cfg_n.arrivals, 2000.0, 0.5, [])
    strip = lambda sp: (sp.origin, sp.idx, sp.arrival_s, sp.n_turns, sp.tool_times_s, sp.session_class, sp.traj_id,
                        sp.prompt_tokens, sp.decode_tokens, sp.append_tokens)
    assert [strip(s) for s in pb] == [strip(s) for s in pn]


def test_plan_csv_columns_of_a_class_run(small_table, tmp_path):
    table, sha = small_table
    cfg = config_from_dict(mixed_raw(table, sha))
    plan = build_open_plan(7, cfg.workload, cfg.arrivals, 2000.0, 0.5, [])
    p = tmp_path / "plan.csv"
    write_plan_csv(p, plan)                              # None: decided from the plan
    rows = list(csv.DictReader(p.open()))
    assert list(rows[0]) == ["sid", "origin", "idx", "arrival_s", "n_turns", "tool_time_total_s", "session_class", "traj_id"]
    for r, sp in zip(rows, plan):
        assert r["session_class"] == sp.session_class
        assert r["traj_id"] == ("" if sp.traj_id is None else str(sp.traj_id))
        assert float(r["tool_time_total_s"]) == math.fsum(sp.tool_times_s)


# ---------------------------------------------------------------- end to end with the mock server
async def _mock_run(raw, root: Path):
    mc = MockConfig(kv_capacity_tokens=10_000_000, slots=16, fixed_s=0.001, per_uncached_token_s=1e-7, per_completion_token_s=1e-5)
    async with MockServer(mc) as srv:
        raw = copy.deepcopy(raw)
        raw["server"]["base_url"] = srv.url
        raw["output"]["root"] = str(root)
        cfg = config_from_dict(raw)
        out_dir = new_result_dir(cfg.output.root, cfg.output.name)
        gen = LoadGenerator(cfg, raw, out_dir, REPO)
        plan = gen.build_plan()
        write_plan_csv(out_dir / "plan.csv", plan, replay=gen.replay is not None, classes=gen.classes is not None)
        outcome = await gen.run(["test"], {"commit": "x", "dirty": False}, datetime.now(), plan)
    return out_dir, outcome, plan


@pytest.mark.parametrize("feedback", ["server", "synthetic"])
def test_mixed_law_and_replay_classes_run_end_to_end_on_the_mock(small_table, tmp_path, feedback):
    table, sha = small_table
    raw = mixed_raw(table, sha, shares=(0.5, 0.5))
    raw["arrivals"] = {"kind": "batch", "batch": {"n": 24, "t_s": 0.0, "width_s": 0.3}}
    raw["run"].update(duration_s=60.0, end_when_drained=True)
    raw["workload"]["output_feedback"] = feedback
    raw["server"]["request_token_ids"] = feedback == "server"
    od, oc, plan = asyncio.run(_mock_run(raw, tmp_path))
    assert oc.drained_at_s is not None
    by_sid = {sp.sid: sp for sp in plan}
    assert {sp.session_class for sp in plan} == {"chat", "swe"}
    reqs = list(csv.DictReader((od / "requests.csv").open()))
    assert list(reqs[0])[-1] == "session_class"
    assert len(reqs) == sum(sp.n_turns for sp in plan)
    for r in reqs:
        sp = by_sid[int(r["sid"])]
        assert r["status"] == "ok" and r["session_class"] == sp.session_class
        assert int(r["prompt_tokens_client"]) == session_prompt_len(None, sp, int(r["turn"]))
        assert int(r["prompt_tokens"]) == int(r["prompt_tokens_client"])
        assert int(r["completion_tokens"]) == sp.decode_tokens[int(r["turn"]) - 1]
    ses = list(csv.DictReader((od / "sessions.csv").open()))
    assert list(ses[0])[-2:] == ["session_class", "traj_id"]
    assert all(s["status"] == "completed" for s in ses)
    for s in ses:
        sp = by_sid[int(s["sid"])]
        assert s["session_class"] == sp.session_class and s["traj_id"] == ("" if sp.traj_id is None else str(sp.traj_id))
    pl = list(csv.DictReader((od / "plan.csv").open()))
    assert list(pl[0])[-2:] == ["session_class", "traj_id"]
    meta = json.loads((od / "meta.json").read_text())
    assert [c["name"] for c in meta["classes"]] == ["chat", "swe"]
    assert meta["classes"][0]["law"]["decode_tokens"] == 4 and meta["classes"][1]["sha256"] == sha
    assert meta["classes"][1]["n_trajectories"] == 3 and meta["burst_class"] is None and "class_stream" in meta
    assert "replay" not in meta
    oc_cls = meta["outcome"]["classes"]
    for name in ("chat", "swe"):
        ss = [sp for sp in plan if sp.session_class == name]
        assert oc_cls[name] == {"sessions_started": len(ss), "sessions_completed": len(ss),
                                "turns_completed": sum(sp.n_turns for sp in ss)}
    assert meta["expected_turns_per_session"] == pytest.approx(effective_mean_turns(config_from_dict(raw).workload))


def test_a_replay_class_with_a_wrong_hash_is_refused_before_the_run(small_table, tmp_path):
    table, sha = small_table
    raw = mixed_raw(table, "f" * 64)
    cfg = config_from_dict(raw)
    with pytest.raises(ValueError, match="sha256"):
        LoadGenerator(cfg, raw, tmp_path, REPO)


def test_cli_plan_reports_classes(small_table, tmp_path, capsys):
    import yaml
    from agentload import cli as A_cli
    table, sha = small_table
    raw = mixed_raw(table, sha)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    A_cli.main(["plan", "--config", str(p)])
    out = json.loads(capsys.readouterr().out)
    assert set(out["classes"]) == {"chat", "swe"}
    assert sum(v["n_sessions"] for v in out["classes"].values()) == out["n_sessions"]
    assert sum(v["all_miss_prompt_tokens_total"] for v in out["classes"].values()) == out["all_miss_prompt_tokens_total"]
    assert out["max_prompt_tokens"] == max(prompt_len(resolve_classes(config_from_dict(raw).workload)[0].wl, 5), 80)
