"""The replay path ported from icml/trace-replay (paper_icml/fleet_2026-12-03/SPEC.md Sec. 4): workload.kind replay with a table
checked by sha256, the table copied byte for byte, the plan / content / request lengths from the table, the replay log columns and
meta block, and the refusals."""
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
from agentload.workload import (ContentGen, build_open_plan, effective_mean_turns, load_replay_table, make_closed_session,
                                parse_replay_table, replay_draw, replay_table_of, session_prompt_len)

from test_fleet_classes import BASE, SMALL_TRAJS, write_table

REPO = Path(__file__).resolve().parents[1]
TABLE = "paper_icml/trace_2026-11-30/table/mswe_v2_replay.csv"
TABLE_SHA = "467a0001c78a8a852a21528f43ad2acc53e086f81d3dcc48a77ab3b267384376"


def replay_raw(table=TABLE, sha=TABLE_SHA):
    raw = copy.deepcopy(BASE)
    raw["workload"]["kind"] = "replay"
    raw["workload"]["replay"] = {"table": table, "sha256": sha}
    return raw


def test_the_table_is_the_trace_replay_copy():
    data = (REPO / TABLE).read_bytes()
    assert hashlib.sha256(data).hexdigest() == TABLE_SHA
    assert (REPO / "paper_icml/trace_2026-11-30/table/mswe_v2_replay.sha256").read_text().split()[0] == TABLE_SHA
    for f in ("build_summary.json", "build_replay_table.py"):
        assert (REPO / "paper_icml/trace_2026-11-30/table" / f).is_file()


def test_replay_plan_follows_the_table():
    cfg = config_from_dict(replay_raw())
    tab = replay_table_of(cfg.workload)
    assert tab is not None and tab.sha256 == TABLE_SHA and tab.n_traj > 0
    assert effective_mean_turns(cfg.workload) == tab.mean_turns
    plan = build_open_plan(301, cfg.workload, cfg.arrivals, 2000.0, 0.5, [])
    assert plan
    for sp in plan:
        j = replay_draw(301, sp.origin, sp.idx, tab.n_traj)
        assert sp.traj_id == j and sp.n_turns == len(tab.prompt[j]) and sp.tool_times_s == tab.tool[j]
        assert sp.prompt_tokens == tab.prompt[j] and sp.decode_tokens == tab.decode[j] and sp.append_tokens == tab.append[j]
        assert sp.session_class is None
    sp = make_closed_session(3, cfg.workload, 0, 5, 0.0)
    assert sp.traj_id == replay_draw(3, "closed", 5, tab.n_traj)


def test_replay_plan_csv_has_traj_id_and_fsum(tmp_path):
    cfg = config_from_dict(replay_raw())
    plan = build_open_plan(1, cfg.workload, cfg.arrivals, 2000.0, 0.5, [])
    p = tmp_path / "plan.csv"
    write_plan_csv(p, plan)
    rows = list(csv.DictReader(p.open()))
    assert list(rows[0]) == ["sid", "origin", "idx", "arrival_s", "n_turns", "tool_time_total_s", "traj_id"]
    assert all(r["traj_id"] == str(sp.traj_id) and float(r["tool_time_total_s"]) == math.fsum(sp.tool_times_s)
               for r, sp in zip(rows, plan))
    write_plan_csv(p, [], replay=True)                   # an empty (closed) plan keeps the replay header when asked
    assert p.read_text().splitlines()[0].endswith(",traj_id")


@pytest.mark.parametrize("mutate, err", [
    (lambda w: w.update(replay=None), "requires workload.replay"),
    (lambda w: w["replay"].update(sha256="ABC"), "sha256"),
    (lambda w: w["replay"].update(table=" "), "table"),
    (lambda w: w.update(kind="trace"), "law|replay"),
    (lambda w: w.update(kind="law"), "only for workload.kind=replay"),
    (lambda w: w.update(prompt_mode="text", allow_text_mode=True), "prompt_mode=tokens"),
    (lambda w: w.update(treatment={"max_turns": 2, "schedule": [[0, 0.5]]}), "treatment"),
])
def test_replay_config_refusals(mutate, err):
    raw = replay_raw()
    mutate(raw["workload"])
    with pytest.raises((ValueError, KeyError), match=err):
        config_from_dict(raw)


def test_a_table_with_another_hash_is_refused(tmp_path):
    cfg = config_from_dict(replay_raw(sha="0" * 64))
    with pytest.raises(ValueError, match="refusing the table"):
        replay_table_of(cfg.workload)
    with pytest.raises(ValueError, match="refusing the table"):
        LoadGenerator(cfg, replay_raw(sha="0" * 64), tmp_path, REPO)


def test_parse_is_strict():
    good = b"traj_id,turn,prompt_tokens,decode_tokens,append_after,tool_after_s\n0,0,10,2,3,0.5\n0,1,15,2,,\n"
    P, D, A, Z = parse_replay_table(good)
    assert P == ((10, 15),) and D == ((2, 2),) and A == ((3,),) and Z == ((0.5,),)
    with pytest.raises(ValueError, match="grow"):
        parse_replay_table(good.replace(b"0,1,15", b"0,1,16"))
    with pytest.raises(ValueError, match="last turn"):
        parse_replay_table(good.replace(b"0,1,15,2,,", b"0,1,15,2,1,0.1"))
    with pytest.raises(ValueError, match="header"):
        parse_replay_table(b"a,b\n")


def test_replay_run_on_the_mock_end_to_end(tmp_path):
    table = tmp_path / "t.csv"
    sha = write_table(table, SMALL_TRAJS)
    raw = replay_raw(str(table), sha)
    raw["arrivals"] = {"kind": "batch", "batch": {"n": 12, "t_s": 0.0, "width_s": 0.2}}
    raw["run"].update(duration_s=60.0, end_when_drained=True)
    raw["workload"]["output_feedback"] = "server"

    async def go():
        mc = MockConfig(kv_capacity_tokens=10_000_000, slots=16, fixed_s=0.001, per_uncached_token_s=1e-7,
                        per_completion_token_s=1e-5)
        async with MockServer(mc) as srv:
            r = copy.deepcopy(raw)
            r["server"]["base_url"] = srv.url
            r["output"]["root"] = str(tmp_path / "out")
            cfg = config_from_dict(r)
            od = new_result_dir(cfg.output.root, cfg.output.name)
            gen = LoadGenerator(cfg, r, od, REPO)
            plan = gen.build_plan()
            write_plan_csv(od / "plan.csv", plan, replay=True)
            oc = await gen.run(["test"], {"commit": "x", "dirty": False}, datetime.now(), plan)
        return od, oc, plan

    od, oc, plan = asyncio.run(go())
    assert oc.drained_at_s is not None
    by_sid = {sp.sid: sp for sp in plan}
    reqs = list(csv.DictReader((od / "requests.csv").open()))
    assert "session_class" not in reqs[0]
    for r in reqs:
        sp = by_sid[int(r["sid"])]
        assert r["status"] == "ok"
        assert int(r["prompt_tokens_client"]) == session_prompt_len(None, sp, int(r["turn"]))
        assert int(r["completion_tokens"]) == sp.decode_tokens[int(r["turn"]) - 1]
    ses = list(csv.DictReader((od / "sessions.csv").open()))
    assert list(ses[0])[-1] == "traj_id" and "session_class" not in ses[0]
    meta = json.loads((od / "meta.json").read_text())
    assert meta["replay"]["sha256"] == sha and meta["replay"]["n_trajectories"] == 3
    assert meta["expected_turns_per_session"] == pytest.approx(2.0)
    assert "classes" not in meta


def test_cli_plan_reports_the_replay_table(capsys, tmp_path):
    import yaml
    from agentload import cli as A_cli
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(replay_raw()))
    A_cli.main(["plan", "--config", str(p)])
    out = json.loads(capsys.readouterr().out)
    tab = load_replay_table(config_from_dict(replay_raw()).workload.replay)
    assert out["replay"]["sha256"] == TABLE_SHA and out["max_prompt_tokens"] == tab.max_prompt_tokens
