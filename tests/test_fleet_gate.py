"""Fleet gates (FLEET, paper_icml/fleet_2026-12-03/SPEC.md Sec. 1.3, 8): the SessionGate helpers a per-engine move uses
(``can_admit_now``, ``take_now``) on a fake clock, the client's move step under per-engine gates (the slot moves with the home, only
to an engine that admits at once), and the routes.csv record of a move. The end-to-end per_engine run (caps never exceeded) is in
tests/test_fleet_router_e2e.py."""
from __future__ import annotations

import asyncio
import copy
import csv

import pytest

from agentload.client import ROUTE_FIELDS, CsvLog, LoadGenerator, SessionState
from agentload.config import config_from_dict
from agentload.gate import SessionGate
from agentload.workload import SessionPlan
from test_fleet_router import BASE, fleet, raw_with
from conftest import REPO


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def sp(idx, origin="base"):
    return SessionPlan(sid=idx, origin=origin, idx=idx, arrival_s=0.0, n_turns=3, tool_times_s=(0.1, 0.1))


def test_can_admit_now_and_take_now_on_a_fake_clock():
    async def go():
        clock = FakeClock()
        g = SessionGate(2, clock)
        assert g.can_admit_now()
        assert await g.acquire() == 0.0
        g.take_now()                                   # a moved-in session: counted, not admitted
        assert g.active == 2 and g.n_admitted == 1 and g.n_moved_in == 1 and g.max_active_seen == 2
        assert not g.can_admit_now()
        with pytest.raises(RuntimeError):
            g.take_now()
        clock.t = 1.0
        t = asyncio.get_running_loop().create_task(g.acquire())
        await asyncio.sleep(0)
        assert g.waiting_new == 1
        clock.t = 3.5
        g.release()                                    # handed to the waiter: still full, and a waiter blocks take_now
        assert await t == 2.5
        assert g.active == 2 and not g.can_admit_now()
        g.release()
        assert g.can_admit_now() and g.active == 1
    asyncio.run(go())


def test_uncapped_gate_always_admits_now():
    g = SessionGate(None, FakeClock())
    for _ in range(50):
        assert g.can_admit_now()
        g.take_now()
    assert g.active == 50


def _gen(tmp_path, fl, **sections):
    raw = raw_with(fl, **sections)
    cfg = config_from_dict(raw)
    out = tmp_path / "run"
    out.mkdir()
    gen = LoadGenerator(cfg, raw, out, REPO)
    clock = FakeClock()
    gen.now = clock                                    # the move step reads the clock only for routes.csv
    gen.route_log = CsvLog(out / "routes.csv", ROUTE_FIELDS)
    return gen, clock, out


def _routes(out):
    with open(out / "routes.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def test_per_engine_move_carries_the_slot_and_only_to_an_engine_that_admits_now(tmp_path):
    async def go():
        gen, clock, out = _gen(tmp_path, fleet(policy="sticky_escape", gate="per_engine", caps=[1, 1, 2, 1],
                                               rates=[100.0] * 4, abs_gap_s=1.0))
        gates = gen.engine_gates
        for g in gates:
            g._now = clock
        # four sessions: s0 holds e0's slot, s1 holds e1's, s3 holds e3's; e2 has 1 of 2
        for home in (0, 1, 2, 3):
            await gates[home].acquire()
        states = {i: SessionState(plan=sp(i)) for i in range(4)}
        gen.engines[0].outstanding_tokens = 10000           # e0: 100 s
        gen.engines[1].outstanding_tokens = 0               # e1: 0 s but full
        gen.engines[2].outstanding_tokens = 50              # e2: 0.5 s with a free slot
        gen.engines[3].outstanding_tokens = 0               # e3: 0 s but full
        clock.t = 12.5
        home, slot, moved = gen._maybe_move(sp(0), states[0], 0, 2, 0)
        assert (home, slot, moved) == (2, 2, 1)
        assert gates[0].active == 0 and gates[2].active == 2 and gates[2].max_active_seen == 2
        assert states[0].n_moves == 1 and states[0].home == 2 and states[0].gate_engine == "e2"
        assert gen.engine_stats[0]["moves_out"] == 1 and gen.engine_stats[2]["moves_in"] == 1
        # e2 is now full: a second loaded session on e1 cannot move anywhere (e0 is free but not better than...)
        gen.engines[1].outstanding_tokens = 10000
        gen.engines[0].outstanding_tokens = 9000            # e0 free (0 of 1) but 90 s: 100 > 2 * 90 fails
        home, slot, moved = gen._maybe_move(sp(1), states[1], 1, 2, 1)
        assert (home, slot, moved) == (1, 1, 0) and gates[1].active == 1
        gen.route_log.close()
        rows = _routes(out)
        assert len(rows) == 1
        r = rows[0]
        assert r["event"] == "move" and r["from_engine"] == "e0" and r["to_engine"] == "e2" and r["turn"] == "2"
        assert float(r["t_s"]) == 12.5 and float(r["w_from_s"]) == 100.0 and float(r["w_to_s"]) == 0.5
        assert r["out_tok_from"] == "10000" and r["out_tok_to"] == "50"
    asyncio.run(go())


def test_a_waiter_on_the_old_engine_gets_the_slot_a_moving_session_frees(tmp_path):
    async def go():
        gen, clock, out = _gen(tmp_path, fleet(policy="sticky_escape", gate="per_engine", caps=[1, 1, 1, 1],
                                               rates=[100.0] * 4, abs_gap_s=1.0))
        gates = gen.engine_gates
        for g in gates:
            g._now = clock
        await gates[0].acquire()
        waiter = asyncio.get_running_loop().create_task(gates[0].acquire())
        await asyncio.sleep(0)
        gen.engines[0].outstanding_tokens = 10000
        st = SessionState(plan=sp(0))
        home, slot, moved = gen._maybe_move(sp(0), st, 0, 3, 0)
        assert moved == 1 and home == 1
        await waiter                                       # the freed e0 slot went to the queued session
        assert gates[0].active == 1 and gates[1].active == 1
        gen.route_log.close()
    asyncio.run(go())


def test_gate_none_and_global_moves_take_no_slot(tmp_path):
    gen, clock, out = _gen(tmp_path, fleet(policy="sticky_escape", rates=[100.0] * 4, abs_gap_s=1.0))
    assert gen.engine_gates is None
    st = SessionState(plan=sp(0))
    gen.engines[0].outstanding_tokens = 10000
    assert gen._maybe_move(sp(0), st, 0, 2, None) == (1, None, 1)
    assert st.gate_engine == ""
    gen.route_log.close()


def test_per_engine_gates_get_each_servers_cap(tmp_path):
    gen, _, _ = _gen(tmp_path, fleet(gate="per_engine", caps=[2, 3, 4, 5]))
    assert [g.max_active for g in gen.engine_gates] == [2, 3, 4, 5]
    assert gen.gate.max_active is None                    # the global gate is uncapped under per_engine
    gen.route_log.close()
    sub = tmp_path / "global"
    sub.mkdir()
    gen2, _, _ = _gen(sub, fleet(gate="global"), gate={"n_cap": 7})
    assert gen2.engine_gates is None and gen2.gate.max_active == 7
    gen2.route_log.close()
