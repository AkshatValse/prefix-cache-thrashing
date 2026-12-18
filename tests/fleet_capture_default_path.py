"""Capture what the load generator does on the DEFAULT path (no fleet, no workload.classes, workload.kind law), as hashes, so that
the state at 8fff7e2b and the state with the FLEET changes can be compared byte for byte (paper_icml/fleet_2026-12-03/SPEC.md
Sec. 0). Modelled on icml/trace-replay:paper_icml/trace_2026-11-30/tests/capture_default_path.py. Imports ``agentload`` from
whatever PYTHONPATH gives it:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="<a scratch export of 8fff7e2b>/src" <venv>/Scripts/python.exe \
        tests/fleet_capture_default_path.py --out tests/data/fleet_default_path_8fff7e2b.json

(the golden file, from ``git archive 8fff7e2b src``), and tests/test_fleet_default_path.py runs it again against this tree's src/.

Captured (each as a sha256 plus a count where useful):
  plans      build_open_plan for constant + burst, constant, ramp + burst, batch, treatment (a two-step schedule) and
             context_reset configs, and make_closed_session: every field of the 8fff7e2b SessionPlan, as repr text, and the bytes
             of write_plan_csv for each
  content    ContentGen.initial / delta / synthetic_output token ids of a few sessions
  bodies     the raw bytes of every POST /v1/completions body sent to the mock server in two runs that drain completely (server
             ids and synthetic feedback), sorted; the header lines of requests.csv, sessions.csv, plan.csv and the key sets of
             meta.json and its outcome block
  gates      header lines and meta key sets of a static-cap and a rescue mock run (drained)
  cli plan   the stdout of `python -m agentload plan` for configs/agentload_e2_burst.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np

from agentload import cli as A_cli
from agentload.client import LoadGenerator, write_plan_csv
from agentload.config import config_from_dict
from agentload.mock_server import MockConfig, _make_app
from agentload.runmeta import new_result_dir
from agentload.workload import ContentGen, build_open_plan, make_closed_session

REPO = Path(__file__).resolve().parents[1]
FIELDS = ("sid", "origin", "idx", "arrival_s", "n_turns", "tool_times_s", "arm", "assign_u", "n_turns_raw")

BASE = {
    "research_question": "fleet default path capture",
    "server": {"base_url": "http://127.0.0.1:1", "model": "mock", "request_timeout_s": 30,
               "extra_body": {"ignore_eos": True, "repetition_penalty": 1.0, "top_p": 1.0}, "request_token_ids": True},
    "workload": {"prompt_mode": "tokens", "initial_context_tokens": 100, "new_prompt_tokens": 30, "decode_tokens": 6,
                 "mean_turns": 3, "max_turns": 6, "tool_time_mean_s": 0.02, "tool_time_dist": "exp", "output_feedback": "auto"},
    "arrivals": {"kind": "batch", "batch": {"n": 14, "t_s": 0.0, "width_s": 0.3}},
    "run": {"duration_s": 60.0, "seed": 7, "max_inflight": 500, "max_errors": 50, "preflight_wait_s": 5, "end_when_drained": True},
    "metrics": {"enabled": False},
    "meta": {"hardware": "capture", "engine_label": "mock-capture"},
    "output": {"root": "results", "name": "capture"},
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def plan_text(plan) -> str:
    return "\n".join(repr(tuple(getattr(p, f) for f in FIELDS)) for p in plan)


def plan_csv_bytes(plan) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "plan.csv"
        write_plan_csv(p, plan)
        return p.read_bytes()


def plans() -> dict:
    out = {}
    wl = config_from_dict(copy.deepcopy(BASE)).workload
    burst = {"n": 40, "t_s": 300.0, "width_s": 60.0}
    for name, arr, wl_extra, rate, knots, dur in (
            ("constant_burst", {"kind": "constant", "rate": 0.5, "burst": burst}, {}, 0.5, [], 2000.0),
            ("constant", {"kind": "constant", "rate": 0.5}, {}, 0.5, [], 2000.0),
            ("ramp_burst", {"kind": "ramp", "ramp": [[0, 0.4], [600, 0.4], [600.001, 0.2], [3000, 0.2]],
                            "burst": {"n": 30, "t_s": 300.0, "width_s": 60.0}}, {},
             None, [(0.0, 0.4), (600.0, 0.4), (600.001, 0.2), (3000.0, 0.2)], 3000.0),
            ("batch", {"kind": "batch", "batch": {"n": 25, "t_s": 10.0, "width_s": 5.0}}, {}, None, [], 100.0),
            ("treatment", {"kind": "constant", "rate": 0.5, "burst": burst},
             {"treatment": {"max_turns": 2, "schedule": [[0, 0.3], [800, 0.7]]}}, 0.5, [], 2000.0),
            ("context_reset", {"kind": "constant", "rate": 0.5, "burst": burst},
             {"context_reset": {"first_s": 500.0, "period_s": 400.0, "pause_s": 5.0}}, 0.5, [], 2000.0)):
        raw = copy.deepcopy(BASE)
        raw["arrivals"] = arr
        raw["workload"].update(copy.deepcopy(wl_extra))
        raw["run"]["duration_s"] = dur
        raw["run"]["end_when_drained"] = False
        cfg = config_from_dict(raw)
        for seed in (0, 1, 42, 301):
            p = build_open_plan(seed, cfg.workload, cfg.arrivals, dur, rate, knots)
            out[f"{name}_s{seed}"] = {"n": len(p), "sha_fields": sha(plan_text(p).encode()), "sha_plan_csv": sha(plan_csv_bytes(p))}
    closed = [make_closed_session(3, wl, sid=i, idx=i, arrival_s=float(i)) for i in range(50)]
    out["closed_s3"] = {"n": len(closed), "sha_fields": sha(plan_text(closed).encode())}
    return out


def content() -> dict:
    wl = config_from_dict(copy.deepcopy(BASE)).workload
    cg = ContentGen(5, wl)
    plan = build_open_plan(5, wl, config_from_dict(copy.deepcopy(BASE)).arrivals, 60.0, None, [])
    h = hashlib.sha256()
    for sp in plan[:6]:
        h.update(np.ascontiguousarray(cg.initial(sp), dtype=np.int32).tobytes())
        for t in range(2, sp.n_turns + 1):
            h.update(np.ascontiguousarray(cg.delta(sp, t), dtype=np.int32).tobytes())
            h.update(np.ascontiguousarray(cg.synthetic_output(sp, t), dtype=np.int32).tobytes())
    return {"sha": h.hexdigest()}


async def _run_bodies(raw: dict, root: Path):
    from aiohttp import web
    bodies = []

    @web.middleware
    async def rec(request, handler):
        if request.path == "/v1/completions":
            bodies.append(await request.read())
        return await handler(request)

    mc = MockConfig(kv_capacity_tokens=10_000_000, slots=16, fixed_s=0.001, per_uncached_token_s=1e-7, per_completion_token_s=1e-5)
    app = _make_app(mc)
    app.middlewares.append(rec)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    try:
        raw = copy.deepcopy(raw)
        raw["server"]["base_url"] = f"http://127.0.0.1:{port}"
        raw["output"]["root"] = str(root)
        cfg = config_from_dict(raw)
        out_dir = new_result_dir(cfg.output.root, cfg.output.name)
        gen = LoadGenerator(cfg, raw, out_dir, REPO)
        plan = gen.build_plan()
        write_plan_csv(out_dir / "plan.csv", plan)
        outcome = await gen.run(["capture"], {"commit": "x", "dirty": False}, datetime.now(), plan)
    finally:
        await runner.cleanup()
    return bodies, out_dir, outcome


def _files(od: Path) -> dict:
    meta = json.loads((od / "meta.json").read_text())
    heads = {f: (od / f).read_text().splitlines()[0] for f in ("requests.csv", "sessions.csv", "plan.csv")}
    if (od / "gate_events.csv").exists():
        heads["gate_events.csv"] = (od / "gate_events.csv").read_text().splitlines()[0]
    files = sorted(p.name for p in od.iterdir())
    return {"headers": heads, "meta_keys": sorted(meta), "outcome_keys": sorted(meta["outcome"]), "files": files}


def bodies() -> dict:
    out = {}
    for name, srv in (("server_ids", {"request_token_ids": True}), ("synthetic", {"request_token_ids": False})):
        raw = copy.deepcopy(BASE)
        raw["server"].update(srv)
        raw["workload"]["output_feedback"] = "server" if srv["request_token_ids"] else "synthetic"
        with tempfile.TemporaryDirectory() as d:
            b, od, oc = asyncio.run(_run_bodies(raw, Path(d)))
            assert oc.drained_at_s is not None, "the capture run did not drain"
            rec = {"n_bodies": len(b), "sha_sorted_bodies": sha(b"\n".join(sorted(b))),
                   "sha_plan_csv": sha((od / "plan.csv").read_bytes()), "body_keys": sorted(json.loads(b[0]))}
            rec.update(_files(od))
            out[name] = rec
    return out


def gates() -> dict:
    out = {}
    for name, gate in (("static_cap", {"n_cap": 4}),
                       ("rescue", {"n_cap": 4, "mode": "rescue", "t_on_s": 0.05, "pause_at_turns": True, "release_hold_s": 0.1,
                                   "min_on_s": 0.0, "release_check_s": 0.05})):
        raw = copy.deepcopy(BASE)
        raw["workload"]["output_feedback"] = "server"
        raw["gate"] = gate
        if name == "rescue":
            raw["meta"]["arm"] = "rescue"
        with tempfile.TemporaryDirectory() as d:
            b, od, oc = asyncio.run(_run_bodies(raw, Path(d)))
            assert oc.drained_at_s is not None, f"the {name} capture run did not drain"
            rec = {"n_bodies": len(b)}
            rec.update(_files(od))
            out[name] = rec
    return out


def cli_plan() -> dict:
    out = {}
    for cfg in ("configs/agentload_e2_burst.yaml",):
        buf = io.StringIO()
        with redirect_stdout(buf):
            A_cli.main(["plan", "--config", str(REPO / cfg), "--seed", "301", "--set", "arrivals.lambda_ref=0.05",
                        "--set", "arrivals.rate_mult=1.5"])
        out[cfg] = {"sha_stdout": sha(buf.getvalue().encode()), "stdout": json.loads(buf.getvalue())}
    return out


def capture() -> dict:
    return {"plans": plans(), "content": content(), "bodies": bodies(), "gates": gates(), "cli_plan": cli_plan()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ns = ap.parse_args()
    res = capture()
    txt = json.dumps(res, indent=1, sort_keys=True) + "\n"
    if ns.out:
        Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
        Path(ns.out).write_bytes(txt.encode())
    else:
        sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
