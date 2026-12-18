"""Writes tests/data/closed_start_baseline.json: what the load generator produces WITHOUT arrivals.closed_start, made with the code
of commit 084d3e37 (branch icml/delta-cal before the option was ported from SAT's commit e6467bb0), so that
tests/test_agentload_closed_start.py can show that the default path is unchanged. Not collected by pytest (the name does not start
with test_). SAT's script (e6467bb0, recorded against 5447c2db) is used unchanged except for this paragraph: the API it calls is the
same on this branch.

How the committed fixture was made (PC, 2026-12-09): the folders src and tests of 084d3e37 were extracted with
    git archive 084d3e37 src tests | tar -x -C <empty folder outside the work tree>
and this script was run with that folder's src on the path:
    PYTHONDONTWRITEBYTECODE=1 <venv>/Scripts/python.exe tests/data/gen_closed_start_baseline.py --src <folder>/src --out tests/data/closed_start_baseline.json

What it records (every item is a function of the seeds and the configs below only, never of timing):
  open_plans:      sha256 of plan.csv (write_plan_csv) for three open configs x two seeds;
  closed_specs:    sha256 of the (sid, origin, idx, arrival_s, n_turns, tool_times_s) tuples of make_closed_session for idx 0..599
                   at seeds 0 and 220, with the registered workload (mean 15, cap 60, Exp(5 s));
  content:         sha256 of ContentGen.initial / delta / synthetic_output token ids of closed sessions 0..49, turns 1..5, salts 0
                   and 3;
  mock_run:        a closed run of 4 sessions against the in-process mock server: per (idx, turn) the prompt hash of every ok request
                   (the mock's outputs are a function of the prompt, so this map does not depend on timing), each idx's n_turns, the
                   header of requests.csv and sessions.csv, the sorted meta.json keys and outcome keys, the config_effective text.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

OPEN_CFGS = {
    "constant_burst": {"kind": "constant", "rate": 5.0, "burst": {"n": 12, "t_s": 2.0, "width_s": 0.5}},
    "ramp": {"kind": "ramp", "ramp": [[0.0, 2.0], [3.0, 8.0], [6.0, 1.0]]},
    "batch": {"kind": "batch", "batch": {"n": 9, "t_s": 0.5, "width_s": 1.5}},
}
BASE = {
    "research_question": "test",
    "server": {"base_url": "http://127.0.0.1:1", "model": "mock", "request_timeout_s": 30,
               "extra_body": {"ignore_eos": True}, "request_token_ids": True},
    "workload": {"prompt_mode": "tokens", "initial_context_tokens": 100, "new_prompt_tokens": 30,
                 "decode_tokens": 6, "mean_turns": 3, "max_turns": 6, "tool_time_mean_s": 0.1,
                 "tool_time_dist": "exp"},
    "arrivals": {"kind": "constant", "rate": 5.0},
    "run": {"duration_s": 8.0, "seed": 0, "max_inflight": 500, "max_errors": 50, "preflight_wait_s": 3},
    "metrics": {"enabled": False, "interval_s": 0.5},
    "meta": {"hardware": "Apple M3 Max CPU (simulation)", "engine_label": "mock-test"},
    "output": {"root": "results", "name": "agentload_test"},
}
MOCK_ARRIVALS = {"kind": "closed", "closed_n": 4}
MOCK_RUN_S = 3.0


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def raw_with(**sections):
    raw = copy.deepcopy(BASE)
    for k, v in sections.items():
        raw[k] = v if not isinstance(v, dict) else {**raw.get(k, {}), **v} if k != "arrivals" else v
    return raw


def spec_tuple(sp):
    return (sp.sid, sp.origin, sp.idx, float(sp.arrival_s), int(sp.n_turns), tuple(float(x) for x in sp.tool_times_s))


def registered_wl(WorkloadCfg):
    return WorkloadCfg(initial_context_tokens=2000, new_prompt_tokens=550, decode_tokens=100, mean_turns=15, max_turns=60,
                       tool_time_mean_s=5.0, tool_time_dist="exp")


async def mock_run(mods, out_root: Path):
    config_from_dict, LoadGenerator, write_plan_csv, MockConfig, MockServer, git_info, new_result_dir, yaml = mods
    mc = MockConfig(kv_capacity_tokens=10_000_000, slots=16, fixed_s=0.001, per_uncached_token_s=1e-6,
                    per_completion_token_s=1e-4, log_requests=True)
    raw = raw_with(arrivals=dict(MOCK_ARRIVALS), run={**BASE["run"], "duration_s": MOCK_RUN_S})
    async with MockServer(mc) as srv:
        raw["server"]["base_url"] = srv.url
        raw["output"]["root"] = str(out_root)
        cfg = config_from_dict(raw)
        out_dir = new_result_dir(cfg.output.root, cfg.output.name)
        (out_dir / "config.yaml").write_text("research_question: test\n")
        (out_dir / "config_effective.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
        gen = LoadGenerator(cfg, raw, out_dir, Path.cwd())
        plan = gen.build_plan()
        write_plan_csv(out_dir / "plan.csv", plan)
        await gen.run(["baseline"], git_info(Path.cwd()), datetime.now(), plan)
    return out_dir, raw


def summarize_run(out_dir: Path, raw) -> dict:
    import pandas as pd
    req = pd.read_csv(out_dir / "requests.csv")
    ses = pd.read_csv(out_dir / "sessions.csv")
    meta = json.loads((out_dir / "meta.json").read_text())
    idx_of = dict(zip(ses["sid"], ses["idx"]))
    ok = req[req["status"] == "ok"]
    m = {}
    for sid, turn, h in zip(ok["sid"], ok["turn"], ok["prompt_hash"]):
        m[f"{int(idx_of[sid])}:{int(turn)}"] = str(h)
    first_turns = sorted(set(int(t) for t in req.groupby("sid")["turn"].min()))
    return {"prompt_hash_by_idx_turn": m,
            "n_turns_by_idx": {str(int(i)): int(n) for i, n in zip(ses["idx"], ses["n_turns"])},
            "first_turns": first_turns,
            "requests_header": (out_dir / "requests.csv").read_text().splitlines()[0],
            "sessions_header": (out_dir / "sessions.csv").read_text().splitlines()[0],
            "plan_csv": (out_dir / "plan.csv").read_text(),
            "meta_keys": sorted(meta.keys()), "outcome_keys": sorted(meta["outcome"].keys()),
            "config_effective_keys": {k: sorted(v.keys()) if isinstance(v, dict) else None for k, v in raw.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="a folder whose agentload package is the code to record")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(a.src).resolve()))
    import yaml
    import agentload
    from agentload.client import LoadGenerator, write_plan_csv
    from agentload.config import WorkloadCfg, config_from_dict
    from agentload.mock_server import MockConfig, MockServer
    from agentload.runmeta import git_info, new_result_dir
    from agentload.workload import ContentGen, build_open_plan, make_closed_session
    src_file = Path(agentload.__file__).resolve()
    out = {"made_with": str(src_file.parent).replace("\\", "/").split("/src/")[-1], "open_plans": {}, "closed_specs": {},
           "content": {}}
    with tempfile.TemporaryDirectory() as t:
        for name, arr in OPEN_CFGS.items():
            for seed in (0, 1):
                raw = raw_with(arrivals=dict(arr))
                raw["run"]["seed"] = seed
                cfg = config_from_dict(raw)
                from agentload.config import resolve_ramp, resolve_rate
                rate = resolve_rate(cfg.arrivals) if cfg.arrivals.kind == "constant" else None
                ramp = resolve_ramp(cfg.arrivals) if cfg.arrivals.kind == "ramp" else []
                plan = build_open_plan(seed, cfg.workload, cfg.arrivals, cfg.run.duration_s, rate, ramp)
                p = Path(t) / f"plan_{name}_{seed}.csv"
                write_plan_csv(p, plan)
                out["open_plans"][f"{name}:{seed}"] = sha(p.read_bytes())
        wl = registered_wl(WorkloadCfg)
        for seed in (0, 220):
            specs = [spec_tuple(make_closed_session(seed, wl, i, i, 0.0)) for i in range(600)]
            out["closed_specs"][str(seed)] = sha(repr(specs).encode())
        for salt in (0, 3):
            w = WorkloadCfg(**{**wl.__dict__, "content_salt": salt})
            cg = ContentGen(220, w)
            h = hashlib.sha256()
            for i in range(50):
                sp = make_closed_session(220, w, i, i, 0.0)
                h.update(cg.initial(sp).tobytes())
                for turn in range(2, 6):
                    h.update(cg.delta(sp, turn).tobytes())
                    h.update(cg.synthetic_output(sp, turn).tobytes())
            out["content"][str(salt)] = h.hexdigest()
        mods = (config_from_dict, LoadGenerator, write_plan_csv, MockConfig, MockServer, git_info, new_result_dir, yaml)
        out_dir, raw = asyncio.run(mock_run(mods, Path(t) / "results"))
        out["mock_run"] = summarize_run(out_dir, raw)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("wrote", a.out, "| mock run: ok requests", len(out["mock_run"]["prompt_hash_by_idx_turn"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
