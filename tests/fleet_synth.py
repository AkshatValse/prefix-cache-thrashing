"""Synthetic fleet run directories for the fleet scorer's tests (layout of SPEC section 3).

Each engine is one single-server synthetic run from helpers_trap.synth_run (a FIFO server whose service rate and hit
probability depend on the time; a test fixture for the verdict logic, not a model of an engine). The engines are composed
into one fleet run directory: requests.csv with ``engine`` / ``moved`` / ``session_class``, sessions.csv with the fleet
columns, routes.csv, plan.csv, metrics_<name>.csv, meta.json and config_effective.yaml with the ``fleet`` block.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from helpers_trap import (GOOD_MU, HIT_BAD, HIT_GOOD, K, LAM_MISS, MULT, PROMPT, T_B, T_END, scenario_collapse,
                          scenario_recovered, scenario_trapped, synth_run)

SID_STRIDE = 100000


@dataclass
class EngineSpec:
    name: str
    scenario: Dict[str, Any] = field(default_factory=scenario_recovered)   # kwargs of synth_run: mu_fn, hit_fn, burst_n
    arm: str = "noburst"                      # burst | noburst | capped (synth_run's arm for this engine)
    n_cap: Optional[int] = None
    empty: bool = False                       # the engine received no session at all
    lam_miss: float = LAM_MISS
    mult: float = MULT
    weight: float = 1.0
    hardware: str = "synthetic-A100"


def trapped_by_t(t_collapse: float = T_B + 100.0) -> Dict[str, Any]:
    """Good service until t_collapse, all-miss service after (the engine traps without a burst of its own)."""
    return dict(mu_fn=lambda t: GOOD_MU if t < t_collapse else LAM_MISS,
                hit_fn=lambda t: HIT_GOOD(t) if t < t_collapse else HIT_BAD(t), burst_n=0)


def _empty_frames() -> Tuple[pd.DataFrame, pd.DataFrame]:
    req = pd.DataFrame({c: [] for c in ("req_id", "sid", "turn", "n_turns", "t_send", "t_complete", "latency_s", "status",
                                         "prompt_tokens", "prompt_tokens_client", "cached_tokens")})
    ses = pd.DataFrame({c: [] for c in ("sid", "arrival_s", "n_turns", "t_end", "status", "t_admit", "gate_wait_s",
                                         "gate_censored")})
    return req, ses


def build_fleet_run(root: Path, name: str, engines: Sequence[EngineSpec], *, seed: int = 0, arm: str = "burst",
                    target: Optional[str] = None, gate: str = "none", global_cap: Optional[int] = None,
                    t_b: float = T_B, t_end: float = T_END, burst_n: int = 200,
                    classes: Optional[Sequence[str]] = None,
                    moves: Sequence[Tuple[str, int, float, str]] = (), plan_tag: str = "p",
                    drop: Sequence[str] = (), router: Optional[Dict[str, Any]] = None,
                    cfg_edit: Optional[Callable[[Dict[str, Any]], None]] = None) -> Path:
    """Write one fleet run directory under root/name and return it.

    moves: (from_engine, local session index on that engine, t_move, to_engine): from t_move the session's requests go to the
    other engine (the first one flagged ``moved``) and routes.csv gets a ``move`` row.
    drop: file names to leave out (e.g. "metrics_e1.csv", "routes.csv", "plan.csv")."""
    d = Path(root) / name
    d.mkdir(parents=True)
    reqs: List[pd.DataFrame] = []
    sess: List[pd.DataFrame] = []
    routes: List[Dict[str, Any]] = []
    servers: List[Dict[str, Any]] = []
    base_cfg: Optional[Dict[str, Any]] = None
    local_sids: Dict[str, List[int]] = {}
    for i, e in enumerate(engines):
        tok_ref = e.lam_miss * K * PROMPT
        servers.append({"name": e.name, "base_url": f"http://127.0.0.1:{30001 + i}", "weight": e.weight,
                        "all_miss_tokens_per_s": tok_ref, "lambda_ref": e.lam_miss,
                        "n_cap": e.n_cap, "hardware": e.hardware})
        if e.empty:
            rq, ss = _empty_frames()
            local_sids[e.name] = []
            if base_cfg is None:
                base_cfg = synth_run(arm="noburst", mu_fn=lambda t: GOOD_MU, hit_fn=HIT_GOOD, t_b=t_b, t_end=t_end).cfg
            continue
        r = synth_run(arm=e.arm, seed=seed * 10 + i, t_b=t_b, t_end=t_end, burst_n=e.scenario.get("burst_n", burst_n),
                      mu_fn=e.scenario["mu_fn"], hit_fn=e.scenario["hit_fn"], lam_miss=e.lam_miss, mult=e.mult,
                      n_cap=e.n_cap or 22)
        if base_cfg is None or (e.arm != "noburst" and base_cfg["arrivals"].get("burst") is None):
            base_cfg = r.cfg
        rq, ss = r.requests.copy(), r.sessions.copy()
        # base arrivals sit on the grid first_arrival + k / lambda; the others are the burst's
        lam_i = e.lam_miss * e.mult
        a = ss["arrival_s"].to_numpy(dtype=float)
        k = (a - a.min()) * lam_i
        ss["origin"] = np.where(np.abs(k - np.round(k)) < 1e-6, "base", "burst")
        off = i * SID_STRIDE
        local_sids[e.name] = [int(s) + off for s in ss["sid"]]
        rq["sid"] = rq["sid"] + off
        ss["sid"] = ss["sid"] + off
        rq["req_id"] = rq["req_id"] + off
        rq["engine"] = e.name
        rq["moved"] = 0
        ss["engine"] = e.name
        ss["engine_end"] = e.name
        ss["n_moves"] = 0
        ss["gate_engine"] = e.name if (gate == "per_engine" and e.arm == "capped") else ("global" if gate == "global" else "")
        for s_, a_ in zip(ss["sid"], ss["arrival_s"]):
            routes.append({"t_s": float(a_), "sid": int(s_), "origin": "base", "idx": int(s_), "turn": 1, "event": "admit",
                           "from_engine": "", "to_engine": e.name, "w_from_s": np.nan, "w_to_s": 0.0})
        reqs.append(rq)
        sess.append(ss)
    req = pd.concat(reqs, ignore_index=True) if reqs else _empty_frames()[0]
    ses = pd.concat(sess, ignore_index=True) if sess else _empty_frames()[1]
    if classes:
        cls = {int(s): classes[int(s) % len(classes)] for s in ses["sid"]}
        ses["session_class"] = ses["sid"].map(cls)
        req["session_class"] = req["sid"].map(cls)
    # home moves
    for (src, local_i, t_move, dst) in moves:
        sid = local_sids[src][local_i]
        if t_move < 0:                                   # -k: just before the send of the session's turn k
            sel = req[(req["sid"] == sid) & (req["turn"] == int(-t_move))]
            assert len(sel), f"synthetic session {sid} has no turn {int(-t_move)} to move before"
            t_move = float(sel["t_send"].iloc[0]) - 1e-3
        m = (req["sid"] == sid) & (req["t_send"] >= t_move) & (req["turn"] >= 2)
        assert m.any(), f"synthetic session {sid} has no request after {t_move}"
        req.loc[m, "engine"] = dst
        first = req[m].sort_values("t_send").index[0]
        req.loc[first, "moved"] = 1
        ses.loc[ses["sid"] == sid, "engine_end"] = dst
        ses.loc[ses["sid"] == sid, "n_moves"] = 1
        routes.append({"t_s": float(t_move), "sid": sid, "origin": "base", "idx": sid, "turn": 2, "event": "move",
                       "from_engine": src, "to_engine": dst, "w_from_s": 90.0, "w_to_s": 5.0})
    rt = pd.DataFrame(routes, columns=["t_s", "sid", "origin", "idx", "session_class", "turn", "event", "from_engine",
                                       "to_engine", "w_from_s", "w_to_s", "out_tok_from", "out_tok_to"])
    if classes:
        rt["session_class"] = rt["sid"].map(cls)
    # files
    req.to_csv(d / "requests.csv", index=False)
    ses.to_csv(d / "sessions.csv", index=False)
    if "routes.csv" not in drop:
        rt.to_csv(d / "routes.csv", index=False)
    if "plan.csv" not in drop:
        plan_df = ses[["sid", "arrival_s", "n_turns"]] if len(ses) else ses
        (d / "plan.csv").write_text(plan_df.to_csv(index=False) + f"# {plan_tag}\n")
    for e in engines:
        fn = f"metrics_{e.name}.csv"
        if fn not in drop:
            pd.DataFrame({"t_s": [10.0, 20.0], "name": ["sglang:num_running_reqs"] * 2, "labels": ["", ""],
                          "value": [3.0, 4.0]}).to_csv(d / fn, index=False)
    pd.DataFrame({"t_s": [1.0], "name": ["agentload:sessions_in_system"], "labels": [""], "value": [1.0]}).to_csv(
        d / "metrics.csv", index=False)
    # meta and config
    cfg = copy.deepcopy(base_cfg)
    burst_target = target
    if arm == "noburst":
        cfg["arrivals"]["burst"] = None
    elif cfg["arrivals"].get("burst") is None:
        cfg["arrivals"]["burst"] = {"n": burst_n, "t_s": t_b, "width_s": 60.0}
    cfg["arrivals"]["analysis_t_burst_s"] = t_b
    cfg["gate"] = {"n_cap": global_cap if gate == "global" else None}
    cfg["meta"] = {**(cfg.get("meta") or {}), "arm": arm, "engine_label": "synth-fleet"}
    cfg["fleet"] = {"servers": servers, "router": router or {"policy": "sticky_weighted", "rel_factor": 2.0, "abs_gap_s": 30.0},
                    "aimed_burst": burst_target if arm != "noburst" else None, "gate": gate}
    if classes:
        cfg["workload"] = {**cfg["workload"], "classes": [{"name": c, "share": 1.0 / len(classes), "kind": "law"}
                                                          for c in classes]}
    if cfg_edit:
        cfg_edit(cfg)
    (d / "config_effective.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    lam_tot = sum(e.lam_miss * e.mult for e in engines if not e.empty)
    meta = {"engine_label": "synth-fleet", "seeds": [seed], "resolved_rate_sessions_per_s": lam_tot,
            "lambda_ref_resolved": sum(e.lam_miss for e in engines),
            "uncached_tokens_ref_resolved": sum(e.lam_miss * K * PROMPT for e in engines),
            "t0_unix": 4e9, "arm": arm, "analysis_t_burst_s": t_b, "hardware": "synthetic",
            "gate_n_cap_resolved": global_cap if gate == "global" else None,
            "fleet": {"servers": [{"name": e.name, "base_url": s["base_url"], "weight": e.weight,
                                   "all_miss_tokens_per_s_resolved": s["all_miss_tokens_per_s"],
                                   "lambda_ref_resolved": e.lam_miss, "n_cap_resolved": e.n_cap, "hardware": e.hardware}
                                  for e, s in zip(engines, servers)],
                      "router": cfg["fleet"]["router"], "gate": gate, "aimed_burst": cfg["fleet"]["aimed_burst"]},
            "outcome": {"t_end_s": t_end, "abort_reason": None}}
    (d / "meta.json").write_text(json.dumps(meta))
    return d
