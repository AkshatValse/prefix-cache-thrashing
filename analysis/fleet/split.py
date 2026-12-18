"""Read a fleet run directory and split it per engine.

Input layout (SPEC section 3): plan.csv, requests.csv (+ ``engine``, ``moved``, ``session_class``), sessions.csv (+ ``engine``,
``engine_end``, ``n_moves``, ``gate_engine``, ``session_class``), routes.csv, metrics_<name>.csv per engine, meta.json,
config_effective.yaml (with the ``fleet`` block).

Each engine becomes a pseudo single-engine run that ``analysis.load.load_run`` reads and the existing rules score:
  requests  the rows with ``engine == name``;
  sessions  one row per HOME SEGMENT on that engine (an admit segment starts at the session's arrival, a move segment at
            the move time; it ends at the session's end or at the move out, status "completed" for a segment ended by a move
            out); extra columns ``segment_end`` (end|moved) and ``seg_kind`` (admit|move); the gate columns of the session
            stay on its admit segment and are 0 on move segments;
  metrics   metrics_<name>.csv;
  meta      the run's meta with ``resolved_rate_sessions_per_s`` = lambda_e (``lambda_def``: "admit" = admissions homed at the
            engine / run length, "inflow" = admissions + moves in; burst sessions, sessions.csv ``origin`` == "burst", are
            not counted: lambda is the base rate, as in a one-engine run),``lambda_ref_resolved`` and
            ``uncached_tokens_ref_resolved`` of that engine (its server entry, else the run's), ``gate_n_cap_resolved`` (the
            engine's n_cap under a per-engine gate, the global cap under a global gate), ``hardware`` and ``engine_label``
            = label + "/" + name;
  config    the effective config without the fleet-only keys (``fleet``, ``workload.classes``, ``workload.burst_class``) so
            that the existing readers accept it; the burst time stays the analysis reference of every engine.
Missing pieces never stop the split: a missing metrics file, routes.csv or plan.csv is recorded in ``warnings`` and
``files_missing``; an engine that received no session gets empty frames (with the right columns).
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from analysis.load import Run, load_run

from .params import FleetParams

FLEET_ONLY_WORKLOAD_KEYS = ("classes", "burst_class")
_METRIC_COLS = ["t_s", "name", "labels", "value"]


@dataclass
class FleetRun:
    dir: Path
    run: Run                                   # the whole fleet run (load_run on the directory)
    fleet_cfg: Dict[str, Any]
    names: List[str]
    servers: Dict[str, Dict[str, Any]]         # per engine: config entry merged with the resolved values of meta.fleet
    routes: Optional[pd.DataFrame]
    metrics: Dict[str, Optional[pd.DataFrame]]
    files_missing: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def target(self) -> Optional[str]:
        v = self.fleet_cfg.get("aimed_burst")
        return str(v) if v else None

    @property
    def gate(self) -> str:
        return str(self.fleet_cfg.get("gate") or "none")


@dataclass
class EngineRun:
    name: str
    run: Run
    lam_e: float
    n_admit: int
    moves_in: int
    moves_out: int
    spec: Dict[str, Any]
    files_missing: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() == "")


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def read_fleet_run(run_dir: str | Path) -> FleetRun:
    d = Path(run_dir)
    run = load_run(d)
    fc = run.cfg.get("fleet")
    if not fc or not fc.get("servers"):
        raise ValueError(f"{d}: config_effective.yaml has no fleet block: not a fleet run")
    if "engine" not in run.requests.columns:
        raise ValueError(f"{d}: requests.csv has no 'engine' column: not a fleet run")
    names = [str(s["name"]) for s in fc["servers"]]
    resolved = {str(s.get("name")): s for s in ((run.meta.get("fleet") or {}).get("servers") or [])}
    servers: Dict[str, Dict[str, Any]] = {}
    for s in fc["servers"]:
        n = str(s["name"])
        r = resolved.get(n, {})
        servers[n] = {
            "name": n, "weight": s.get("weight"),
            "all_miss_tokens_per_s": r.get("all_miss_tokens_per_s_resolved", _num(s.get("all_miss_tokens_per_s"))),
            "lambda_ref": r.get("lambda_ref_resolved", _num(s.get("lambda_ref"))),
            "n_cap": r.get("n_cap_resolved", _num(s.get("n_cap"))),
            "hardware": r.get("hardware") or s.get("hardware") or ""}
    fr = FleetRun(dir=d, run=run, fleet_cfg=fc, names=names, servers=servers, routes=None, metrics={})
    rp = d / "routes.csv"
    if rp.exists() and rp.stat().st_size > 0:
        rt = pd.read_csv(rp)
        for c in ("t_s", "sid"):
            if c in rt.columns:
                rt[c] = pd.to_numeric(rt[c], errors="coerce")
        fr.routes = rt
    else:
        fr.files_missing.append("routes.csv")
        fr.warnings.append("routes.csv missing: home moves are unknown, segments come from sessions.csv engine only")
    for n in names:
        p = d / f"metrics_{n}.csv"
        if p.exists() and p.stat().st_size > 0:
            fr.metrics[n] = pd.read_csv(p)
        else:
            fr.metrics[n] = None
            fr.files_missing.append(p.name)
            fr.warnings.append(f"{p.name} missing: engine {n} has no scrape series")
    if not (d / "plan.csv").exists():
        fr.files_missing.append("plan.csv")
    unknown = sorted(set(run.requests["engine"].dropna().astype(str)) - set(names) - {""})
    if unknown:
        fr.warnings.append(f"requests.csv names engines not in the fleet block: {unknown}")
    return fr


def home_segments(fr: FleetRun) -> pd.DataFrame:
    """One row per (session, home segment): the session's sessions.csv row with ``engine`` = the segment's engine,
    ``arrival_s`` / ``t_end`` / ``status`` of the segment, ``seg_kind`` admit|move and ``segment_end`` end|moved. Sessions that
    were never routed (still in the global gate when the run ended) have no segment."""
    ses = fr.run.sessions
    cols = list(ses.columns) + [c for c in ("engine", "seg_kind", "segment_end") if c not in ses.columns]
    if len(ses) == 0:
        return pd.DataFrame(columns=cols)
    ev: Dict[int, List[Dict[str, Any]]] = {}
    if fr.routes is not None and len(fr.routes):
        for r in fr.routes.sort_values(["sid", "t_s"], kind="stable").to_dict("records"):
            ev.setdefault(int(r["sid"]), []).append(r)
    rows: List[Dict[str, Any]] = []
    unmoved_without_routes = 0
    for rec in ses.to_dict("records"):
        sid = int(rec["sid"])
        evs = ev.get(sid, [])
        admit = next((e for e in evs if e.get("event") == "admit"), None)
        moves = [e for e in evs if e.get("event") == "move"]
        home = str(admit["to_engine"]) if admit is not None and not _blank(admit.get("to_engine")) else (
            str(rec["engine"]) if "engine" in rec and not _blank(rec["engine"]) else None)
        if home is None:
            continue
        if fr.routes is None and "engine_end" in rec and not _blank(rec["engine_end"]) and str(rec["engine_end"]) != home:
            unmoved_without_routes += 1
        seg = dict(rec)
        seg.update(engine=home, seg_kind="admit", segment_end="end")
        cur = seg
        for m in moves:
            tm = float(m["t_s"])
            cur["t_end"], cur["status"], cur["segment_end"] = tm, "completed", "moved"
            rows.append(cur)
            nxt = dict(rec)
            nxt.update(engine=str(m["to_engine"]), arrival_s=tm, seg_kind="move", segment_end="end", t_admit=tm,
                       gate_wait_s=0.0)
            if "gate_censored" in nxt:
                nxt["gate_censored"] = 0
            cur = nxt
        rows.append(cur)
    if unmoved_without_routes:
        fr.warnings.append(f"{unmoved_without_routes} session(s) ended on another engine than they started on, but routes.csv "
                           "is missing: their later segments are not attributed")
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def _engine_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    c = copy.deepcopy(cfg)
    c.pop("fleet", None)
    wl = c.get("workload")
    if isinstance(wl, dict):
        for k in FLEET_ONLY_WORKLOAD_KEYS:
            wl.pop(k, None)
    return c


def split_engines(fr: FleetRun, lambda_def: str = "admit") -> Dict[str, EngineRun]:
    FleetParams(lambda_def=lambda_def)                       # validates the name
    run = fr.run
    segs = home_segments(fr)
    out: Dict[str, EngineRun] = {}
    t_len = float(run.t_end_s) if run.t_end_s and run.t_end_s > 0 else float("nan")
    gate = fr.gate
    for n in fr.names:
        sp = fr.servers[n]
        req = run.requests[run.requests["engine"].astype(str) == n].reset_index(drop=True)
        ses = segs[segs["engine"].astype(str) == n].reset_index(drop=True) if len(segs) else segs.copy()
        n_admit = int((ses["seg_kind"] == "admit").sum()) if len(ses) else 0
        moves_in = int((ses["seg_kind"] == "move").sum()) if len(ses) else 0
        moves_out = int((ses["segment_end"] == "moved").sum()) if len(ses) else 0
        # lambda_e is the engine's share of the BASE arrival rate (what trap_v2 compares with lambda_miss): burst sessions
        # (sessions.csv origin == "burst") are not part of it
        if len(ses) and "origin" in ses.columns:
            base = ses[ses["origin"].astype(str) != "burst"]
        else:
            base = ses
        n_base = int((base["seg_kind"] == "admit").sum()) if len(base) else 0
        n_base_in = int((base["seg_kind"] == "move").sum()) if len(base) else 0
        lam_e = (n_base + (n_base_in if lambda_def == "inflow" else 0)) / t_len if t_len == t_len else float("nan")
        met = fr.metrics.get(n)
        meta = {k: v for k, v in run.meta.items() if k != "fleet"}
        meta["resolved_rate_sessions_per_s"] = lam_e
        if sp.get("lambda_ref") is not None:
            meta["lambda_ref_resolved"] = float(sp["lambda_ref"])
        if sp.get("all_miss_tokens_per_s") is not None:
            meta["uncached_tokens_ref_resolved"] = float(sp["all_miss_tokens_per_s"])
        if gate == "per_engine":
            meta["gate_n_cap_resolved"] = int(sp["n_cap"]) if sp.get("n_cap") is not None else None
        elif gate == "none":
            meta["gate_n_cap_resolved"] = None
        if sp.get("hardware"):
            meta["hardware"] = sp["hardware"]
        meta["engine_label"] = f"{run.label}/{n}"
        meta["engine"] = n
        er_run = Run(dir=run.dir / "engines" / n, meta=meta, cfg=_engine_cfg(run.cfg), requests=req, sessions=ses,
                     metrics=met if met is not None else pd.DataFrame(columns=_METRIC_COLS), t_end_s=run.t_end_s,
                     aborted=run.aborted, abort_reason=run.abort_reason, t_abort_s=run.t_abort_s)
        miss = [f for f in fr.files_missing if f == f"metrics_{n}.csv"]
        out[n] = EngineRun(name=n, run=er_run, lam_e=lam_e, n_admit=n_admit, moves_in=moves_in, moves_out=moves_out,
                           spec=sp, files_missing=miss,
                           warnings=([] if n_admit + moves_in else [f"engine {n} received no session"]))
    return out


def split_run(run_dir: str | Path, out_dir: str | Path, lambda_def: str = "admit") -> Dict[str, str]:
    """Write ``out_dir/engines/<name>/`` pseudo runs readable by ``load_run``; returns {name: path}."""
    fr = read_fleet_run(run_dir)
    out = Path(out_dir)
    paths: Dict[str, str] = {}
    for n, er in split_engines(fr, lambda_def).items():
        d = out / "engines" / n
        d.mkdir(parents=True, exist_ok=True)
        r = er.run
        (d / "meta.json").write_text(json.dumps(r.meta, default=str))
        (d / "config_effective.yaml").write_text(yaml.safe_dump(r.cfg, sort_keys=False))
        r.requests.to_csv(d / "requests.csv", index=False)
        r.sessions.to_csv(d / "sessions.csv", index=False)
        if len(r.metrics):
            r.metrics.to_csv(d / "metrics.csv", index=False)
        paths[n] = str(d)
    return paths
