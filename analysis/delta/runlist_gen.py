#!/usr/bin/env python3
"""PC-side generator of run lists (format ``delta_run_list/1``, slurm/delta/runlist.py, specification
COORD/icml-2027/RUNLIST_SPEC_2026-11-16.md Sec. 1 and 4).

Library: :func:`write_list` makes the bytes of a valid list from plain inputs, and writes them. It computes each job's planned
seconds with ``runlist.planned_seconds`` (the one function the job and the submit helper use too), each session run's
``config_sha256`` from the file in the repository, and refuses (ValueError with every fault) unless ``runlist.validate_text`` accepts
the result. The word builders (:func:`closed_words`, :func:`e2_words`) produce the ``--set`` words in the order in which
slurm/common.sh hands them to ``run_gen`` (the lines are named in each docstring); the content salt comes first because ``run_gen``
puts its own salt before the caller's words.

Command:  python analysis/delta/runlist_gen.py shakedown-a40 [--out-dir runlists] [--repo DIR] [--env-dir DIR]
writes the three shakedown lists of Sec. 4 (7B, TP 4, gpuA40x4, a pool of 150,000 tokens that no cell registers, pin record). The
environment hashes are the sha256 of the three files of the real job 24051561 (pip_freeze_sglang.txt, pip_freeze_swapp.txt,
hf_snapshot.txt); they are built in, and --env-dir recomputes them from a folder holding those files. The registered stages' lists
are not made here (round R2).

Standard library only; it loads slurm/delta/runlist.py by path, so it can run from any directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]


def _load_runlist() -> Any:
    name = "delta_runlist_module"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(REPO / "slurm" / "delta" / "runlist.py"))
    mod = importlib.util.module_from_spec(spec)   # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)                  # type: ignore[union-attr]
    return mod


rl = _load_runlist()

# ------------------------------------------------------------------------------------------------ the shakedown's constants
SHAKEDOWN_ENV = {   # sha256 of the three files of job 24051561 (7B, A40, TP 4), 2026-11-16
    "pip_freeze_sglang_sha256": "90387a452b5c7771a5c4692b798a23267ae6f4f1373b215035082efccc671115",
    "pip_freeze_swapp_sha256": "02a7a9f281f54e649b38142cadca0fdcf899e6be14e88dcfe40a83dedfaf2423",
    "hf_snapshot_sha256": "0ea063ddef3204a922d1b540c91f02e2fe28ca711ea9d26b2a2fb2874fb07a76",
}
SHAKEDOWN_CELL = {
    "hardware_string": "NVIDIA A40, 46068 MiB x4", "partition_family": "gpuA40x4", "gpus": 4, "model": "Qwen/Qwen2.5-7B-Instruct",
    "hf_revision": "a09a35458c702b33eeacc393d103063234e8bc28", "engine_version_line": "sglang version: 0.5.22", "tp": 4,
    "kv_tokens": 150000, "mem_fraction": None, "context_len": 49152, "policy": "fcfs", "refresh": 1, "engine_extra_args": "",
}
# start 250, after 300, margin 300 as the specification says; setup 200 (99 to 218 s measured), pre 120 (the old 60 plus the fixed
# engine warm-up), tail 30
SHAKEDOWN_ALLOW = {"setup_s": 200, "job_start_burn_s": 85, "start_s": 250, "pre_s": 120, "gen_tail_s": 30, "after_s": 300, "margin_s": 300}
DEFAULT_AFTER = {"drain_s": 60, "warm_s": 60, "probe_n": 8, "probe_tokens": 8192, "burn_size": 8192, "burn_warmup_s": 5,
                 "burn_duration_s": 20, "burn_alone": 0,
                 "caps_s": {"R0": 60, "R1": 90, "R2": 300, "R3": 120, "R4": 120, "R5": 90, "R6": 120, "R7": 10}}
# the shakedown's arrivals: there is no calibration file for the 7B on the A40, so the two references are numbers (resolve_lambda_ref
# takes a number), and the registration fields say so
SHAKEDOWN_LAMBDA_REF = 0.05
SHAKEDOWN_UNCACHED_REF = 1000.0
SHAKEDOWN_BURST_N = 10
SHAKEDOWN_BURST_WIDTH_S = 20
SHAKEDOWN_T_BURST_S = 60
SHAKEDOWN_N_CAP = 4
E2_CONFIG = "configs/agentload_e2_burst.yaml"


# ------------------------------------------------------------------------------------------------ word builders
def salt_word(salt: int) -> str:
    return "workload.content_salt=%d" % salt


def closed_words(n: int, duration_s: int, salt: int) -> List[str]:
    """The words of a closed-population run (mode_miss, slurm/common.sh lines 380-385, and mode_closed, lines 532-541): the salt,
    then ``arrivals.closed_n`` and ``run.duration_s`` in the order those modes hand them to run_gen."""
    return [salt_word(salt), "arrivals.closed_n=%d" % n, "run.duration_s=%d" % duration_s]


def e2_words(arm: str, mult: str, *, duration_s: int, t_burst_s: int, salt: int,
             calib_file: Optional[str] = None, lambda_ref: Optional[float] = None, uncached_tokens_ref: Optional[float] = None,
             prereg_sha256: str, prereg_file: str, n_cap: Optional[Any] = None, burst_n: Optional[int] = None,
             burst_width_s: Optional[int] = None) -> List[str]:
    """The words of one E2 arm: the salt, then exactly the words e2_run (slurm/common.sh lines 471-481) hands to run_gen, then the
    words mode_burst (lines 500-515) adds for the arm: burst ``arrivals.burst.t_s=T``; noburst ``arrivals.burst=null``; capped
    ``arrivals.burst.t_s=T`` and ``gate.n_cap=<n_cap>``. ``mult`` is the text of the rate multiple. With ``calib_file`` the two
    references are ``"<calib_file>:lambda_miss_turns_based"`` and ``"<calib_file>:all_miss_uncached_tokens_per_s"`` as e2_run builds
    them; without it they are the numbers ``lambda_ref`` and ``uncached_tokens_ref`` (the shakedown). ``burst_n`` and ``burst_width_s``
    (a shortened burst, shakedown only) add ``arrivals.burst.n=`` and ``arrivals.burst.width_s=`` before t_s; None adds nothing.
    ``n_cap`` is an integer or the YAML text of GATE_N_CAP_YAML (for example ``"\\"mu_curve.json:n_cap\\""``)."""
    if arm not in ("burst", "noburst", "capped"):
        raise ValueError("arm must be burst, noburst or capped, got %r" % (arm,))
    if calib_file is not None:
        lam = '"%s:lambda_miss_turns_based"' % calib_file
        unc = '"%s:all_miss_uncached_tokens_per_s"' % calib_file
    else:
        if lambda_ref is None or uncached_tokens_ref is None:
            raise ValueError("without calib_file both lambda_ref and uncached_tokens_ref are needed")
        lam, unc = repr(float(lambda_ref)), repr(float(uncached_tokens_ref))
    words = [salt_word(salt), "arrivals.rate_mult=%s" % mult, "arrivals.lambda_ref=%s" % lam, "arrivals.uncached_tokens_ref=%s" % unc,
             'meta.prereg_sha256="%s"' % prereg_sha256, 'meta.prereg_file="%s"' % prereg_file,
             "arrivals.analysis_t_burst_s=%d" % t_burst_s, 'meta.arm="%s"' % arm, "run.duration_s=%d" % duration_s]
    shape = []
    if burst_n is not None:
        shape.append("arrivals.burst.n=%d" % burst_n)
    if burst_width_s is not None:
        shape.append("arrivals.burst.width_s=%d" % burst_width_s)
    if arm == "burst":
        words += shape + ["arrivals.burst.t_s=%d" % t_burst_s]
    elif arm == "noburst":
        words += ["arrivals.burst=null"]
    else:
        if n_cap is None:
            raise ValueError("the capped arm needs n_cap")
        words += shape + ["arrivals.burst.t_s=%d" % t_burst_s, "gate.n_cap=%s" % (n_cap,)]
    return words


def rotate(arms: Sequence[str], k: int) -> List[str]:
    k %= len(arms)
    return list(arms[k:]) + list(arms[:k])


# ------------------------------------------------------------------------------------------------ the writer
def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_list(*, list_id: str, stage: str, pin: str, cell: Dict[str, Any], env: Dict[str, str], allow: Dict[str, int],
               after: Dict[str, Any], sample_s: int, last_date: Optional[str], jobs: Dict[str, Dict[str, Any]],
               repo: Path = REPO, fmt: int = 1, start_gate: Optional[Dict[str, Any]] = None, fill: Optional[Dict[str, Any]] = None) -> bytes:
    """The bytes of a list. ``jobs``: name -> {"time_limit": "HH:MM:SS", "node_group": text or None, "runs": [spec, ...]}; a spec holds
    run_id, load, seed, duration_s, cache, arm and, for a session run, config, name and set. ``job``, ``order``, ``config_sha256``
    and the planned seconds are filled in here.
    ``fmt`` 2 writes format ``delta_run_list/2``: ``cell`` must then carry ``engine_label``, each job may carry ``exclude_nodes`` (a list of
    node names, default []), and ``start_gate`` and ``fill`` (None or the objects of runlist.py) are written into the header. With
    ``fmt`` 1 (the default; the bytes of the three shakedown lists) none of the four may be given."""
    if fmt not in (1, 2):
        raise ValueError("fmt must be 1 or 2, got %r" % (fmt,))
    if fmt == 1 and (start_gate is not None or fill is not None or any("exclude_nodes" in jd for jd in jobs.values())):
        raise ValueError("start_gate, fill and exclude_nodes need fmt=2 (format delta_run_list/2)")
    run_lines: List[Dict[str, Any]] = []
    job_table: Dict[str, Any] = {}
    for jn, jd in jobs.items():
        ids = []
        durs = []
        for order, spec in enumerate(jd["runs"], 1):
            sess = spec["load"] == "session"
            line = {"run_id": spec["run_id"], "job": jn, "order": order, "load": spec["load"],
                    "config": spec["config"] if sess else None,
                    "config_sha256": _sha256_file(repo / spec["config"]) if sess else None,
                    "name": spec["name"] if sess else None, "seed": spec["seed"], "duration_s": spec["duration_s"],
                    "set": list(spec["set"]) if sess else [], "cache": spec["cache"], "arm": spec.get("arm")}
            run_lines.append(line)
            ids.append(spec["run_id"])
            durs.append(spec["duration_s"])
        job_table[jn] = {"time_limit": jd["time_limit"], "planned_s": rl.planned_seconds(allow, durs), "runs": ids,
                         "node_group": jd.get("node_group")}
        if fmt == 2:
            job_table[jn]["exclude_nodes"] = list(jd.get("exclude_nodes", []))
    header = {"format": rl.FORMAT if fmt == 1 else rl.FORMAT_2, "list_id": list_id, "stage": stage, "pin": pin, "cell": cell, "env": env,
              "allow": allow, "after": after, "sample_s": sample_s, "last_date": last_date, "jobs": job_table}
    if fmt == 2:
        header["start_gate"] = start_gate
        header["fill"] = fill
    text = "".join(rl.canonical_line(o) + "\n" for o in [header] + run_lines)
    data = text.encode("utf-8")
    faults = rl.validate_text(data, str(repo))
    if faults:
        raise ValueError("the list %s is not valid:\n%s" % (list_id, "\n".join(faults)))
    return data


def write_list(path: Path, **kw: Any) -> bytes:
    data = build_list(**kw)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return data


# ------------------------------------------------------------------------------------------------ the shakedown
def shakedown_env(env_dir: Optional[Path] = None) -> Dict[str, str]:
    if env_dir is None:
        return dict(SHAKEDOWN_ENV)
    return {"pip_freeze_sglang_sha256": _sha256_file(env_dir / "pip_freeze_sglang.txt"),
            "pip_freeze_swapp_sha256": _sha256_file(env_dir / "pip_freeze_swapp.txt"),
            "hf_snapshot_sha256": _sha256_file(env_dir / "hf_snapshot.txt")}


def _shakedown_common(env: Dict[str, str]) -> Dict[str, Any]:
    import copy
    return {"stage": "shakedown", "pin": "record", "cell": copy.deepcopy(SHAKEDOWN_CELL), "env": env,
            "allow": dict(SHAKEDOWN_ALLOW), "after": copy.deepcopy(DEFAULT_AFTER), "sample_s": 1, "last_date": None}


def shakedown_lists(env: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, Any]]:
    """The inputs of the three shakedown lists, by file name."""
    env = env or dict(SHAKEDOWN_ENV)
    s1 = dict(_shakedown_common(env), list_id="shakedown_a40_s1", jobs={"s1": {"time_limit": "00:30:00", "node_group": None, "runs": [
        {"run_id": "s1_r1_miss_n8", "load": "session", "config": "configs/agentload_e0_miss.yaml", "name": "agentload_e0_miss",
         "seed": 0, "duration_s": 120, "set": closed_words(8, 120, 1), "cache": "off", "arm": None}]}})
    s2 = dict(_shakedown_common(env), list_id="shakedown_a40_s2", jobs={"s2": {"time_limit": "00:45:00", "node_group": None, "runs": [
        {"run_id": "s2_r1_closed_n8", "load": "session", "config": "configs/agentload_c_closed.yaml", "name": "agentload_c_closed",
         "seed": 0, "duration_s": 120, "set": closed_words(8, 120, 1), "cache": "on", "arm": None},
        {"run_id": "s2_r2_closed_n16", "load": "session", "config": "configs/agentload_c_closed.yaml", "name": "agentload_c_closed",
         "seed": 0, "duration_s": 120, "set": closed_words(16, 120, 2), "cache": "on", "arm": None}]}})
    arms = []
    for i, arm in enumerate(rotate(["burst", "noburst", "capped"], 2), 1):   # rotation 2: capped, burst, noburst
        arms.append({"run_id": "s3_r%d_%s" % (i, arm), "load": "session", "config": E2_CONFIG, "name": "agentload_e2_burst", "seed": 0,
                     "duration_s": 240, "cache": "on", "arm": arm,
                     "set": e2_words(arm, "1.0", duration_s=240, t_burst_s=SHAKEDOWN_T_BURST_S, salt=1,
                                     lambda_ref=SHAKEDOWN_LAMBDA_REF, uncached_tokens_ref=SHAKEDOWN_UNCACHED_REF,
                                     prereg_sha256="none", prereg_file="none", n_cap=SHAKEDOWN_N_CAP,
                                     burst_n=SHAKEDOWN_BURST_N, burst_width_s=SHAKEDOWN_BURST_WIDTH_S)})
    s3 = dict(_shakedown_common(env), list_id="shakedown_a40_s3", jobs={"s3": {"time_limit": "01:00:00", "node_group": None, "runs": arms}})
    return {"shakedown_a40_s1.jsonl": s1, "shakedown_a40_s2.jsonl": s2, "shakedown_a40_s3.jsonl": s3}


def shakedown_files(repo: Path = REPO, env_dir: Optional[Path] = None) -> Dict[str, bytes]:
    """File name -> the bytes of each shakedown list (nothing is written)."""
    env = shakedown_env(env_dir)
    return {fn: build_list(repo=repo, **kw) for fn, kw in shakedown_lists(env).items()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shakedown-a40", help="write the three shakedown lists")
    p.add_argument("--out-dir", default=None, help="default: runlists/ of the repository")
    p.add_argument("--repo", default=str(REPO))
    p.add_argument("--env-dir", default=None, help="a folder with pip_freeze_sglang.txt, pip_freeze_swapp.txt, hf_snapshot.txt (the real job's)")
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    out = Path(a.out_dir) if a.out_dir else repo / "runlists"
    env = shakedown_env(Path(a.env_dir)) if a.env_dir else None
    if env is not None and env != SHAKEDOWN_ENV:
        print("note: the hashes of %s differ from the built-in ones of job 24051561; the lists use these" % a.env_dir)
    files = {fn: build_list(repo=repo, **kw) for fn, kw in shakedown_lists(env or dict(SHAKEDOWN_ENV)).items()}
    out.mkdir(parents=True, exist_ok=True)
    for fn, data in files.items():
        with open(out / fn, "wb") as f:
            f.write(data)
        h = rl.parse_list(data)[0]
        jn = next(iter(h["jobs"]))
        print("%s sha256=%s planned_s=%d time_limit=%s" % (out / fn, hashlib.sha256(data).hexdigest(), h["jobs"][jn]["planned_s"],
                                                           h["jobs"][jn]["time_limit"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
