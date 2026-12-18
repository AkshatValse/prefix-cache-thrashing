"""The registration check of the P2 job path: the run list form ``p2_run_list/1`` and the check that a job makes before its
engine starts (second round of harness work, package D1; notes/P2_HARNESS_ROUND2_REGISTRATION_2026-11-13.md).

"FA" below is ``results/icml_p2/engine_test/freeze_a/FREEZE_A.md`` at commit f4b4266 (Freeze A); every rule cites its section
and lines there. This module changes no rule of FA. It imports nothing of the engine and needs only the standard library,
PyYAML and :mod:`agentload.config`, so the job glue can call it with the load generator's Python before the engine starts.

What the job path must do (FA Sec. 8 lines 1462-1465): refuse any run not on the list, refuse a job whose environment values
differ from the registered ones (FA Sec. 2.1 lines 509-521), refuse a stage 4 job whose time limit would end after the last date
(FA Sec. 2.1 lines 566-568), and stamp the registration's sha256 and the node into ``meta.json`` (the node is already in
``meta.slurm_env``; the sha256 goes in through ``meta.registration_sha256``). This module is the checkable half; the glue that
calls it is the next package.

Command line (one command, its result in its exit status and its output)::

    python -m agentload.registration check --run-list FILE --run-list-sha256 HEX --run-id ID --env-dir DIR \\
        --git-head SHA --time-limit TL [--start-time T] [--end-time T] --now T \\
        [--env-path NAME=PATH ...] [--repo-dir DIR] [--record FILE] [--last-date-scope all|stage4] [--gen-extra TEXT]

On a refusal it writes exactly one line beginning ``FATAL:`` to stderr, nothing to stdout, and exits with status 2. This holds
for a bad command line (a missing or unknown option) and for a record that cannot be written as well. On success
it writes the generator's arguments to stdout, one argument per line (``--config``, the path, then ``--set`` and ``k=v`` pairs),
writes the record (``--record``) and exits 0. ``python -m agentload.registration validate --run-list FILE`` checks a list alone
and prints its sha256 (for the person who writes the list).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from .config import StopRuleCfg, TreatmentCfg, _build, apply_overrides, config_from_dict, resolve_rate, \
    stop_rule_freeze_a_deviations

FORMAT = "p2_run_list/1"

# ------------------------------------------------------------------------------------------------ registered constants
# FA Sec. 2 line 458 and Sec. 2.1 line 511: "flag_check.txt, line sglang version: 0.5.22", "must be this line".
VERSION_LINE = "sglang version: 0.5.22"
# FA Sec. 2 line 459: HF revision of Qwen/Qwen2.5-7B-Instruct; Sec. 2.1 line 512: hf_snapshot.txt "must be the revision of Sec. 2".
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
# FA Sec. 2.1 lines 513-514 and 547: the three files whose sha256 must equal those of the first stage 1 job.
ENV_SHA_FILES = ("pip_freeze_sglang.txt", "pip_freeze_swapp.txt", "hf_snapshot.txt")
FLAG_FILE = "flag_check.txt"
# FA Sec. 2.1 lines 554-556 (default) and 558-562 (the alternative, only in Freeze B); row 18 of Sec. 12 (line 1701).
LAST_DATE_DEFAULT = datetime(2026, 12, 18, 0, 0, tzinfo=timezone(timedelta(hours=-6)))
LAST_DATE_ALTERNATIVE = datetime(2027, 1, 23, 0, 0, tzinfo=timezone(timedelta(hours=-6)))
# FA Sec. 2 lines 468-475: the cell's session law, turn count min(Geometric(1/15), cap); control cap 20, treated cap 40.
CELL_MEAN_TURNS = 15.0
CELL_CONTROL_CAP = 20
CELL_TREATED_CAP = 40
STAGES = ("0", "2", "3a", "3b", "4a", "4b", "5")
STAGE_4 = ("4a", "4b")
# FA Sec. 5.3 lines 1050-1051: the four fractions of each ladder, in ascending order (k = 1 .. 4).
LADDER_FRACTIONS = {0: (0.30, 0.40, 0.50, 0.60), 1: (0.40, 0.50, 0.60, 0.70)}
# FA Sec. 7.3 line 1190-1191 with Sec. 6.4 (runs 10, 10, 12, 16 per fraction, k = 1 .. 4 in ascending order).
OPEN_RUNS_PER_FRACTION = {1: 10, 2: 10, 3: 12, 4: 16}
# FA Sec. 7.6 line 1269-1270 (hold of the top stage) and Sec. 7.4 lines 1239-1242 (hold after the rollback).
HOLDS_TOP = (2400.0, 3600.0, 4800.0)
HOLDS_AFTER = (4800.0, 3600.0)
# FA Sec. 2.1 line 555: Slurm's End time is Nova's local time. CST (UTC-06:00) holds from 2026-11-01 to 2027-03-14, which
# covers both last dates (2026-12-18 and 2027-01-23); a list with another offset would read every zone-less Slurm time wrongly.
SLURM_UTC_OFFSET = "-06:00"
# FA Sec. 3.3 lines 683-685: the glue's planning allowances, 330 s per run and 1,200 s per job (p2_common.sh p2_time_budget).
ALLOW_PER_RUN_S = 330
ALLOW_PER_JOB_S = 1200
# FA Sec. 7.3 lines 1190-1193: every registered seed; the smoke's free seed (Sec. 7.4 line 1227) must not be one ("never
# repeat", line 1190), as p2_runlist.py refuses it too.
REGISTERED_SEEDS = frozenset({0, 1, 9001, 9002, *range(5000, 5004), *range(6000, 6003),
                              *(1000 * k + i for k, n in OPEN_RUNS_PER_FRACTION.items() for i in range(n))})
# Slurm keeps a time limit in whole minutes (sbatch rounds seconds up, so squeue %l would not print a listed 02:50:30): the
# form of p2_submit.sh with the seconds 00.
JOB_TIME_RE = re.compile(r"([0-9]+-)?[0-9]{1,2}:[0-9]{2}:00")

RUN_ID_RE = re.compile(r"p2\.(0|2|3a|3b|4a|4b|5)\.L([01])\.([a-z0-9-]+)\.s(0|[1-9][0-9]*)")
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")


class Refused(Exception):
    """A refusal of the check: its message is the text after ``FATAL: ``."""


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_slurm_duration(text: Optional[str]) -> Optional[int]:
    """Seconds of a Slurm time limit ``[D-]HH:MM:SS``, ``HH:MM:SS``, ``MM:SS`` or ``MM`` (as ``squeue -o %l`` and ``scontrol
    show job``'s ``TimeLimit=`` print it, and as ``sbatch --time`` takes it); None for ``UNLIMITED``, ``NOT_SET``, ``INVALID``,
    empty or unparsable text. The same forms as ``parse_slurm_time`` in slurm/common.sh."""
    if text is None:
        return None
    t = text.strip()
    if t in ("", "UNLIMITED", "NOT_SET", "INVALID", "N/A", "Unknown"):
        return None
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        if not d.isdigit():
            return None
        days = int(d)
    parts = t.split(":")
    if not all(p.isdigit() for p in parts) or not 1 <= len(parts) <= 3:
        return None
    nums = [int(p) for p in parts]
    if len(parts) == 3:
        h, m, s = nums
    elif "-" in text:                                # with a day part Slurm reads "D-HH" and "D-HH:MM" (sbatch --time)
        h, m, s = nums[0], (nums[1] if len(nums) == 2 else 0), 0
    elif len(parts) == 2:
        h, (m, s) = 0, nums
    else:
        h, m, s = 0, nums[0], 0                      # Slurm reads a bare number as minutes
    return days * 86400 + h * 3600 + m * 60 + s


def parse_offset(text: str) -> timezone:
    m = re.fullmatch(r"([+-])(\d\d):(\d\d)", text or "")
    if m is None:
        raise Refused(f"run list: slurm_utc_offset must look like -06:00, got {text!r}")
    sign = -1 if m.group(1) == "-" else 1
    return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))


def parse_time(text: Optional[str], local: timezone, what: str) -> Optional[datetime]:
    """An ISO time; one without a zone (Slurm prints ``2026-12-01T10:00:00``, Nova's local time, FA Sec. 2.1 line 555) is taken
    in the list's ``slurm_utc_offset``. None for ``Unknown``, ``N/A``, ``None`` or empty text (Slurm's words for no time)."""
    if text is None or text.strip() in ("", "Unknown", "N/A", "None", "NONE"):
        return None
    try:
        t = datetime.fromisoformat(text.strip())
    except ValueError:
        raise Refused(f"{what} {text!r} is not an ISO time")
    return t if t.tzinfo is not None else t.replace(tzinfo=local)


def _need(d: Dict[str, Any], key: str, where: str) -> Any:
    if not isinstance(d, dict) or key not in d:
        raise Refused(f"run list: {where} lacks {key!r}")
    return d[key]


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _sched(tr: Optional[Dict[str, Any]]) -> Optional[List[List[float]]]:
    return None if tr is None else [[float(t), float(p)] for t, p in tr["schedule"]]


# ------------------------------------------------------------------------------------------------ the list
def load_run_list(path: Path) -> Tuple[Dict[str, Any], bytes]:
    """The list's JSON and its bytes (the list's sha256 is that of these bytes)."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise Refused(f"run list {path} cannot be read: {e}")
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused(f"run list {path} is not JSON: {e}")
    if not isinstance(doc, dict):
        raise Refused(f"run list {path} is not a JSON object")
    return doc, data


def validate_run_list(doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Check the list's form and the rules of FA that a list alone can show; return its runs by run id. Every failure raises
    :class:`Refused`. The rules and their lines are in the note's field table."""
    if doc.get("format") != FORMAT:
        raise Refused(f"run list: format must be {FORMAT!r}, got {doc.get('format')!r}")
    fz = _need(doc, "freeze", "the list")
    name = _need(fz, "name", "freeze")
    if name not in ("A", "B"):
        raise Refused(f"run list: freeze.name must be 'A' (stages 0, 2, 3a) or 'B' (stages 3b, 4, 5), got {name!r}")
    # A Freeze A list is a record committed after its freeze (FA Sec. 7.3 lines 1194-1196) and names the freeze commit. A Freeze
    # B list is part of the Freeze B commit (FA Sec. 8 lines 1458-1460) and cannot hold that commit's own hash, so its commit is
    # null; it is bound to its freeze by the submission script, which checks that the list's bytes at the tagged commit have the
    # sha256 that the job is given (notes/P2_HARNESS_ROUND2_REGISTRATION_2026-11-13.md Sec. 2.1).
    fc = _need(fz, "commit", "freeze")
    if name == "A" and (not isinstance(fc, str) or HEX40.fullmatch(fc) is None):
        raise Refused(f"run list: freeze.commit of a Freeze A list must be 40 lower-case hex digits, got {fc!r}")
    if name == "B" and fc is not None:
        raise Refused(f"run list: freeze.commit of a Freeze B list must be null (the list is part of the Freeze B commit and "
                      f"cannot hold its hash; the submission script binds the list to the tag), got {fc!r}")
    if not isinstance(_need(fz, "tag", "freeze"), str) or not fz["tag"]:
        raise Refused("run list: freeze.tag must be a non-empty string")
    hc = _need(doc, "harness_commit", "the list")
    if not isinstance(hc, str) or HEX40.fullmatch(hc) is None:
        raise Refused(f"run list: harness_commit must be 40 lower-case hex digits, got {hc!r}")
    local = parse_offset(_need(doc, "slurm_utc_offset", "the list"))
    if doc["slurm_utc_offset"] != SLURM_UTC_OFFSET:
        raise Refused(f"run list: slurm_utc_offset must be {SLURM_UTC_OFFSET!r}, Nova's local time (CST) in which Slurm prints "
                      f"its times (FA Sec. 2.1 line 555), got {doc['slurm_utc_offset']!r}")
    if not isinstance(_need(doc, "last_date", "the list"), str):
        raise Refused(f"run list: last_date must be an ISO time with its zone, got {doc['last_date']!r}")
    last = parse_time(doc["last_date"], local, "run list: last_date")
    if last is None or datetime.fromisoformat(doc["last_date"]).tzinfo is None:
        raise Refused(f"run list: last_date must be an ISO time with its zone, got {doc['last_date']!r}")
    if last not in (LAST_DATE_DEFAULT, LAST_DATE_ALTERNATIVE):
        raise Refused(f"run list: last_date {doc['last_date']!r} is neither 2026-12-18T00:00:00-06:00 (the default) nor "
                      f"2027-01-23T00:00:00-06:00 (the alternative of row 18), FA Sec. 2.1 lines 554-562")
    if name == "A" and last != LAST_DATE_DEFAULT:
        raise Refused("run list: a Freeze A list has the default last date; the alternative can be registered only in Freeze B "
                      "(FA Sec. 2.1 line 558)")
    env = _need(doc, "environment_reference", "the list")
    if _need(env, "version_line", "environment_reference") != VERSION_LINE:
        raise Refused(f"run list: environment_reference.version_line must be {VERSION_LINE!r} (FA Sec. 2.1 line 511), "
                      f"got {env['version_line']!r}")
    if _need(env, "model_revision", "environment_reference") != MODEL_REVISION:
        raise Refused(f"run list: environment_reference.model_revision must be {MODEL_REVISION} (FA Sec. 2 line 459)")
    shas = _need(env, "sha256", "environment_reference")
    if not isinstance(shas, dict) or set(shas) != set(ENV_SHA_FILES) or \
            not all(isinstance(v, str) and HEX64.fullmatch(v) for v in shas.values()):
        raise Refused(f"run list: environment_reference.sha256 must give a 64-hex sha256 for exactly {list(ENV_SHA_FILES)}")
    if not isinstance(_need(env, "from_job", "environment_reference"), str) or not env["from_job"]:
        raise Refused("run list: environment_reference.from_job must name the first stage 1 job (FA Sec. 2.1 line 517)")
    l1 = _need(doc, "ladder_at_stage_1", "the list")
    if l1 not in (0, 1) or isinstance(l1, bool):
        raise Refused(f"run list: ladder_at_stage_1 must be 0 or 1, the ladder on which checks L, K, S of stage 1 passed "
                      f"(FA Sec. 5.3 lines 1050-1064), got {l1!r}")
    loads = _need(doc, "test_load", "the list")
    if not isinstance(loads, dict) or not all(k in ("0", "1") and _num(v) and v > 0 for k, v in loads.items()):
        raise Refused("run list: test_load must map the ladder '0' or '1' to a positive arrival rate (FA Sec. 6.3 lines 1119-1121)")
    runs = _need(doc, "runs", "the list")
    if not isinstance(runs, list) or not runs:
        raise Refused("run list: runs must be a non-empty list")
    by_id: Dict[str, Dict[str, Any]] = {}
    job_time: Dict[str, Any] = {}
    job_runs: Dict[str, List[Dict[str, Any]]] = {}
    for i, r in enumerate(runs):
        rid = _need(r, "run_id", f"runs[{i}]")
        if rid in by_id:
            raise Refused(f"run list: run id {rid} appears twice (a run that began sending is never repeated, FA Sec. 7.3 "
                          f"line 1202; the mandated repeats of Sec. 7.7 carry ladder 1 in their id)")
        _validate_run(r, name, loads, l1)
        jn, jt = r["job"]["name"], r["job"]["time"]
        job_runs.setdefault(jn, []).append(r)
        if jn in job_time and job_time[jn] != jt:
            raise Refused(f"run list: job {jn} has two --time values, {job_time[jn]!r} and {jt!r}")
        job_time[jn] = jt
        by_id[rid] = r
    # One open run per job (FA Sec. 7.3 line 1199; Sec. 7.4 lines 1236-1237). Only closed runs of stage 2 and smokes share a job.
    for jn, rs in job_runs.items():
        if len(rs) > 1 and not all(r["stage"] == "2" or (r["stage"] == "0" and r["kind"].startswith("smoke")) for r in rs):
            raise Refused(f"run list: job {jn} holds {len(rs)} runs ({', '.join(r['run_id'] for r in rs)}); one open run per "
                          f"job, only closed runs of stage 2 and smokes may share a job (FA Sec. 7.3 line 1199, Sec. 7.4 lines "
                          f"1236-1237)")
        # the job's --time must hold its runs with the glue's allowances (FA Sec. 3.3 lines 683-685), or p2_time_budget pre
        # refuses every job of the list on the node after its setup. This is the least --time; the run-list tool's is larger.
        need = sum(float(r["duration_s"]) + ALLOW_PER_RUN_S for r in rs) + ALLOW_PER_JOB_S
        tl = parse_slurm_duration(job_time[jn])
        if tl < need:
            raise Refused(f"run list: job {jn} has --time {job_time[jn]} ({tl} s), less than its runs need with the glue's "
                          f"allowances, {need:g} s = sum(duration_s + {ALLOW_PER_RUN_S}) + {ALLOW_PER_JOB_S} (FA Sec. 3.3 "
                          f"lines 683-685)")
    _validate_sets(by_id, name, l1)
    return by_id


def _validate_run(r: Dict[str, Any], freeze: str, loads: Dict[str, Any], ladder_at_stage_1: int) -> None:
    rid = r["run_id"]
    m = RUN_ID_RE.fullmatch(rid) if isinstance(rid, str) else None
    if m is None:
        raise Refused(f"run list: run id {rid!r} is not of the form p2.<stage>.L<ladder>.<kind>.s<seed>")
    stage, ladder, kind, seed = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    for k, want in (("stage", stage), ("ladder", ladder), ("kind", kind), ("seed", seed)):
        if type(r.get(k)) is not type(want) or r.get(k) != want:          # 9001.0 or True is not the int of the id
            raise Refused(f"run list: run {rid}: field {k} is {r.get(k)!r}, its id says {want!r}")
    # Which stages and ladders a list holds. A Freeze A list holds stages 0, 2 and 3a (FA Sec. 7.3 lines 1194-1196) at the
    # ladder on which stage 1 passed: if check K failed on ladder 0, the ladder moved up at stage 1 and every later stage runs at
    # ladder 1's test load (FA Sec. 5.3 lines 1057, 1060-1064; Sec. 7.4 lines 1229, 1234; Sec. 7.6 line 1266). A Freeze B list
    # holds stages 3b, 4 and 5 (Sec. 8 lines 1458-1460). If the ladder did not move at stage 1, it holds them on ladder 0 with
    # the ladder-1 alternative, and stage 3a only as the mandated ladder-1 repeat after the one shift (Sec. 7.7 lines 1290-1295).
    # If it moved at stage 1, the shift is no longer available (Sec. 5.3 line 1064, Sec. 7.7 line 1296): no repeat, ladder 1 only.
    if freeze == "A" and (stage not in ("0", "2", "3a") or ladder != ladder_at_stage_1):
        raise Refused(f"run list: run {rid}: a Freeze A list holds stages 0, 2 and 3a at the ladder of stage 1, here ladder "
                      f"{ladder_at_stage_1} (FA Sec. 7.3 lines 1194-1196, Sec. 5.3 lines 1057-1064)")
    if freeze == "B" and stage in ("0", "2"):
        raise Refused(f"run list: run {rid}: a Freeze B list holds stages 3b, 4 and 5 and the ladder-1 repeat of stage 3a "
                      f"(FA Sec. 8 lines 1458-1460, Sec. 7.7 lines 1292-1294)")
    if freeze == "B" and ladder_at_stage_1 == 0 and stage == "3a" and ladder != 1:
        raise Refused(f"run list: run {rid}: stage 3a in a Freeze B list is only the ladder-1 repeat after the one shift "
                      f"(FA Sec. 7.7 lines 1292-1294)")
    if freeze == "B" and ladder_at_stage_1 == 1 and (stage == "3a" or ladder != 1):
        raise Refused(f"run list: run {rid}: the ladder moved at stage 1, so the shift of Sec. 7.7 and its repeat of stage 3a "
                      f"and CONST0 are not available and every run is at ladder 1 (FA Sec. 5.3 line 1064, Sec. 7.7 line 1296)")
    job = _need(r, "job", f"run {rid}")
    if not isinstance(_need(job, "name", f"run {rid} job"), str) or not job["name"]:
        raise Refused(f"run list: run {rid}: job.name must be a non-empty string")
    jt = _need(job, "time", f"run {rid} job")
    if not isinstance(jt, str) or JOB_TIME_RE.fullmatch(jt) is None or not parse_slurm_duration(jt):
        raise Refused(f"run list: run {rid}: job.time must be a Slurm --time [D-]HH:MM:00 above zero, such as 02:50:00 (Slurm "
                      f"keeps whole minutes, and 0 means no limit), got {job['time']!r} (FA Sec. 3.5 item 2 lines 821-823 "
                      f"needs it)")
    cfg = _need(r, "config", f"run {rid}")
    if not isinstance(_need(cfg, "path", f"run {rid} config"), str) or not cfg["path"] or \
            not isinstance(_need(cfg, "sha256", f"run {rid} config"), str) or HEX64.fullmatch(cfg["sha256"]) is None:
        raise Refused(f"run list: run {rid}: config needs a path and a 64-hex sha256 (FA Sec. 7.3 line 1195)")
    cp = cfg["path"]
    if "\\" in cp or cp.startswith("/") or re.match(r"[A-Za-z]:", cp) or ".." in cp.split("/"):
        raise Refused(f"run list: run {rid}: config.path must be a relative path inside the harness checkout, with / and no "
                      f"'..' (the checkout whose commit the check compares, FA Sec. 7.3 line 1195), got {cp!r}")
    arr = _need(r, "arrivals", f"run {rid}")
    H = _need(r, "duration_s", f"run {rid}")
    if not _num(H) or H <= 0:
        raise Refused(f"run list: run {rid}: duration_s must be a positive number, got {H!r}")
    tr = _need(r, "treatment", f"run {rid}")
    sr = _need(r, "stop_rule", f"run {rid}")
    if tr is not None:
        if not isinstance(tr, dict) or set(tr) != {"max_turns", "schedule"}:
            raise Refused(f"run list: run {rid}: treatment must be null or exactly {{max_turns, schedule}}")
        if type(tr["max_turns"]) is not int or tr["max_turns"] != CELL_TREATED_CAP:
            raise Refused(f"run list: run {rid}: treatment.max_turns must be {CELL_TREATED_CAP} (FA Sec. 2 lines 469, 498-500)")
        if not isinstance(tr["schedule"], list) or not all(isinstance(s, list) and len(s) == 2 and all(_num(v) for v in s)
                                                           for s in tr["schedule"]):
            raise Refused(f"run list: run {rid}: treatment.schedule must be a list of [t_start_s, p] pairs")
    if sr is not None:
        if isinstance(sr, dict):
            for k in ("min_followups", "k_bins", "min_backlog", "event_min_backlog"):
                if k in sr and type(sr[k]) is not int:          # the configuration loader refuses 5.0 on the node
                    raise Refused(f"run list: run {rid}: stop_rule.{k} must be an integer, got {sr[k]!r}")
        try:
            dev = stop_rule_freeze_a_deviations(_build(StopRuleCfg, sr, "stop_rule"))
        except (KeyError, TypeError, ValueError) as e:
            raise Refused(f"run list: run {rid}: stop_rule block is not a stop-rule block: {e}")
        if dev:
            raise Refused(f"run list: run {rid}: stop_rule deviates from the registered values of FA Sec. 7.1 and 7.2 in {dev}")
    frac = r.get("fraction")
    sched = _sched(tr)
    rate_ok = lambda: (isinstance(arr, dict) and arr.get("kind") == "constant" and set(arr) == {"kind", "rate"}
                       and str(ladder) in loads and arr["rate"] == loads[str(ladder)])

    def need(cond: bool, rule: str) -> None:
        if not cond:
            raise Refused(f"run list: run {rid}: {rule}")

    open_rule = f"arrivals must be {{kind: constant, rate}} with the test load of ladder {ladder} (FA Sec. 6.3 lines 1119-1121)"
    if stage == "0":
        if re.fullmatch(r"smoke(-\d+)?", kind):
            need(H <= 1800, "the smoke is at most 1,800 s (FA Sec. 7.4 line 1227)")
            closed = isinstance(arr, dict) and arr.get("kind") == "closed"
            need(closed or sched == [[0.0, 1.0]], "the smoke is a closed-population run or a run at p = 1 (FA Sec. 7.4 line 1227)")
            if closed:
                need(set(arr) == {"kind", "closed_n"} and type(arr["closed_n"]) is int and arr["closed_n"] >= 1,
                     "a closed smoke has arrivals exactly {kind: closed, closed_n} with an integer population >= 1")
            need(seed not in REGISTERED_SEEDS, "the smoke's seed is free but not one that FA Sec. 7.3 lines 1190-1193 give "
                                               "another run (seeds never repeat, line 1190)")
            need(sr is None, "the stop rule is off in every run but the stop-rule shakedown and stage 4 (FA Sec. 7.2 lines 1184-1186)")
        elif kind == "shake-stop":
            need(seed == 9001 and H == 8400, "the stop-rule shakedown has seed 9001 and horizon 8,400 s (FA Sec. 7.4 line 1229)")
            need(sched == [[0.0, 1.0]], "the stop-rule shakedown is at p = 1 (FA Sec. 7.4 line 1229)")
            need(sr is not None, "the stop rule is on in the stop-rule shakedown (FA Sec. 7.2 line 1184, Sec. 7.4 line 1229)")
            need(rate_ok(), open_rule)
        elif kind == "shake-rollback":
            need(seed == 9002 and H == 8400, "the rollback shakedown has seed 9002 and 8,400 s (FA Sec. 7.4 line 1234)")
            need(sched == [[0.0, 0.0], [1200.0, 1.0], [3600.0, 0.0]],
                 "the rollback shakedown's schedule is p = 0 for 1,200 s, p = 1 for 2,400 s, p = 0 for 4,800 s (FA Sec. 7.4 line 1234)")
            need(sr is None, "the stop rule is off in the rollback shakedown (FA Sec. 7.2 line 1186)")
            need(rate_ok(), open_rule)
        else:
            need(False, f"kind {kind!r} is not a run of stage 0 (smoke, shake-stop, shake-rollback; FA Sec. 7.4)")
    elif stage == "2":
        mk = re.fullmatch(r"closed-n(\d+)", kind)
        need(mk is not None, f"kind {kind!r} is not a run of stage 2 (closed-n<population>; FA Sec. 7.5)")
        n = int(mk.group(1))
        need(seed in (0, 1), "stage 2 has seed 0 and the second seed 1 (FA Sec. 7.3 line 1192, Sec. 7.5 line 1255)")
        need(H == 5400, "stage 2 runs are 5,400 s (FA Sec. 7.5 line 1246)")
        need(n >= 4 and n % 4 == 0, "stage 2 populations are multiples of 4 and at least 4 (FA Sec. 7.5 lines 1247-1249)")
        need(isinstance(arr, dict) and arr == {"kind": "closed", "closed_n": n} and type(arr["closed_n"]) is int,
             "arrivals must be {kind: closed, closed_n} with the population of the id (FA Sec. 7.5 line 1247)")
        need(sched == [[0.0, 0.5]], "stage 2 is the mix at p = 0.5 (FA Sec. 7.5 line 1246)")
        need(sr is None, "the stop rule is off outside stage 4 and the stop-rule shakedown (FA Sec. 7.2 lines 1184-1186)")
    elif stage == "3a":
        need(kind == "alltreated", f"kind {kind!r} is not a run of stage 3a (alltreated; FA Sec. 7.6)")
        need(6000 <= seed <= 6002 and H == 3600, "stage 3a: seeds 6000 to 6002, 3,600 s (FA Sec. 7.6 line 1266)")
        need(sched == [[0.0, 1.0]], "stage 3a is at p = 1 (FA Sec. 7.6 line 1266)")
        need(sr is None, "the stop rule is off in stage 3a (FA Sec. 7.2 line 1185, Sec. 7.6 line 1266)")
        need(rate_ok(), open_rule)
    elif stage in ("3b", "5"):
        need(kind == ("const0" if stage == "3b" else "rollback"),
             f"kind {kind!r} is not a run of stage {stage} ({'const0' if stage == '3b' else 'rollback'})")
        need(5000 <= seed <= 5003, "CONST0 and rollback runs: seeds 5000 to 5003 (FA Sec. 7.3 line 1191)")
        lengths = {1200 + 2400 + a + b for a in HOLDS_TOP for b in HOLDS_AFTER}
        need(H in lengths, "the length is 1,200 + 2,400 + (hold of the top stage) + (hold after the rollback) (FA Sec. 7.7 "
                           "lines 1280-1282)")
        if stage == "3b":
            need(sched in (None, [[0.0, 0.0]]), "CONST0 is at p = 0 (FA Sec. 7.7 line 1280)")
        else:
            top = [h for h in HOLDS_TOP if any(abs(3600 + h + b - H) < 1e-9 for b in HOLDS_AFTER)]
            need(any(sched == [[0.0, 0.0], [1200.0, 0.5], [3600.0, 1.0], [3600.0 + h, 0.0]] for h in top),
                 "the rollback schedule is 0 for 1,200 s, 0.5 for 2,400 s, 1 for the hold of stage 3a, then 0 for the hold "
                 "after the rollback (FA Sec. 7.10 line 1378)")
        need(sr is None, "the stop rule is off in CONST0 and the rollback runs (FA Sec. 7.2 line 1185)")
        need(rate_ok(), open_rule)
    else:                                                  # 4a, 4b
        mk = re.fullmatch(r"open-f([1-4])", kind)
        need(mk is not None, f"kind {kind!r} is not an open run of stage 4 (open-f<k>, k = 1 .. 4)")
        k = int(mk.group(1))
        need((stage == "4a") == (k == 4), "stage 4a runs the top fraction (k = 4), stage 4b the other three (FA Sec. 7.9 "
                                          "line 1363)")
        need(1000 * k <= seed < 1000 * k + OPEN_RUNS_PER_FRACTION[k],
             f"open run i of fraction k has seed 1000 k + i, i < {OPEN_RUNS_PER_FRACTION[k]} (FA Sec. 7.3 line 1190, Sec. 6.4)")
        need(3600 <= H <= 8400 and abs(H / 600 - round(H / 600)) < 1e-9,
             "the horizon is a multiple of 600 s in [3,600, 8,400] (FA Sec. 6.4 line 1128, Sec. 7.9 line 1372)")
        need(_num(frac) and 0 < frac <= 1, "an open run gives its fraction (0 < p <= 1)")
        need(sched == [[0.0, float(frac)]], "an open run is at its constant fraction (FA Sec. 7.3 line 1190)")
        need(rate_ok(), open_rule)
    if stage not in STAGE_4:
        need(frac is None, "only an open run of stage 4 has a fraction")


def _validate_sets(by_id: Dict[str, Dict[str, Any]], freeze: str = "A", ladder_at_stage_1: int = 0) -> None:
    """Rules over several runs: nothing added or dropped (FA Sec. 7.3 lines 1208-1211), one fraction and one horizon per
    (ladder, k) and the fractions ascending in k (Sec. 7.3 line 1190, Sec. 6.4 line 1128), the stop rule on in all or none of
    stage 4 of a ladder (Sec. 7.2 lines 1182-1184), CONST0 and the rollback runs of one ladder of one length, one CONST0 form and
    one rollback schedule (Sec. 7.7 lines 1280-1283, Sec. 7.10 line 1378), stage 2 the four populations n, n + 4, n + 8, n + 12
    per seed and the same four for both seeds (Sec. 7.5 lines 1246-1247, 1255-1256), and a Freeze B list complete (Sec. 8 lines
    1458-1460: CONST0 and the 48 open runs of the ladder of stage 1, and with the ladder-1 alternative its repeat of stage 3a,
    CONST0 and 48 open runs; stage 5 stays optional, Sec. 7.4 lines 1239-1242)."""
    groups: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for r in by_id.values():
        key = (r["stage"], r["ladder"], re.sub(r"-\d+$", "", r["kind"]) if r["kind"].startswith("smoke") else
               (r["kind"] if not r["kind"].startswith("closed-n") else "closed"))
        groups.setdefault(key, []).append(r)
    for (stage, ladder, kind), rs in groups.items():
        seeds = sorted(r["seed"] for r in rs)
        want = None
        if stage == "3a":
            want = [6000, 6001, 6002]
        elif stage in ("3b", "5"):
            want = [5000, 5001, 5002, 5003]
        elif stage in STAGE_4:
            k = int(kind[-1])
            want = list(range(1000 * k, 1000 * k + OPEN_RUNS_PER_FRACTION[k]))
            if len({r["fraction"] for r in rs}) != 1:
                raise Refused(f"run list: fraction {k} of ladder {ladder} has more than one p")
            if len({float(r["duration_s"]) for r in rs}) != 1:
                raise Refused(f"run list: fraction {k} of ladder {ladder} has the horizons "
                              f"{sorted({r['duration_s'] for r in rs})}; a fraction has one horizon H (FA Sec. 6.4 line 1128, "
                              f"Sec. 8 line 1459)")
        if want is not None and seeds != want:
            raise Refused(f"run list: stage {stage} {kind} of ladder {ladder} has seeds {seeds}, the list must hold exactly "
                          f"{want} (FA Sec. 7.3 lines 1190-1193 and 1208-1211)")
        if stage == "2":
            pops = {}
            for s in sorted(set(seeds)):
                ns = sorted(int(r["kind"][len("closed-n"):]) for r in rs if r["seed"] == s)
                if len(ns) != 4 or ns != [ns[0] + 4 * i for i in range(4)]:
                    raise Refused(f"run list: stage 2 seed {s} has populations {ns}, it must have n, n + 4, n + 8, n + 12 "
                                  f"(FA Sec. 7.5 line 1247)")
                pops[s] = ns
            if len({tuple(v) for v in pops.values()}) > 1:
                raise Refused(f"run list: stage 2 of ladder {ladder} has the populations {pops} by seed; the second seed runs "
                              f"'the same four populations' (FA Sec. 7.5 lines 1255-1256)")
    for ladder in (0, 1):
        s4 = [r for r in by_id.values() if r["stage"] in STAGE_4 and r["ladder"] == ladder]
        if s4:
            ks = sorted({int(r["kind"][-1]) for r in s4})
            if ks != [1, 2, 3, 4]:
                raise Refused(f"run list: stage 4 of ladder {ladder} has fractions {ks}, it must have all four (48 open runs, "
                              f"FA Sec. 7.3 lines 1208-1211, Sec. 8 lines 1458-1460)")
            ps = [next(r["fraction"] for r in s4 if int(r["kind"][-1]) == k) for k in ks]
            if any(abs(p - q) > 1e-12 for p, q in zip(ps, LADDER_FRACTIONS[ladder])):
                raise Refused(f"run list: the fractions of ladder {ladder} are {ps}; the ladder's are "
                              f"{list(LADDER_FRACTIONS[ladder])} for k = 1 .. 4 (FA Sec. 5.3 lines 1050-1051)")
            if len({r["stop_rule"] is None for r in s4}) != 1:
                raise Refused(f"run list: the stop rule must be on in every open run of stage 4 of ladder {ladder} or in none "
                              f"(FA Sec. 7.2 lines 1182-1184)")
        lens = {r["duration_s"] for r in by_id.values() if r["stage"] in ("3b", "5") and r["ladder"] == ladder}
        if len(lens) > 1:
            raise Refused(f"run list: CONST0 and the rollback runs of ladder {ladder} have the lengths {sorted(lens)}; they share "
                          f"one length (FA Sec. 7.7 lines 1280-1283)")
        # one hold of stage 3a per ladder (FA Sec. 7.10 line 1378): every rollback run of the ladder has the same schedule, and
        # CONST0 one form (null or [[0, 0]], registration note Sec. 2.3 point 4) for the four runs
        scheds = {json.dumps(_sched(r["treatment"])) for r in by_id.values() if r["stage"] == "5" and r["ladder"] == ladder}
        if len(scheds) > 1:
            raise Refused(f"run list: the rollback runs of ladder {ladder} have {len(scheds)} different schedules; they share "
                          f"the one hold of stage 3a (FA Sec. 7.10 line 1378, Sec. 7.7 lines 1280-1283)")
        forms = {json.dumps(_sched(r["treatment"])) for r in by_id.values() if r["stage"] == "3b" and r["ladder"] == ladder}
        if len(forms) > 1:
            raise Refused(f"run list: the CONST0 runs of ladder {ladder} mix a null treatment and [[0, 0]]; one form per ladder")
    if freeze == "B":
        # completeness of a Freeze B list (FA Sec. 8 lines 1458-1460; Sec. 7.3 lines 1208-1211: none is dropped). The seed
        # sets above make every listed group whole; here each group that must be there is there.
        ladders = [ladder_at_stage_1]
        if ladder_at_stage_1 == 0 and any(r["ladder"] == 1 for r in by_id.values()):
            ladders.append(1)                                   # the ladder-1 alternative (Sec. 7.7 lines 1290-1295)
        for ladder in ladders:
            have = {(r["stage"], int(r["kind"][-1]) if r["stage"] in STAGE_4 else 0)
                    for r in by_id.values() if r["ladder"] == ladder}
            want = [("3b", 0), ("4a", 4), ("4b", 1), ("4b", 2), ("4b", 3)]
            if ladder == 1 and ladder_at_stage_1 == 0:
                want.append(("3a", 0))                          # the mandated repeat of stage 3a (Sec. 7.7 lines 1292-1294)
            missing = [w for w in want if w not in have]
            if missing:
                names = ", ".join("stage 3a (the ladder-1 repeat)" if s == "3a" else "CONST0 (stage 3b)" if s == "3b" else
                                  f"stage {s} fraction {k}" for s, k in missing)
                raise Refused(f"run list: the Freeze B list lacks on ladder {ladder}: {names}; it holds CONST0 and the 48 open "
                              f"runs of the ladder of stage 1, and with the ladder-1 alternative also its repeat of stage 3a, "
                              f"CONST0 and 48 open runs (FA Sec. 8 lines 1458-1460, Sec. 7.3 lines 1208-1211, Sec. 7.7 lines "
                              f"1290-1295)")


# ------------------------------------------------------------------------------------------------ the check
def generator_args(run: Dict[str, Any], registration_sha256: str) -> List[str]:
    """The load generator's arguments of a listed run, one per element: ``--config PATH`` and ``--set k=v`` pairs. Every value is
    JSON, which is YAML, so ``agentload.config.apply_overrides`` reads strings as strings (a sha256 of digits only stays a
    string). The treatment and stop-rule blocks come from the list only; a null block gives no ``--set``, and the configuration
    file must not carry one (checked in :func:`check`)."""
    sets: List[Tuple[str, Any]] = [("run.seed", run["seed"]), ("run.duration_s", run["duration_s"])]
    arr = run["arrivals"]
    if arr["kind"] == "closed":
        sets += [("arrivals.kind", "closed"), ("arrivals.closed_n", arr["closed_n"])]
    else:
        sets += [("arrivals.kind", "constant"), ("arrivals.rate", arr["rate"])]
    if run["treatment"] is not None:
        sets.append(("workload.treatment", run["treatment"]))
    if run["stop_rule"] is not None:
        sets.append(("run.stop_rule", run["stop_rule"]))
    sets += [("meta.registration_sha256", registration_sha256), ("meta.run_id", run["run_id"]), ("meta.stage", run["stage"])]
    out = ["--config", run["config"]["path"]]
    for k, v in sets:
        out += ["--set", f"{k}={json.dumps(v, separators=(', ', ': '))}"]
    return out


def _check_effective(run: Dict[str, Any], repo: Path, args: List[str]) -> None:
    """Load the run's configuration with the generator's arguments through agentload.config (it validates), and check that the
    effective configuration is the listed run: the cell's law (FA Sec. 2 lines 468-475), the seed, horizon, arrivals and the two
    blocks of the list, and no block in the file itself."""
    rid = run["run_id"]
    path = repo / run["config"]["path"]
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if (raw.get("workload") or {}).get("treatment") is not None or (raw.get("run") or {}).get("stop_rule") is not None:
        raise Refused(f"run {rid}: the configuration file {run['config']['path']} carries a treatment or stop-rule block; these "
                      f"come from the run list only")
    sets = [args[i + 1] for i in range(2, len(args), 2)]
    eff = apply_overrides(raw, sets)
    try:
        cfg = config_from_dict(eff)
    except (KeyError, TypeError, ValueError) as e:
        raise Refused(f"run {rid}: the configuration with the list's values does not validate: {e}")
    w, a = cfg.workload, cfg.arrivals
    if float(w.mean_turns) != CELL_MEAN_TURNS or w.max_turns != CELL_CONTROL_CAP:
        raise Refused(f"run {rid}: the configuration's law is mean_turns {w.mean_turns}, max_turns {w.max_turns}; the cell's is "
                      f"{CELL_MEAN_TURNS:g} with the control cap {CELL_CONTROL_CAP} (FA Sec. 2 lines 468-475)")
    if a.burst is not None or a.batch is not None or a.ramp or a.rate_mult is not None or a.lambda_ref is not None:
        raise Refused(f"run {rid}: the configuration's arrivals carry a burst, batch, ramp, rate_mult or lambda_ref; a listed run "
                      f"has only the list's rate or population (FA Sec. 2 line 500: no burst)")
    if a.kind != run["arrivals"]["kind"]:
        raise Refused(f"run {rid}: the effective arrival kind is {a.kind!r}, the list's is {run['arrivals']['kind']!r}")
    if run["arrivals"]["kind"] == "closed" and a.closed_n != run["arrivals"]["closed_n"]:
        raise Refused(f"run {rid}: the effective population is {a.closed_n!r}, the list's is {run['arrivals']['closed_n']!r}")
    if run["arrivals"]["kind"] == "constant" and resolve_rate(a, repo) != float(run["arrivals"]["rate"]):
        raise Refused(f"run {rid}: the effective arrival rate is not the list's")
    if cfg.metrics.live_context_gauge is not True:
        raise Refused(f"run {rid}: the configuration does not record metrics.live_context_gauge; without it signal 5 of FA "
                      f"Sec. 7.11 is dropped (lines 1447-1448; notes/P2_HARNESS_ROUND2_GAUGE_2026-11-13.md Sec. 4 point 2)")
    tr = w.treatment
    got_tr = None if tr is None else {"max_turns": tr.max_turns, "schedule": [[float(t), float(p)] for t, p in tr.schedule]}
    if got_tr != (None if run["treatment"] is None else {"max_turns": run["treatment"]["max_turns"],
                                                         "schedule": _sched(run["treatment"])}):
        raise Refused(f"run {rid}: the effective treatment block is not the list's")
    if run["stop_rule"] is not None and stop_rule_freeze_a_deviations(cfg.run.stop_rule):
        raise Refused(f"run {rid}: the effective stop rule deviates from FA Sec. 7.2 in "
                      f"{stop_rule_freeze_a_deviations(cfg.run.stop_rule)}")
    if run["stop_rule"] is None and cfg.run.stop_rule is not None:
        raise Refused(f"run {rid}: the effective configuration has a stop rule the list does not give")
    if cfg.run.seed != run["seed"] or float(cfg.run.duration_s) != float(run["duration_s"]):
        raise Refused(f"run {rid}: the effective seed or duration_s is not the list's")


def check_checkout_clean(repo: Path) -> Dict[str, Any]:
    """Refuse a harness checkout that has changes to tracked files (decision 6 of P2_DECISIONS_2026-11-13; registration note
    Sec. 4 point 18). A run that began sending is never repeated (FA Sec. 7.3 line 1202) and the run list names the harness commit
    (line 1195), so the code that runs must be that commit's: the head hash alone does not say so when a tracked file is edited.

    The test is ``git --no-optional-locks -C REPO status --porcelain --untracked-files=no`` printing nothing. ``--no-optional-locks``
    because two jobs of the two chains may start in one clone at the same moment and must not fight over the index lock; untracked
    files are left out because the jobs write logs and results into the clone. A git call that cannot run or fails is a refusal,
    never a pass. A directory below a repository's top level (for example a plain directory inside some other work tree) is not
    the harness checkout and is refused too. Returns the fact for the record."""
    base = ["git", "--no-optional-locks", "-C", str(repo)]

    def git(*a: str) -> str:
        try:
            r = subprocess.run([*base, *a], capture_output=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            raise Refused(f"the harness checkout {repo} cannot be checked for local edits: git could not run "
                          f"({type(e).__name__}: {e}); a failed check is a refusal (decision 6)")
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", "replace").strip() or f"exit status {r.returncode}"
            raise Refused(f"the harness checkout {repo} cannot be checked for local edits: git {' '.join(a)} failed ({err}); "
                          f"a failed check is a refusal (decision 6)")
        return r.stdout.decode("utf-8", "replace")

    if git("rev-parse", "--show-cdup").strip() != "":
        raise Refused(f"{repo} is not the top level of a git checkout, so it is not the harness checkout (decision 6)")
    out = git("status", "--porcelain", "--untracked-files=no")
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if lines:
        shown = "; ".join(ln.strip() for ln in lines[:5])
        more = f" (and {len(lines) - 5} more)" if len(lines) > 5 else ""
        raise Refused(f"the harness checkout {repo} has {len(lines)} changed tracked path(s): {shown}{more}; a run list names a "
                      f"harness commit and the code that runs must be that commit's (FA Sec. 7.3 lines 1195 and 1202, Sec. 7.4 "
                      f"lines 1221-1225)")
    return {"clean": True, "changed_tracked_paths": 0,
            "command": "git --no-optional-locks -C <repo-dir> status --porcelain --untracked-files=no"}


def check(run_list: Path, expected_sha256: str, run_id: str, env_dir: Path, git_head: str, time_limit: Optional[str],
          now: str, start_time: Optional[str] = None, end_time: Optional[str] = None,
          env_paths: Sequence[str] = (), repo_dir: Path = Path("."), last_date_scope: str = "all",
          gen_extra: Optional[str] = None) -> Tuple[List[str], Dict[str, Any]]:
    """The check of a job before its engine starts. Returns (generator arguments, record); raises :class:`Refused`.

    Order of the refusals: GEN_EXTRA; the list's sha256; the list's form; the run id; the harness commit; the harness checkout's
    cleanliness (no change to a tracked file); the configuration's sha256; the effective configuration; the job's --time; the end
    time against the last date; the environment files."""
    if last_date_scope not in ("all", "stage4"):
        raise Refused(f"--last-date-scope must be all or stage4, got {last_date_scope!r}")
    if gen_extra is not None and gen_extra.strip():
        raise Refused(f"GEN_EXTRA is set ({gen_extra.strip()!r}); a registered run takes its values from the run list only "
                      f"(FA Sec. 2 lines 498-501, the job path binds the treatment)")
    doc, data = load_run_list(Path(run_list))
    got = hashlib.sha256(data).hexdigest()
    if got != expected_sha256:
        raise Refused(f"run list {run_list} has sha256 {got}, expected {expected_sha256}")
    runs = validate_run_list(doc)
    if run_id not in runs:
        raise Refused(f"run id {run_id!r} is not on the run list {run_list} (FA Sec. 8 line 1462: the job path refuses any run "
                      f"not on the list)")
    run = runs[run_id]
    if git_head != doc["harness_commit"]:
        raise Refused(f"the harness checkout is at {git_head!r}, the run list names harness commit {doc['harness_commit']} "
                      f"(FA Sec. 7.3 line 1195, Sec. 7.4 lines 1221-1225)")
    repo = Path(repo_dir)
    checkout = check_checkout_clean(repo)
    cpath = repo / run["config"]["path"]
    if not cpath.is_file():
        raise Refused(f"run {run_id}: configuration {cpath} does not exist")
    csha = sha256_file(cpath)
    if csha != run["config"]["sha256"]:
        raise Refused(f"run {run_id}: configuration {run['config']['path']} has sha256 {csha}, the list gives "
                      f"{run['config']['sha256']}")
    args = generator_args(run, got)
    _check_effective(run, repo, args)
    # the job's time limit and end time (FA Sec. 3.5 item 2 lines 821-823; Sec. 2.1 lines 554-556 and 566-568)
    local = parse_offset(doc["slurm_utc_offset"])
    listed = parse_slurm_duration(run["job"]["time"])
    tl = parse_slurm_duration(time_limit)
    if tl is None:
        raise Refused(f"the job's time limit {time_limit!r} is unknown or unlimited; the list gives --time {run['job']['time']}")
    if tl != listed:
        raise Refused(f"the job's time limit {time_limit} ({tl} s) differs from the --time {run['job']['time']} ({listed} s) "
                      f"that the run list gives job {run['job']['name']} (FA Sec. 3.5 item 2 lines 821-823)")
    t_now = parse_time(now, local, "--now")
    if t_now is None:
        raise Refused("the current time (--now) is unknown")
    t_start = parse_time(start_time, local, "--start-time")
    t_end = parse_time(end_time, local, "--end-time")
    ends = [t for t in (t_end, None if t_start is None else t_start + timedelta(seconds=tl)) if t is not None]
    last = parse_time(doc["last_date"], local, "last_date")
    end = max(ends + [t_now]) if ends else None
    applies = last_date_scope == "all" or run["stage"] in STAGE_4
    if applies and end is None:
        raise Refused(f"the job's end time is unknown (neither --end-time nor --start-time given or known); the job of every "
                      f"registered run must end before the last date {doc['last_date']} (FA Sec. 2.1 lines 554-556)")
    if applies and end >= last:
        raise Refused(f"the job ends at {end.isoformat()}, not before the last date {doc['last_date']} (FA Sec. 2.1 lines "
                      f"554-556 and 566-568)")
    # the environment (FA Sec. 2.1 lines 509-521 and 547-548)
    env_dir = Path(env_dir)
    ref = doc["environment_reference"]
    files: Dict[str, Dict[str, Any]] = {}
    for name in (FLAG_FILE, *ENV_SHA_FILES):
        p = env_dir / name
        if not p.is_file():
            raise Refused(f"environment file {p} does not exist (the glue writes it before the engine starts)")
        files[name] = {"path": str(p.resolve()), "sha256": sha256_file(p)}
    for name in ENV_SHA_FILES:
        if files[name]["sha256"] != ref["sha256"][name]:
            raise Refused(f"environment file {name} has sha256 {files[name]['sha256']}, the first stage 1 job's is "
                          f"{ref['sha256'][name]} (FA Sec. 2.1 lines 512-514, 520-521)")
    lines = [ln.rstrip("\r") for ln in (env_dir / FLAG_FILE).read_text(encoding="utf-8", errors="replace").split("\n")]
    vlines = [ln for ln in lines if ln.startswith("sglang version:")]
    if vlines != [ref["version_line"]]:
        raise Refused(f"{FLAG_FILE} has the version line(s) {vlines}, it must have exactly {ref['version_line']!r} "
                      f"(FA Sec. 2.1 line 511)")
    snap = [ln.strip() for ln in (env_dir / "hf_snapshot.txt").read_text(encoding="utf-8", errors="replace").split("\n")]
    if ref["model_revision"] not in snap:
        raise Refused(f"hf_snapshot.txt does not list the revision {ref['model_revision']} (FA Sec. 2.1 line 512)")
    paths: Dict[str, str] = {}
    for item in env_paths:
        if "=" not in item:
            raise Refused(f"--env-path must be NAME=PATH, got {item!r}")
        k, v = item.split("=", 1)
        paths[k] = v
    record = {
        "format": "p2_registration_check/1", "result": "accepted", "run_id": run_id, "stage": run["stage"],
        "ladder": run["ladder"], "seed": run["seed"], "job": run["job"],
        "run_list": {"path": str(Path(run_list).resolve()), "sha256": got, "freeze": doc["freeze"],
                     "harness_commit": doc["harness_commit"]},
        "config": {"path": run["config"]["path"], "sha256": csha},
        "checkout": {"dir": str(repo.resolve()), "git_head": git_head, **checkout},
        "time": {"time_limit": time_limit, "time_limit_s": tl, "start_time": start_time, "end_time": end_time, "now": now,
                 "end_used": None if end is None else end.isoformat(), "last_date": doc["last_date"],
                 "last_date_scope": last_date_scope, "last_date_checked": applies},
        "environment": {"dir": str(env_dir.resolve()), "files": files, "version_line": ref["version_line"],
                        "paths": paths},
        "generator_args": args,
    }
    return args, record


# ------------------------------------------------------------------------------------------------ command line
class _Parser(argparse.ArgumentParser):
    """An argument error (a missing or unknown option) is one FATAL line with status 2 too, not argparse's usage text."""

    def error(self, message: str) -> None:              # type: ignore[override]
        print(f"FATAL: registration check: bad command line: {' '.join(message.split())}", file=sys.stderr)
        sys.exit(2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _Parser(prog="python -m agentload.registration", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="the check a job makes before its engine starts")
    c.add_argument("--run-list", required=True)
    c.add_argument("--run-list-sha256", required=True)
    c.add_argument("--run-id", required=True)
    c.add_argument("--env-dir", required=True, help="the job's log directory with flag_check.txt, pip_freeze_*.txt, hf_snapshot.txt")
    c.add_argument("--git-head", required=True, help="git -C $REPO_DIR rev-parse HEAD")
    c.add_argument("--time-limit", required=True, help="squeue -h -j $SLURM_JOB_ID -o %%l (TimeLimit)")
    c.add_argument("--start-time", default=None, help="squeue -h -j $SLURM_JOB_ID -o %%S (StartTime)")
    c.add_argument("--end-time", default=None, help="squeue -h -j $SLURM_JOB_ID -o %%e (EndTime)")
    c.add_argument("--now", required=True, help="date -Iseconds")
    c.add_argument("--env-path", action="append", default=[], metavar="NAME=PATH", help="recorded only (FA Sec. 2.1 line 548)")
    c.add_argument("--repo-dir", default=".")
    c.add_argument("--record", default=None, help="write the record of the check (JSON) here")
    c.add_argument("--last-date-scope", default="all", choices=("all", "stage4"),
                   help="all (default, plan D10): refuse a late job in every stage; stage4: only in stages 4a and 4b "
                        "(FA Sec. 2.1 line 566 requires stage 4)")
    c.add_argument("--gen-extra", default=None,
                   help='the glue passes "${GEN_EXTRA:-}", its shell variable whether exported or not; refused when non-blank')
    v = sub.add_parser("validate", help="check a run list alone and print its sha256")
    v.add_argument("--run-list", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "validate":
            doc, data = load_run_list(Path(a.run_list))
            runs = validate_run_list(doc)
            print(json.dumps({"sha256": hashlib.sha256(data).hexdigest(), "runs": len(runs)}))
            return 0
        args, record = check(Path(a.run_list), a.run_list_sha256, a.run_id, Path(a.env_dir), a.git_head, a.time_limit,
                             a.now, a.start_time, a.end_time, a.env_path, Path(a.repo_dir), a.last_date_scope,
                             next((x for x in (a.gen_extra, os.environ.get("GEN_EXTRA")) if x and x.strip()), None))
        if a.record:
            try:
                Path(a.record).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                                          newline="\n")
            except OSError as e:
                raise Refused(f"the record {a.record} cannot be written: {e}")
    except Refused as e:
        print(f"FATAL: {' '.join(str(e).split())}", file=sys.stderr)
        return 2
    except Exception as e:                       # anything unexpected is a refusal too, never a silent pass
        print(f"FATAL: registration check failed: {type(e).__name__}: {' '.join(str(e).split())}", file=sys.stderr)
        return 2
    text = "".join(x + "\n" for x in args)
    out = getattr(sys.stdout, "buffer", None)          # LF line ends on every platform (the glue reads them with mapfile)
    if out is not None:
        sys.stdout.flush()
        out.write(text.encode("utf-8"))
        out.flush()
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
