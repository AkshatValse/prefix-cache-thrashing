#!/usr/bin/env python3
"""The run list of the Delta job path (formats ``delta_run_list/1`` and ``/2``) and the tool the job's bash code calls.

A run list is a JSON Lines file of the repository (``runlists/<name>.jsonl``): line 1 is the header, every other line is one run.
MODE=runlist executes the runs of ONE named job of ONE list, in listed order. Everything the job needs to know about its runs is
in the list; the shell never rebuilds a generator command line by hand: it asks this tool. Specification:
COORD/icml-2027/RUNLIST_SPEC_2026-11-16.md, Sec. 1 and 2; format /2 (a superset of /1: cell.engine_label, header start_gate and fill, per job
exclude_nodes and an enforced node_group) and the node, start-gate and fill checks: COORD/icml-2027/R2_DESIGN_2026-11-16.md A.1, A.6, B.2 and
R2_SPEC_2026-11-17.md Sec. 1. Standard library only (Python 3.9 and later): it runs on the cluster in an environment that cannot be changed.

Subcommands (python3 slurm/delta/runlist.py <subcommand> --help for the exact arguments and output of each):
  validate   LIST                  every rule of the format; prints "ok" or one fault per line; exit 0 or 1
  plan       LIST JOB              planned seconds and time limit of a job (one machine-readable line)
  header     LIST                  the header's scalar fields, one "dotted.key<TAB>value" line each (the job takes its engine settings here)
  job-check  LIST JOB ...          expected against observed, writes job_record.json; exit 0, or 2 (pin strict and something differs)
  runs       LIST JOB              one tab-separated line per run of the job, in order
  argv       LIST RUN_ID           the generator's argument vector, one word per line
  record     LIST RUN_ID ...       a run's run_record.json (a whitelist of the generator's meta.json, nothing else of an outcome) and the
                                   sealed arc_record.json (steps and the load's end and exit status)
  last-date  LIST [--planned-s N]  has the list's last_date passed (or would the run's planned end be after it)
  job-meta   LIST JOB              node_group and exclude_nodes of a job, one "key<TAB>value" line each
  node-check LIST JOB ...          exit 2 with node_excluded or node_used when this node may not run the job, else 0
  node-claim LIST JOB ...          the folder in which a run that begins claims its node
  mem-check  LIST OBSERVED         does the engine's logged mem_fraction_static differ from the header's mem_fraction

Importable: ``validate_text``, ``planned_seconds``, ``run_planned_seconds``, ``run_argv``, ``job_check``, ``build_run_record``,
``build_arc_record``, ``last_date_gate``, ``node_check``, ``mem_fraction_differs``, ``canonical_line``, ``parse_list``. Exit codes of
every subcommand: 0 ok, 1 the list is invalid or an argument is wrong, 2 a refusal (job-check strict or list hash, node-check), 3 the
last date has passed (last-date).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

FORMAT = "delta_run_list/1"
FORMAT_2 = "delta_run_list/2"
FORMATS = (FORMAT, FORMAT_2)
JOB_RECORD_FORMAT = "delta_job_record/1"
RUN_RECORD_FORMAT = "delta_run_record/2"      # /2: no step table, no step time, no end or exit status of the load (those are in arc_record.json)
ARC_RECORD_FORMAT = "delta_arc_record/1"
STEPS = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7")

HEADER_KEYS = ("format", "list_id", "stage", "pin", "cell", "env", "allow", "after", "sample_s", "last_date", "jobs")
CELL_KEYS = ("hardware_string", "partition_family", "gpus", "model", "hf_revision", "engine_version_line", "tp", "kv_tokens",
             "mem_fraction", "context_len", "policy", "refresh", "engine_extra_args")
ENV_KEYS = ("pip_freeze_sglang_sha256", "pip_freeze_swapp_sha256", "hf_snapshot_sha256")
ALLOW_KEYS = ("setup_s", "job_start_burn_s", "start_s", "pre_s", "gen_tail_s", "after_s", "margin_s")
AFTER_KEYS = ("drain_s", "warm_s", "probe_n", "probe_tokens", "burn_size", "burn_warmup_s", "burn_duration_s", "burn_alone", "caps_s")
JOB_KEYS = ("time_limit", "planned_s", "runs", "node_group")
HEADER_KEYS_2 = HEADER_KEYS + ("start_gate", "fill")      # format /2 adds these keys (each may be null)
CELL_KEYS_2 = CELL_KEYS + ("engine_label",)
JOB_KEYS_2 = JOB_KEYS + ("exclude_nodes",)
START_GATE_KEYS = ("reference", "reference_sha256", "tolerance", "tolerance_sha256")
FILL_KEYS = ("rules_sha256", "inputs", "fill_id")
RUN_KEYS = ("run_id", "job", "order", "load", "config", "config_sha256", "name", "seed", "duration_s", "set", "cache", "arm")
LOADS = ("session", "synthetic", "none")
PARTITION_FAMILIES = ("gpuA100x4", "gpuA40x4")

RE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")                       # list_id, job names
RE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")        # run ids (they name folders: no leading dot or dash)
RE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
RE_NODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")             # a node name as Slurm writes it (the short name, no dot)
RE_HOST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")           # what hostname prints (may carry the domain)
RE_PATHREF = re.compile(r"^([^\s:\"']+\.json):([A-Za-z_][A-Za-z0-9_]*)\Z")   # the value of a set word that names a file and a key in it
RE_SHA = re.compile(r"^[0-9a-f]{64}\Z")
RE_REV = re.compile(r"^[0-9a-f]{40}\Z")
RE_HMS = re.compile(r"^([0-9]{2}):([0-5][0-9]):([0-5][0-9])\Z")
RE_SETWORD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*=")
RE_ISO = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(Z|[+-][0-9]{2}:[0-9]{2})\Z")
RE_CTRL = re.compile(r"[\x00-\x1f\x7f]")


# ------------------------------------------------------------------------------------------------ small helpers
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_line(obj: Any) -> str:
    """The one way a line of a list is written: keys sorted at every level, the default separators, UTF-8 as it is."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def parse_hms(s: str) -> Optional[int]:
    """``HH:MM:SS`` (two-digit hours) to seconds; None when it is not in that form."""
    m = RE_HMS.match(s) if isinstance(s, str) else None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else None


def format_hms(seconds: int) -> str:
    return "%02d:%02d:%02d" % (seconds // 3600, (seconds % 3600) // 60, seconds % 60)


def parse_slurm_time(t: str) -> Optional[int]:
    """Slurm's time limit as squeue or scontrol prints it ([D-]HH:MM:SS, HH:MM:SS, MM:SS) to seconds; None if it is none of these."""
    t = (t or "").strip()
    d = 0
    m = re.match(r"^([0-9]+)-(.*)\Z", t)
    if m:
        d, t = int(m.group(1)), m.group(2)
    if not re.match(r"^[0-9]+(:[0-9]+){1,2}\Z", t):
        return None
    p = [int(x) for x in t.split(":")]
    h, mi, s = (p[0], p[1], p[2]) if len(p) == 3 else (0, p[0], p[1])
    return d * 86400 + h * 3600 + mi * 60 + s


def parse_iso(s: str) -> Optional[datetime.datetime]:
    """``YYYY-MM-DDTHH:MM:SS`` followed by ``Z`` or ``+HH:MM`` / ``-HH:MM`` (a zone is required) to an aware datetime; None if not."""
    m = RE_ISO.match(s) if isinstance(s, str) else None
    if not m:
        return None
    try:
        z = m.group(7)
        if z == "Z":
            tz = datetime.timezone.utc
        else:
            sign = 1 if z[0] == "+" else -1
            tz = datetime.timezone(sign * datetime.timedelta(hours=int(z[1:3]), minutes=int(z[4:6])))
        return datetime.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)),
                                 int(m.group(6)), tzinfo=tz)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------ planned seconds
def run_planned_seconds(allow: Dict[str, Any], duration_s: int) -> int:
    """The seconds the plan gives ONE run: start_s + pre_s + duration_s + gen_tail_s + after_s."""
    return int(allow["start_s"]) + int(allow["pre_s"]) + int(duration_s) + int(allow["gen_tail_s"]) + int(allow["after_s"])


def planned_seconds(allow: Dict[str, Any], durations: Iterable[int]) -> int:
    """THE function that computes the planned seconds of a job (the job, the submit helper and the generator all call it):
    setup_s + job_start_burn_s + sum over its runs of (start_s + pre_s + duration_s + gen_tail_s + after_s) + margin_s."""
    return (int(allow["setup_s"]) + int(allow["job_start_burn_s"]) + sum(run_planned_seconds(allow, d) for d in durations)
            + int(allow["margin_s"]))


# ------------------------------------------------------------------------------------------------ parsing
class _DupKey(ValueError):
    pass


def _pairs_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DupKey("duplicate key %r" % k)
        out[k] = v
    return out


def parse_list(data: bytes) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Bytes of a list file to (header, runs, faults). Parsing faults are returned, never raised; header is None when line 1 is bad."""
    faults: List[str] = []
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return None, [], ["file: not valid UTF-8 (%s)" % e]
    if text.startswith("﻿"):
        faults.append("file: starts with a byte order mark")
    if "\r" in text:
        faults.append("file: contains a carriage return (line ends must be LF)")
    if not text.endswith("\n"):
        faults.append("file: does not end with a line feed")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines:
        return None, [], faults + ["file: empty"]
    objs: List[Optional[Dict[str, Any]]] = []
    for i, line in enumerate(lines, 1):
        if line.strip() == "":
            faults.append("line %d: blank line" % i)
            objs.append(None)
            continue
        try:
            o = json.loads(line, object_pairs_hook=_pairs_hook)
        except (ValueError, RecursionError) as e:
            faults.append("line %d: not valid JSON (%s)" % (i, e))
            objs.append(None)
            continue
        if not isinstance(o, dict):
            faults.append("line %d: not a JSON object" % i)
            objs.append(None)
            continue
        if line.rstrip("\r") != canonical_line(o):
            faults.append("line %d: not in canonical form (keys sorted, default separators); write it with canonical_line()" % i)
        objs.append(o)
    header = objs[0]
    runs = [o for o in objs[1:] if o is not None]
    if header is None:
        faults.append("line 1: the header is missing or invalid")
    return header, runs, faults


# ------------------------------------------------------------------------------------------------ validation
class _F:
    """A collector of faults with a location prefix."""

    def __init__(self) -> None:
        self.items: List[str] = []

    def add(self, where: str, msg: str) -> None:
        self.items.append("%s: %s" % (where, msg))


def _check_keys(f: _F, where: str, obj: Dict[str, Any], keys: Sequence[str]) -> bool:
    ok = True
    for k in keys:
        if k not in obj:
            f.add(where, "missing key '%s'" % k)
            ok = False
    for k in obj:
        if k not in keys:
            f.add(where, "unknown key '%s'" % k)
            ok = False
    return ok


def _str(f: _F, where: str, v: Any, allow_empty: bool = False) -> bool:
    if not isinstance(v, str):
        f.add(where, "must be a string, got %r" % (v,))
        return False
    if not allow_empty and v == "":
        f.add(where, "must not be empty")
        return False
    if RE_CTRL.search(v):
        f.add(where, "must not contain a control character (tab, line break, ...)")
        return False
    return True


def _int(f: _F, where: str, v: Any, lo: int = 0, hi: Optional[int] = None) -> bool:
    if not _is_int(v):
        f.add(where, "must be an integer, got %r" % (v,))
        return False
    if v < lo or (hi is not None and v > hi):
        f.add(where, "must be %s, got %d" % (("at least %d" % lo) if hi is None else ("between %d and %d" % (lo, hi)), v))
        return False
    return True


def list_format(header: Dict[str, Any]) -> int:
    """2 for a header whose format is ``delta_run_list/2``, else 1 (an unknown format is a fault of the validation, which then reads the keys of /1)."""
    return 2 if header.get("format") == FORMAT_2 else 1


def _safe_relpath(v: Any) -> bool:
    """A path relative to the repository top: no leading '/', no backslash, no '.', '..' or empty component, no control character."""
    return (isinstance(v, str) and v != "" and not v.startswith("/") and "\\" not in v and not RE_CTRL.search(v)
            and all(c not in ("", ".", "..") for c in v.split("/")))


def _validate_header_v2(f: _F, h: Dict[str, Any]) -> None:
    """What format /2 adds to /1 (design A.1): cell.engine_label, start_gate, fill (each of the last two null or an object)."""
    lid = h.get("list_id")
    if isinstance(lid, str) and lid.startswith("_"):
        f.add("header.list_id", "must not start with '_' in format /2 (the folder runlist_state/_nodes holds the node claims), got %r" % (lid,))
    cell = h.get("cell")
    if isinstance(cell, dict) and "engine_label" in cell:
        el, pol = cell["engine_label"], cell.get("policy")
        if not isinstance(el, str) or not RE_NAME.match(el):
            f.add("header.cell.engine_label", "must be a label of letters, digits, '_', '-', '.' (1 to 128 characters), got %r" % (el,))
        elif isinstance(pol, str) and pol != "" and pol not in el:
            f.add("header.cell.engine_label", "%r must contain the policy %r" % (el, pol))
    sg = h.get("start_gate")
    if sg is not None:
        if not isinstance(sg, dict):
            f.add("header.start_gate", "must be null or an object with %s" % ", ".join(START_GATE_KEYS))
        else:
            _check_keys(f, "header.start_gate", sg, START_GATE_KEYS)
            for k in ("reference", "tolerance"):
                if k in sg and not _safe_relpath(sg[k]):
                    f.add("header.start_gate.%s" % k, "must be a path relative to the repository top (no leading '/', no '..', no backslash), got %r" % (sg[k],))
            for k in ("reference_sha256", "tolerance_sha256"):
                if k in sg and not (isinstance(sg[k], str) and RE_SHA.match(sg[k])):
                    f.add("header.start_gate.%s" % k, "must be 64 lower-case hex digits, got %r" % (sg[k],))
    fl = h.get("fill")
    if fl is not None:
        if not isinstance(fl, dict):
            f.add("header.fill", "must be null or an object with %s" % ", ".join(FILL_KEYS))
        else:
            _check_keys(f, "header.fill", fl, FILL_KEYS)
            if "rules_sha256" in fl and not (isinstance(fl["rules_sha256"], str) and RE_SHA.match(fl["rules_sha256"])):
                f.add("header.fill.rules_sha256", "must be 64 lower-case hex digits, got %r" % (fl["rules_sha256"],))
            if "fill_id" in fl and not (isinstance(fl["fill_id"], str) and RE_ID.match(fl["fill_id"])):
                f.add("header.fill.fill_id", "must be 1 to 64 letters, digits, '_' or '-', got %r" % (fl["fill_id"],))
            ins = fl.get("inputs")
            if "inputs" in fl:
                if not isinstance(ins, dict) or not ins:
                    f.add("header.fill.inputs", "must be a non-empty object {path: sha256}")
                else:
                    for pth, sha in ins.items():
                        if not _safe_relpath(pth):
                            f.add("header.fill.inputs", "the path %r must be relative to the repository top (no leading '/', no '..', no backslash)" % (pth,))
                        if not (isinstance(sha, str) and RE_SHA.match(sha)):
                            f.add("header.fill.inputs.%s" % pth, "must be 64 lower-case hex digits, got %r" % (sha,))
    jobs = h.get("jobs")
    if isinstance(jobs, dict):
        for jn, jd in jobs.items():
            if not isinstance(jd, dict):
                continue
            w = "header.jobs.%s" % jn
            ng = jd.get("node_group")
            if isinstance(ng, str) and not RE_ID.match(ng):
                f.add(w + ".node_group", "must be 1 to 64 letters, digits, '_' or '-' in format /2 (it names a folder of node claims), got %r" % (ng,))
            ex = jd.get("exclude_nodes")
            if "exclude_nodes" in jd:
                if not isinstance(ex, list) or not all(isinstance(x, str) and RE_NODE.match(x) for x in ex):
                    f.add(w + ".exclude_nodes", "must be a list of node names (letters, digits, '_' or '-', no domain), got %r" % (ex,))
                elif len(set(ex)) != len(ex):
                    f.add(w + ".exclude_nodes", "lists a node twice")


def _validate_header(f: _F, h: Dict[str, Any]) -> bool:
    fmt = list_format(h)
    ok = _check_keys(f, "header", h, HEADER_KEYS_2 if fmt == 2 else HEADER_KEYS)
    if h.get("format") not in FORMATS:
        f.add("header.format", "must be one of %s, got %r" % (", ".join(repr(x) for x in FORMATS), h.get("format")))
    lid = h.get("list_id")
    if not isinstance(lid, str) or not RE_ID.match(lid):
        f.add("header.list_id", "must be 1 to 64 letters, digits, '_' or '-', got %r" % (lid,))
    _str(f, "header.stage", h.get("stage"))
    if h.get("pin") not in ("strict", "record"):
        f.add("header.pin", "must be 'strict' or 'record', got %r" % (h.get("pin"),))
    _int(f, "header.sample_s", h.get("sample_s"), 1)
    ld = h.get("last_date")
    if ld is not None and parse_iso(ld) is None:
        f.add("header.last_date", "must be null or ISO time 'YYYY-MM-DDTHH:MM:SS' followed by Z or +HH:MM, got %r" % (ld,))
    # cell
    cell = h.get("cell")
    if not isinstance(cell, dict):
        f.add("header.cell", "must be an object")
    else:
        _check_keys(f, "header.cell", cell, CELL_KEYS_2 if fmt == 2 else CELL_KEYS)
        for k in ("hardware_string", "model", "engine_version_line", "policy"):
            if k in cell:
                _str(f, "header.cell.%s" % k, cell[k])
        if "policy" in cell and isinstance(cell["policy"], str) and re.search(r"\s", cell["policy"]):
            f.add("header.cell.policy", "must not contain white space")
        if "engine_extra_args" in cell:
            _str(f, "header.cell.engine_extra_args", cell["engine_extra_args"], allow_empty=True)
        pf = cell.get("partition_family")
        if pf not in PARTITION_FAMILIES:
            f.add("header.cell.partition_family", "must be one of %s, got %r" % (", ".join(PARTITION_FAMILIES), pf))
        gp = cell.get("gpus")
        if _int(f, "header.cell.gpus", gp, 1, 8) and isinstance(pf, str) and pf in PARTITION_FAMILIES and pf.endswith("x%d" % gp) is False:
            f.add("header.cell.gpus", "%d does not match the number at the end of partition_family %r" % (gp, pf))
        hw = cell.get("hardware_string")
        if isinstance(hw, str) and _is_int(gp) and not hw.endswith(" x%d" % gp):
            f.add("header.cell.hardware_string", "must end with ' x%d' (as hardware_string.txt prints it), got %r" % (gp, hw))
        rev = cell.get("hf_revision")
        if not isinstance(rev, str) or not RE_REV.match(rev):
            f.add("header.cell.hf_revision", "must be 40 lower-case hex digits, got %r" % (rev,))
        tp = cell.get("tp")
        if _int(f, "header.cell.tp", tp, 1, 8):
            if tp not in (1, 2, 4, 8):
                f.add("header.cell.tp", "must be 1, 2, 4 or 8, got %d" % tp)
            if _is_int(gp) and tp > gp:
                f.add("header.cell.tp", "%d is more than the %d GPUs of the node" % (tp, gp))
        kv = cell.get("kv_tokens")
        if kv != "native" and not (_is_int(kv) and kv >= 1):
            f.add("header.cell.kv_tokens", "must be a positive integer or \"native\", got %r" % (kv,))
        mf = cell.get("mem_fraction")
        if mf is not None and not (_is_num(mf) and 0 < mf <= 1):
            f.add("header.cell.mem_fraction", "must be null or a number above 0 and at most 1, got %r" % (mf,))
        _int(f, "header.cell.context_len", cell.get("context_len"), 1)
        _int(f, "header.cell.refresh", cell.get("refresh"), 0, 1)
    # env
    env = h.get("env")
    if not isinstance(env, dict):
        f.add("header.env", "must be an object")
    else:
        _check_keys(f, "header.env", env, ENV_KEYS)
        for k in ENV_KEYS:
            if k in env and not (isinstance(env[k], str) and RE_SHA.match(env[k])):
                f.add("header.env.%s" % k, "must be 64 lower-case hex digits, got %r" % (env[k],))
    # allow
    al = h.get("allow")
    if not isinstance(al, dict):
        f.add("header.allow", "must be an object")
    else:
        _check_keys(f, "header.allow", al, ALLOW_KEYS)
        for k in ALLOW_KEYS:
            if k in al:
                _int(f, "header.allow.%s" % k, al[k], 0)
    # after
    af = h.get("after")
    if not isinstance(af, dict):
        f.add("header.after", "must be an object")
    else:
        _check_keys(f, "header.after", af, AFTER_KEYS)
        for k, lo in (("drain_s", 0), ("warm_s", 0), ("probe_n", 1), ("probe_tokens", 1), ("burn_size", 1), ("burn_warmup_s", 0),
                      ("burn_duration_s", 1)):
            if k in af:
                _int(f, "header.after.%s" % k, af[k], lo)
        if "burn_alone" in af:
            _int(f, "header.after.burn_alone", af["burn_alone"], 0, 1)
        caps = af.get("caps_s")
        if "caps_s" in af:
            if not isinstance(caps, dict):
                f.add("header.after.caps_s", "must be an object with one cap in seconds for each of %s" % ", ".join(STEPS))
            else:
                _check_keys(f, "header.after.caps_s", caps, STEPS)
                for k in STEPS:
                    if k in caps:
                        _int(f, "header.after.caps_s.%s" % k, caps[k], 1)
                for k, base in (("R1", "drain_s"), ("R3", "warm_s")):
                    if _is_int(caps.get(k)) and _is_int(af.get(base)) and caps[k] < af[base]:
                        f.add("header.after.caps_s.%s" % k, "%d is below %s (%d): the step could never finish" % (caps[k], base, af[base]))
                # A strict list's after-run check lasts a CONSTANT time, the sum of its caps (slurm/delta_runlist.sh delta_rl_pad_on), so the plan
                # (allow.after_s) must hold that sum. A record list's steps end when they are done: not checked.
                if h.get("pin") == "strict" and all(_is_int(caps.get(k)) for k in STEPS):
                    after_s = (al or {}).get("after_s") if isinstance(al, dict) else None
                    cap_sum = sum(caps[k] for k in STEPS)
                    if _is_int(after_s) and after_s < cap_sum:
                        f.add("header.allow.after_s", "%d is below the sum of header.after.caps_s (%d): a strict list's after-run check lasts the sum of the caps, "
                                                      "so the plan must hold it" % (after_s, cap_sum))
    # jobs (structure only; the runs are checked against it later)
    jobs = h.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        f.add("header.jobs", "must be a non-empty object")
    else:
        for jn, jd in jobs.items():
            w = "header.jobs.%s" % jn
            if not RE_ID.match(jn):
                f.add(w, "the job name must be 1 to 64 letters, digits, '_' or '-'")
            if not isinstance(jd, dict):
                f.add(w, "must be an object")
                continue
            _check_keys(f, w, jd, JOB_KEYS_2 if fmt == 2 else JOB_KEYS)
            tl = jd.get("time_limit")
            tls = parse_hms(tl) if isinstance(tl, str) else None
            if tls is None or tls <= 0:
                f.add(w + ".time_limit", "must be HH:MM:SS (two-digit hours) and above zero, got %r" % (tl,))
            _int(f, w + ".planned_s", jd.get("planned_s"), 1)
            rs = jd.get("runs")
            if not isinstance(rs, list) or not rs or not all(isinstance(x, str) for x in rs):
                f.add(w + ".runs", "must be a non-empty list of run ids")
            elif len(set(rs)) != len(rs):
                f.add(w + ".runs", "lists a run id twice")
            ng = jd.get("node_group")
            if ng is not None:
                _str(f, w + ".node_group", ng)
    if fmt == 2:
        _validate_header_v2(f, h)
    return ok


def _validate_run(f: _F, where: str, r: Dict[str, Any], h: Dict[str, Any], repo: Optional[str]) -> None:
    if not _check_keys(f, where, r, RUN_KEYS):
        return
    rid = r["run_id"]
    if not isinstance(rid, str) or not RE_RUN_ID.match(rid):
        f.add(where + ".run_id", "must be 1 to 64 letters, digits, '_', '-' or '.', starting with a letter or digit, got %r" % (rid,))
    jobs = h.get("jobs") if isinstance(h.get("jobs"), dict) else {}
    if r["job"] not in jobs:
        f.add(where + ".job", "names no job of the header: %r" % (r["job"],))
    _int(f, where + ".order", r["order"], 1)
    load = r["load"]
    if load not in LOADS:
        f.add(where + ".load", "must be one of %s, got %r" % (", ".join(LOADS), load))
    _int(f, where + ".seed", r["seed"], 0)
    _int(f, where + ".duration_s", r["duration_s"], 0 if load == "none" else 1)
    if r["cache"] not in ("on", "off"):
        f.add(where + ".cache", "must be 'on' or 'off', got %r" % (r["cache"],))
    arm = r["arm"]
    if arm is not None and not (isinstance(arm, str) and RE_NAME.match(arm)):
        f.add(where + ".arm", "must be null or a name of letters, digits, '_', '-', '.', got %r" % (arm,))
    if load == "session":
        cfg = r["config"]
        if not isinstance(cfg, str) or cfg == "" or cfg.startswith("/") or "\\" in cfg or ".." in cfg.split("/") or RE_CTRL.search(cfg):
            f.add(where + ".config", "must be a path relative to the repository top (no leading '/', no '..', no backslash), got %r" % (cfg,))
        csha = r["config_sha256"]
        if not isinstance(csha, str) or not RE_SHA.match(csha):
            f.add(where + ".config_sha256", "must be 64 lower-case hex digits, got %r" % (csha,))
        elif repo is not None and isinstance(cfg, str) and cfg:
            p = os.path.join(repo, *cfg.split("/"))
            if not os.path.isfile(p):
                f.add(where + ".config", "the file %s does not exist under the repository %s" % (cfg, repo))
            elif sha256_file(p) != csha:
                f.add(where + ".config_sha256", "is not the sha256 of %s as it is now (%s)" % (cfg, sha256_file(p)))
        if not (isinstance(r["name"], str) and RE_NAME.match(r["name"])):
            f.add(where + ".name", "must be a run name of letters, digits, '_', '-', '.', got %r" % (r["name"],))
        sets = r["set"]
        if not isinstance(sets, list) or not all(isinstance(x, str) for x in sets):
            f.add(where + ".set", "must be a list of strings (the words after --set)")
        else:
            for i, w in enumerate(sets):
                if RE_CTRL.search(w):
                    f.add(where + ".set[%d]" % i, "contains a control character")
                elif not RE_SETWORD.match(w):
                    f.add(where + ".set[%d]" % i, "is not of the form key.sub=value: %r" % (w,))
            for w in bad_ref_words(sets):
                f.add(where + ".set", "%r: a value with a colon in a reference key (%s) must be '<path>.json:<identifier>' (the generator would read any "
                      "other form as a file too, and the job would not check that it exists)" % (w[:120], ", ".join(REF_KEYS)))
            salts = [w for w in sets if w.startswith("workload.content_salt=")]
            if len(salts) != 1:
                f.add(where + ".set", "must contain exactly one 'workload.content_salt=<n>' word, found %d" % len(salts))
            elif not re.match(r"^workload\.content_salt=[0-9]+\Z", salts[0]):
                f.add(where + ".set", "the content salt must be a non-negative integer, got %r" % (salts[0],))
            durs = [w for w in sets if w.startswith("run.duration_s=")]
            if len(durs) != 1:
                f.add(where + ".set", "must contain exactly one 'run.duration_s=<duration_s>' word, found %d" % len(durs))
            elif _is_int(r["duration_s"]) and durs[0] != "run.duration_s=%d" % r["duration_s"]:
                f.add(where + ".set", "%r does not equal the run's duration_s %d" % (durs[0], r["duration_s"]))
    else:
        for k, empty in (("config", None), ("config_sha256", None), ("name", None), ("set", [])):
            if r[k] != empty:
                f.add(where + "." + k, "must be %s for a load %r run, got %r" % (json.dumps(empty), load, r[k]))


def validate_text(data: bytes, repo: Optional[str] = None) -> List[str]:
    """Every rule of Sec. 1 of the specification. Returns the faults ([] means the list is valid). ``repo`` (the repository top) turns
    on the check that each session run's config file exists and has the sha256 the line names; None skips that check."""
    header, runs, faults = parse_list(data)
    f = _F()
    f.items.extend(faults)
    if header is None:
        return f.items
    _validate_header(f, header)
    jobs = header.get("jobs") if isinstance(header.get("jobs"), dict) else {}
    seen: Dict[str, int] = {}
    good: List[Dict[str, Any]] = []
    for i, r in enumerate(runs, 2):
        w = "line %d" % i
        before = len(f.items)
        if isinstance(r.get("run_id"), str):
            if r["run_id"] in seen:
                f.add(w + ".run_id", "%r is already the run id of line %d" % (r["run_id"], seen[r["run_id"]]))
            seen.setdefault(r["run_id"], i)
        _validate_run(f, w, r, header, repo)
        if len(f.items) == before:
            good.append(r)
    if not runs:
        f.add("file", "has no run line after the header")
    # the jobs against the runs
    al = header.get("allow")
    allow_ok = isinstance(al, dict) and all(_is_int(al.get(k)) and al[k] >= 0 for k in ALLOW_KEYS)
    for jn, jd in jobs.items():
        if not isinstance(jd, dict) or not isinstance(jd.get("runs"), list):
            continue
        w = "header.jobs.%s" % jn
        mine = [r for r in runs if r.get("job") == jn and isinstance(r.get("order"), int) and not isinstance(r.get("order"), bool)]
        by_order = sorted(mine, key=lambda r: r["order"])
        orders = [r["order"] for r in by_order]
        if orders != list(range(1, len(orders) + 1)):
            f.add(w, "the orders of its runs must be 1, 2, 3, ... without gaps or repeats, got %s" % orders)
        ids = [r.get("run_id") for r in by_order]
        if ids != jd["runs"]:
            f.add(w + ".runs", "must list the job's run ids in the order of their lines' 'order' %s, got %s" % (ids, jd["runs"]))
        if allow_ok and by_order and all(_is_int(r.get("duration_s")) for r in by_order):
            ps = planned_seconds(al, [r["duration_s"] for r in by_order])
            if jd.get("planned_s") != ps:
                f.add(w + ".planned_s", "is %r, but the planned seconds of its runs are %d" % (jd.get("planned_s"), ps))
            tls = parse_hms(jd.get("time_limit")) if isinstance(jd.get("time_limit"), str) else None
            if tls is not None and tls < ps:
                f.add(w + ".time_limit", "%s is %d s, below the planned %d s" % (jd["time_limit"], tls, ps))
    for r in runs:
        if isinstance(r.get("job"), str) and r["job"] in jobs and isinstance(jobs[r["job"]], dict) and isinstance(jobs[r["job"]].get("runs"), list):
            if r.get("run_id") not in jobs[r["job"]]["runs"]:
                f.add("run %s" % r.get("run_id"), "is not listed in header.jobs.%s.runs" % r["job"])
    return f.items


# ------------------------------------------------------------------------------------------------ loading for the subcommands
class ListError(Exception):
    pass


def load_list(path: str, repo: Optional[str] = None, check_files: bool = True) -> Tuple[Dict[str, Any], List[Dict[str, Any]], bytes]:
    """Read and fully validate a list; raises ListError with the faults. ``repo`` None means the parent of the list's folder."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as e:
        raise ListError("cannot read %s: %s" % (path, e))
    if repo is None:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    faults = validate_text(data, repo if check_files else None)
    if faults:
        raise ListError("%s is not a valid run list:\n" % path + "\n".join(faults))
    header, runs, _ = parse_list(data)
    assert header is not None
    return header, runs, data


def job_runs(header: Dict[str, Any], runs: List[Dict[str, Any]], job: str) -> List[Dict[str, Any]]:
    if job not in header["jobs"]:
        raise ListError("the list has no job %r (jobs: %s)" % (job, ", ".join(sorted(header["jobs"]))))
    return sorted((r for r in runs if r["job"] == job), key=lambda r: r["order"])


def run_by_id(runs: List[Dict[str, Any]], run_id: str) -> Dict[str, Any]:
    for r in runs:
        if r["run_id"] == run_id:
            return r
    raise ListError("the list has no run %r" % run_id)


def run_folder_name(run: Dict[str, Any]) -> str:
    return "%02d_%s" % (run["order"], run["run_id"])


def run_argv(header: Dict[str, Any], run: Dict[str, Any]) -> List[str]:
    """The argument vector of a run's load, one word each. session: the config, the name, '--seed' N, then '--set' WORD for each word.
    synthetic: '--duration-s' D '--tokens' T '--seed' N (the options of slurm/delta/probe_prefill.py that the list decides).
    none: empty."""
    if run["load"] == "session":
        v = [run["config"], run["name"], "--seed", str(run["seed"])]
        for w in run["set"]:
            v += ["--set", w]
        return v
    if run["load"] == "synthetic":
        return ["--duration-s", str(run["duration_s"]), "--tokens", str(header["after"]["probe_tokens"]), "--seed", str(run["seed"])]
    return []


# ------------------------------------------------------------------------------------------------ job-check
def _read_first_line(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.readline().rstrip("\r\n")
    except OSError:
        return None


def _read_keyvals(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = re.match(r"^([a-z0-9_]+)=(.*)$", line.rstrip("\r\n"))
                if m and m.group(1) not in out:
                    out[m.group(1)] = m.group(2)
    except OSError:
        pass
    return out


# the set keys whose value the generator may read from a file: any string with a colon is taken as "<path>:<key>" and split at the LAST colon
# (src/agentload/config.py resolve_lambda_ref), so the job checks every such value and accepts only the strict form of RE_PATHREF
REF_KEYS = ("arrivals.lambda_ref", "arrivals.uncached_tokens_ref", "gate.n_cap")


def bad_ref_words(sets: Sequence[str]) -> List[str]:
    """The set words of a reference key whose value holds a colon and is not of the form ``<path>.json:<identifier>`` (nothing else is read as a
    path by the job's set_paths_exist check, but the generator would read it: so the list is refused)."""
    bad: List[str] = []
    for w in sets:
        if "=" not in w:
            continue
        key, val = w.split("=", 1)
        if key not in REF_KEYS:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if ":" in val and not RE_PATHREF.match(val):
            bad.append(w)
    return bad


def set_path_refs(run: Dict[str, Any]) -> List[str]:
    """The files a run's set words name as ``"path:key"`` (the value of a word, with or without its quotes, of the form ``<path>.json:<key>``:
    arrivals.lambda_ref, arrivals.uncached_tokens_ref, gate.n_cap read a number from a JSON file by that form)."""
    out: List[str] = []
    for w in run.get("set") or []:
        if "=" not in w:
            continue
        val = w.split("=", 1)[1]
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        m = RE_PATHREF.match(val)
        if m:
            out.append(m.group(1))
    return out


def _file_in_tree(repo: str, rel: str) -> bool:
    return _safe_relpath(rel) and os.path.isfile(os.path.join(repo, *rel.split("/")))


def run_verifier(repo: str, list_path: str, timeout_s: int = 300) -> str:
    """fill_reproduces: ``python -I <tree>/slurm/delta/cellb_lists.py verify LIST --repo TREE`` (the tree's own copy of the list module
    rebuilds the list from the tree's own inputs and requires byte equality; this interpreter, so the job's python). Returns "reproduced"
    or a short reason: "verifier missing" when the file does not exist yet, "timeout", or "differs (exit N): <first line>"."""
    tool = os.path.join(repo, "slurm", "delta", "cellb_lists.py")
    if not os.path.isfile(tool):
        return "verifier missing"
    import subprocess
    try:
        r = subprocess.run([sys.executable, "-I", tool, "verify", list_path, "--repo", repo], cwd=repo, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return "timeout after %d s" % timeout_s
    except OSError as e:
        return "cannot run the verifier (%s)" % e
    if r.returncode == 0:
        return "reproduced"
    first = (r.stdout.decode("utf-8", "replace").strip().splitlines() or [""])[0]
    return "differs (exit %d): %s" % (r.returncode, RE_CTRL.sub(" ", first)[:300])


def format2_checks(header: Dict[str, Any], runs: List[Dict[str, Any]], job: str, repo: str, list_path: Optional[str]) -> List[Dict[str, Any]]:
    """The three checks format /2 adds to the job check, each {name, expected, observed, equal}: set_paths_exist (every "path:key" word of the
    job's runs names a file of the tree ``repo``), start_gate_files (only when start_gate is not null: the sha256 of its two files) and
    fill_reproduces (only when fill is not null: the tree's cellb_lists.py verify accepts the list file). The job check calls it inside the
    job; the submit helper calls it on the login node through the ``list-check`` subcommand, so that one function decides both."""
    checks: List[Dict[str, Any]] = []

    def add(name: str, expected: Any, observed: Any) -> None:
        checks.append({"name": name, "expected": expected, "observed": observed, "equal": expected == observed})

    jd = header["jobs"].get(job)
    missing: List[str] = []
    for rid in (jd["runs"] if jd is not None else []):
        for r in runs:
            if r["run_id"] == rid:
                for pth in set_path_refs(r):
                    if not _file_in_tree(repo, pth) and "%s (run %s)" % (pth, rid) not in missing:
                        missing.append("%s (run %s)" % (pth, rid))
    add("set_paths_exist", [], missing)
    sg = header["start_gate"]
    if sg is not None:
        obs = {k: (sha256_file(os.path.join(repo, *sg[k].split("/"))) if _file_in_tree(repo, sg[k]) else None)
               for k in ("reference", "tolerance")}
        add("start_gate_files", {"reference": sg["reference_sha256"], "tolerance": sg["tolerance_sha256"]}, obs)
    if header["fill"] is not None:
        add("fill_reproduces", "reproduced", run_verifier(repo, list_path) if list_path else "no list file given")
    return checks


def job_check(header: Dict[str, Any], runs: List[Dict[str, Any]], list_sha256: str, job: str, *, expect_sha256: str,
              time_limit: str, hardware_file: str, env_dir: str, tree_check_file: Optional[str] = None,
              expect_tree_sha256: Optional[str] = None, state_dir: Optional[str] = None, restart_count: int = 0,
              partition: Optional[str] = None, now: Optional[datetime.datetime] = None,
              context: Optional[Dict[str, Any]] = None, skip_engine_version: bool = False, repo: Optional[str] = None,
              list_path: Optional[str] = None, engine: Optional[str] = None, expect_engine: str = "sglang") -> Dict[str, Any]:
    """Expected against observed. Returns the job record (not yet written). Every check is {name, expected, observed, equal}.
    skip_engine_version leaves the engine_version_line check out (the job calls the check once before its flag check, which writes the
    version line, and once after it); the record then says so in 'skipped'.
    A list whose sha256 differs from the one the submission gave (list_sha256) is refused under EVERY pin: the pin that would decide is
    read from a file that is not the registered one. Format /2 adds three checks (they need ``repo``, the tree the job runs from, and for the
    third ``list_path``, the list file): set_paths_exist (every "path:key" word of the job's runs names a file of the tree),
    start_gate_files (only when start_gate is not null: the sha256 of its two files) and fill_reproduces (only when fill is not null:
    the tree's cellb_lists.py verify accepts the list). Format /1 keeps the checks it always had. When ``engine`` (the kind the job runs: sglang
    or mock) is given there is one more check, engine_kind: expected ``expect_engine`` (sglang; the job passes mock only for a test tree), so a stand-in
    engine on a strict list is a difference and a refusal."""
    checks: List[Dict[str, Any]] = []

    def add(name: str, expected: Any, observed: Any, equal: Optional[bool] = None) -> None:
        checks.append({"name": name, "expected": expected, "observed": observed,
                       "equal": (expected == observed) if equal is None else bool(equal)})

    add("list_sha256", expect_sha256, list_sha256)
    jd = header["jobs"].get(job)
    add("job_exists", job, job if jd is not None else None)
    if jd is not None:
        exp_s = parse_hms(jd["time_limit"])
        obs_s = parse_slurm_time(time_limit)
        add("time_limit_s", exp_s, obs_s if obs_s is not None else "unparsable: %r" % time_limit)
    cell = header["cell"]
    add("hardware_string", cell["hardware_string"], _read_first_line(hardware_file))
    ver = None
    try:
        with open(os.path.join(env_dir, "flag_check.txt"), "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("sglang version:"):
                    ver = line.rstrip("\r\n")
                    break
    except OSError:
        pass
    if not skip_engine_version:
        add("engine_version_line", cell["engine_version_line"], ver)
    for key, fn in (("pip_freeze_sglang_sha256", "pip_freeze_sglang.txt"), ("pip_freeze_swapp_sha256", "pip_freeze_swapp.txt"),
                    ("hf_snapshot_sha256", "hf_snapshot.txt")):
        p = os.path.join(env_dir, fn)
        add(key, header["env"][key], sha256_file(p) if os.path.isfile(p) else None)
    # the tree: verify_tree.py's tree_check.txt, and the manifest's own sha256 against TREE_SHA256
    tc = _read_keyvals(tree_check_file) if tree_check_file else {}
    add("tree_result", "ok", tc.get("result"))
    # a TREE_SHA256 that was not given is a difference too (the strict pin needs it): the expected value then says so
    add("tree_manifest_sha256", expect_tree_sha256 if expect_tree_sha256 else "(no TREE_SHA256 given)",
        tc.get("manifest_sha256") if tc else None)
    ld = header["last_date"]
    when = now or datetime.datetime.now(datetime.timezone.utc)
    if ld is None:
        add("last_date", None, None)
    else:
        add("last_date", "not after " + ld, when.strftime("%Y-%m-%dT%H:%M:%SZ"), equal=when <= parse_iso(ld))
    if engine is not None:
        add("engine_kind", expect_engine, engine)
    if state_dir is not None:
        started: List[str] = []
        if jd is not None:
            for rid in jd["runs"]:
                if os.path.isdir(os.path.join(state_dir, rid, "started")):
                    started.append(rid)
        if restart_count > 0:
            add("started_markers", "any (this is a requeue, restart count %d)" % restart_count, started, equal=True)
        else:
            add("started_markers", [], started)
    if restart_count > 0 and partition is not None:
        add("restart_on_preemptible_partition", "partition ending in -preempt", partition, equal=partition.endswith("-preempt"))
    if partition is not None:
        base = re.sub(r"-(interactive|preempt)\Z", "", partition)
        add("partition_family", cell["partition_family"], base)
    skipped: List[str] = []
    if skip_engine_version:
        skipped.append("engine_version_line")
    if list_format(header) == 2:
        if repo is None:
            skipped += ["set_paths_exist", "start_gate_files", "fill_reproduces"]
        else:
            checks += format2_checks(header, runs, job, repo, list_path)
    all_equal = all(c["equal"] for c in checks)
    sha_ok = all(c["equal"] for c in checks if c["name"] == "list_sha256")
    refused = (not sha_ok) or ((header["pin"] == "strict") and not all_equal)
    rec: Dict[str, Any] = {"format": JOB_RECORD_FORMAT, "list_id": header["list_id"], "job": job, "pin": header["pin"],
                           "checked_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "all_equal": all_equal, "refused": refused,
                           "restart_count": restart_count, "context": context or {}, "checks": checks}
    if skipped:
        rec["skipped"] = skipped
    return rec


# ------------------------------------------------------------------------------------------------ run record
NO_GENERATOR: Dict[str, Any] = {"status": None, "hardware": None, "engine_label": None, "seeds": None, "start_state_verified": None,
                                "slurm_env": {"node": None, "job_id": None}, "abort_reason": None, "t_end_s": None, "t_abort_s": None,
                                "requests_total_ge_1": None}


def _text_or_none(v: Any, cap: int = 200) -> Optional[str]:
    return v[:cap] if isinstance(v, str) else None


def _whitelist_from_meta(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The generator's meta.json, reduced to the whitelist of design A.1 and nothing else (a field of the outcome that is not named here
    is never copied): status, hardware, engine_label, seeds, start_state_verified, slurm_env.node, slurm_env.job_id, and from the outcome
    abort_reason, t_end_s, t_abort_s and whether requests_total is at least 1.
    meta.slurm_env has no key 'node' or 'job_id' in the generator's own meta.json (runmeta.py writes SLURM_JOB_NODELIST and SLURM_JOB_ID);
    the record's slurm_env.node and slurm_env.job_id are read from the keys 'node' and 'job_id' when meta has them, else from those two."""
    out: Dict[str, Any] = json.loads(json.dumps(NO_GENERATOR))
    if not isinstance(meta, dict):
        return out
    out["status"] = _text_or_none(meta.get("status"))
    out["hardware"] = _text_or_none(meta.get("hardware"))
    out["engine_label"] = _text_or_none(meta.get("engine_label"))
    sd = meta.get("seeds")
    if isinstance(sd, list) and len(sd) <= 64 and all(_is_int(x) for x in sd):
        out["seeds"] = list(sd)
    if isinstance(meta.get("start_state_verified"), bool):
        out["start_state_verified"] = meta["start_state_verified"]
    se = meta.get("slurm_env")
    if isinstance(se, dict):
        node = se.get("node") if se.get("node") is not None else se.get("SLURM_JOB_NODELIST")
        jid = se.get("job_id") if se.get("job_id") is not None else se.get("SLURM_JOB_ID")
        out["slurm_env"] = {"node": _text_or_none(str(node) if _is_int(node) else node),
                            "job_id": _text_or_none(str(jid) if _is_int(jid) else jid, 64)}
    src = meta.get("outcome") if isinstance(meta.get("outcome"), dict) else meta
    out["abort_reason"] = _text_or_none(src.get("abort_reason"))
    for k in ("t_end_s", "t_abort_s"):
        if _is_num(src.get(k)):
            out[k] = src[k]
    rt = src.get("requests_total")
    if _is_int(rt):
        out["requests_total_ge_1"] = rt >= 1
    return out


def read_steps(path: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """arc_steps.tsv: no header line, 5 tab-separated columns: step, start, end, exit status, result (ok|failed|timeout)."""
    if not path:
        return None
    steps: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                c = line.split("\t")
                if len(c) != 5:
                    raise ListError("%s: a line has %d tab-separated columns, expected 5 (step, start, end, exit status, result)" % (path, len(c)))
                steps.append({"step": c[0], "start": c[1], "end": c[2], "rc": c[3], "result": c[4]})
    except OSError:
        return None
    return steps


def _parse_float(s: Any) -> Optional[float]:
    try:
        v = float(str(s).strip())
    except ValueError:
        return None
    return v if v == v and abs(v) != float("inf") else None


def mem_fraction_differs(header: Dict[str, Any], observed: Optional[Any]) -> Optional[bool]:
    """Does the engine's logged mem_fraction_static differ from the header's cell.mem_fraction? None when the header has none (nothing is
    registered to compare), False when they are equal as numbers, True when they differ or the engine's value was not found. Recorded per
    run beside pool_differs, not a refusal (R2_SPEC Sec. 1 item 1)."""
    want = header["cell"]["mem_fraction"]
    if want is None:
        return None
    got = _parse_float(observed) if observed is not None else None
    return True if got is None else abs(got - float(want)) > 1e-9


def build_run_record(header: Dict[str, Any], run: Dict[str, Any], *, job_id: Optional[str], node: Optional[str], state: Optional[str],
                     start_attempts: Optional[int], engine_start_s: Optional[int], pool_tokens: Optional[int],
                     pool_differs: Optional[bool], start_verified: Optional[bool], load_start: Optional[int],
                     meta: Optional[Dict[str, Any]], mem_fraction_observed: Optional[float] = None,
                     mem_fraction_compared: bool = False) -> Dict[str, Any]:
    """run_record.json (format delta_run_record/2), a file of the job's PHASE 1: no step table, no time of any after-run step, no end time or
    exit status of the load (they are in arc_record.json, see build_arc_record), and of the generator's meta.json only the whitelist."""
    gen = _whitelist_from_meta(meta) if run["load"] == "session" else json.loads(json.dumps(NO_GENERATOR))
    return {"format": RUN_RECORD_FORMAT, "list_id": header["list_id"], "run_id": run["run_id"], "job": run["job"], "order": run["order"],
            "load": run["load"], "cache": run["cache"], "arm": run["arm"], "seed": run["seed"], "duration_s": run["duration_s"],
            "slurm_job_id": job_id, "node": node, "state": state,
            "engine": {"start_attempts": start_attempts, "start_s": engine_start_s, "pool_tokens": pool_tokens,
                       "pool_differs": pool_differs, "start_verified": start_verified, "mem_fraction_observed": mem_fraction_observed,
                       "mem_fraction_differs": mem_fraction_differs(header, mem_fraction_observed) if mem_fraction_compared else None},
            "load_run": {"start_epoch": load_start}, "generator": gen}


def build_arc_record(header: Dict[str, Any], run: Dict[str, Any], *, steps: Optional[List[Dict[str, Any]]], load_start: Optional[int],
                     load_end: Optional[int], load_rc: Optional[int]) -> Dict[str, Any]:
    """arc_record.json (format delta_arc_record/1), SEALED: the after-run steps with their times and exit codes (a timeout of R2, R3 or R4 can
    depend on the engine's state after the load) and the load's end time and exit status. Never in the job's phase 1."""
    return {"format": ARC_RECORD_FORMAT, "list_id": header["list_id"], "run_id": run["run_id"],
            "load_run": {"start_epoch": load_start, "end_epoch": load_end, "rc": load_rc},
            "steps": steps, "steps_all_ok": (None if steps is None else
                                             ([s["step"] for s in steps] == list(STEPS) and all(s["result"] == "ok" for s in steps)))}


# ------------------------------------------------------------------------------------------------ the gates of format /2
def last_date_gate(header: Dict[str, Any], now: datetime.datetime, planned_s: int = 0) -> Tuple[bool, str]:
    """The per-run last-date gate (design E.5, R-LASTDATE): True while the run's PLANNED END (now + planned_s) is not after the header's
    last_date (always True without a last_date). With planned_s 0 it is the plain 'has the last date passed' of the job check. The job
    applies the gate only under pin strict (a record pin writes the difference down and goes on)."""
    ld = header["last_date"]
    if ld is None:
        return True, "ok no last_date"
    end = now + datetime.timedelta(seconds=int(planned_s))

    def stamp(t: datetime.datetime) -> str:
        return t.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if end <= parse_iso(ld):
        return True, "ok last_date=%s now=%s planned_end=%s" % (ld, stamp(now), stamp(end))
    if planned_s:
        return False, "passed last_date=%s now=%s planned_s=%d planned_end=%s" % (ld, stamp(now), int(planned_s), stamp(end))
    return False, "passed last_date=%s now=%s" % (ld, stamp(now))


def short_host(name: str) -> str:
    """The node name of a host name: what stands before the first dot (hostname may print gpua001.delta.ncsa.illinois.edu)."""
    return name.split(".", 1)[0]


def node_claim_dir(header: Dict[str, Any], job: str, hostname: str, state_root: str) -> Optional[str]:
    """<state_root>/_nodes/<node_group>/<node>: the folder a run that begins on this node makes (design B.2 step 3). None for a job with no
    node_group. ``state_root`` is the folder that holds <list_id>/ and _nodes/, that is $RESULTS_ROOT/runlist_state."""
    ng = header["jobs"][job].get("node_group")
    if ng is None:
        return None
    return os.path.join(state_root, "_nodes", ng, short_host(hostname))


def node_check(header: Dict[str, Any], job: str, hostname: str, state_root: str) -> Tuple[Optional[str], str]:
    """Design B.2 step 2 (format /2 only): (None, text) when this node may run the job, else ("node_excluded" or "node_used", text). The
    node is excluded when it is in the job's exclude_nodes; used when the job has a node_group and a run has already begun on this node
    under that group (the claim folder exists). Names are compared by their short form (before the first dot)."""
    if list_format(header) < 2:
        return None, "ok format /1: no node rules"
    jd = header["jobs"][job]
    host = short_host(hostname)
    if host in [short_host(x) for x in jd["exclude_nodes"]]:
        return "node_excluded", "node_excluded node=%s" % host
    cd = node_claim_dir(header, job, hostname, state_root)
    if cd is not None and os.path.isdir(cd):
        return "node_used", "node_used node=%s group=%s" % (host, jd["node_group"])
    return None, "ok node=%s group=%s" % (host, jd["node_group"] if jd["node_group"] is not None else "-")


# ------------------------------------------------------------------------------------------------ command line
def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _load_from_args(a: argparse.Namespace) -> Tuple[Dict[str, Any], List[Dict[str, Any]], bytes]:
    return load_list(a.list, getattr(a, "repo", None), not getattr(a, "no_file_check", False))


def cmd_validate(a: argparse.Namespace) -> int:
    try:
        with open(a.list, "rb") as fh:
            data = fh.read()
    except OSError as e:
        print("cannot read %s: %s" % (a.list, e), file=sys.stderr)
        return 1
    repo = a.repo if a.repo else os.path.dirname(os.path.dirname(os.path.abspath(a.list)))
    faults = validate_text(data, None if a.no_file_check else repo)
    if faults:
        print("\n".join(faults))
        return 1
    print("ok")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    header, runs, _ = _load_from_args(a)
    mine = job_runs(header, runs, a.job)
    ps = planned_seconds(header["allow"], [r["duration_s"] for r in mine])
    jd = header["jobs"][a.job]
    print("planned_s=%d time_limit=%s time_limit_s=%d margin_s=%d runs=%d" % (
        ps, jd["time_limit"], parse_hms(jd["time_limit"]), header["allow"]["margin_s"], len(mine)))
    return 0


def _flat(prefix: str, obj: Any, out: List[Tuple[str, str]]) -> None:
    if isinstance(obj, dict):
        for k in sorted(obj):
            if prefix == "" and k == "jobs":
                continue
            _flat(prefix + k if prefix == "" else prefix + "." + k, obj[k], out)
    else:
        out.append((prefix, "" if obj is None else str(obj).lower() if isinstance(obj, bool) else str(obj)))


def cmd_header(a: argparse.Namespace) -> int:
    header, _, data = _load_from_args(a)
    rows: List[Tuple[str, str]] = []
    _flat("", header, rows)
    rows.append(("list_sha256", sha256_bytes(data)))
    for k, v in rows:
        print("%s\t%s" % (k, v))
    return 0


def cmd_runs(a: argparse.Namespace) -> int:
    header, runs, _ = _load_from_args(a)
    for r in job_runs(header, runs, a.job):
        cols = [str(r["order"]), r["run_id"], r["load"], r["cache"], str(r["duration_s"]), str(r["seed"]),
                r["arm"] if r["arm"] is not None else "-", r["name"] if r["name"] is not None else "-",
                str(run_planned_seconds(header["allow"], r["duration_s"])), run_folder_name(r)]
        print("\t".join(cols))
    return 0


def cmd_argv(a: argparse.Namespace) -> int:
    header, runs, _ = _load_from_args(a)
    for w in run_argv(header, run_by_id(runs, a.run_id)):
        print(w)
    return 0


def cmd_job_check(a: argparse.Namespace) -> int:
    try:
        header, runs, data = _load_from_args(a)
    except ListError as e:
        print(str(e), file=sys.stderr)
        return 1
    ctx = {k: v for k, v in (("slurm_job_id", a.job_id), ("node", a.node), ("account", a.account), ("partition", a.partition),
                             ("engine", a.engine), ("state_dir", a.state_dir)) if v}
    rec = job_check(header, runs, sha256_bytes(data), a.job, expect_sha256=a.sha256, time_limit=a.time_limit,
                    hardware_file=a.hardware_file, env_dir=a.env_dir, tree_check_file=a.tree_check_file,
                    expect_tree_sha256=a.tree_sha256, state_dir=a.state_dir, restart_count=a.restart_count, partition=a.partition,
                    now=parse_iso(a.now) if a.now else None, context=ctx, skip_engine_version=a.before_flag_check,
                    repo=a.repo if a.repo else os.path.dirname(os.path.dirname(os.path.abspath(a.list))), list_path=a.list,
                    engine=a.engine, expect_engine=a.engine_expected)
    rec["list_file"] = a.list
    _write(a.out, json.dumps(rec, indent=1, sort_keys=True) + "\n")
    bad = [c for c in rec["checks"] if not c["equal"]]
    print("job_check list=%s job=%s pin=%s checks=%d all_equal=%s refused=%s" % (
        header["list_id"], a.job, header["pin"], len(rec["checks"]), str(rec["all_equal"]).lower(), str(rec["refused"]).lower()))
    for c in bad:
        print("MISMATCH %s expected=%s observed=%s" % (c["name"], json.dumps(c["expected"]), json.dumps(c["observed"])))
    return 2 if rec["refused"] else 0


def cmd_list_check(a: argparse.Namespace) -> int:
    """The checks format /2 adds (set_paths_exist, start_gate_files, fill_reproduces) against the tree --repo, for the submit helper on the
    login node: the same function the job check uses. Exit 0 when all are equal (or the list is format /1, which has none), 2 when one differs."""
    header, runs, _ = _load_from_args(a)
    if a.job not in header["jobs"]:
        raise ListError("the list has no job %r (jobs: %s)" % (a.job, ", ".join(sorted(header["jobs"]))))
    if list_format(header) != 2:
        print("list_check list=%s job=%s checks=0 all_equal=true (format /1: none of these checks)" % (header["list_id"], a.job))
        return 0
    repo = a.repo if a.repo else os.path.dirname(os.path.dirname(os.path.abspath(a.list)))
    checks = format2_checks(header, runs, a.job, repo, a.list)
    bad = [c for c in checks if not c["equal"]]
    print("list_check list=%s job=%s checks=%d all_equal=%s" % (header["list_id"], a.job, len(checks), str(not bad).lower()))
    for c in bad:
        print("MISMATCH %s expected=%s observed=%s" % (c["name"], json.dumps(c["expected"]), json.dumps(c["observed"])))
    return 2 if bad else 0


def cmd_last_date(a: argparse.Namespace) -> int:
    """Exit 0 and 'ok ...' while the run's planned end (now + --planned-s, default 0) is not after the header's last_date (or it is null);
    exit 3 and 'passed last_date=.. now=.. [planned_s=.. planned_end=..]' after it."""
    header, _, _ = _load_from_args(a)
    now = parse_iso(a.now) if a.now else datetime.datetime.now(datetime.timezone.utc)
    if now is None:
        raise ListError("--now must be an ISO time with a zone, got %r" % a.now)
    if a.planned_s < 0:
        raise ListError("--planned-s must not be negative, got %d" % a.planned_s)
    ok, text = last_date_gate(header, now, a.planned_s)
    print(text)
    return 0 if ok else 3


def cmd_job_meta(a: argparse.Namespace) -> int:
    header, _, _ = _load_from_args(a)
    if a.job not in header["jobs"]:
        raise ListError("the list has no job %r (jobs: %s)" % (a.job, ", ".join(sorted(header["jobs"]))))
    jd = header["jobs"][a.job]
    ex = jd.get("exclude_nodes") or []
    print("format\t%s" % header["format"])
    print("node_group\t%s" % (jd["node_group"] if jd["node_group"] is not None else "-"))
    print("exclude_nodes\t%s" % (",".join(ex) if ex else "-"))
    return 0


def _node_args(a: argparse.Namespace) -> Tuple[Dict[str, Any], str]:
    header, _, _ = _load_from_args(a)
    if a.job not in header["jobs"]:
        raise ListError("the list has no job %r (jobs: %s)" % (a.job, ", ".join(sorted(header["jobs"]))))
    if not RE_HOST.match(a.hostname):
        raise ListError("--hostname %r is not a host name" % a.hostname)
    return header, a.hostname


def cmd_node_check(a: argparse.Namespace) -> int:
    header, host = _node_args(a)
    if list_format(header) == 2 and header["jobs"][a.job]["node_group"] is not None and not os.path.isdir(a.state_root):
        raise ListError("--state-root %r is not a folder: the claims of node group %r cannot be read" % (a.state_root, header["jobs"][a.job]["node_group"]))
    reason, text = node_check(header, a.job, host, a.state_root)
    print(text)
    return 2 if reason else 0


def cmd_node_claim(a: argparse.Namespace) -> int:
    header, host = _node_args(a)
    cd = node_claim_dir(header, a.job, host, a.state_root) if list_format(header) == 2 else None
    print(cd if cd is not None else "-")
    return 0


def cmd_mem_check(a: argparse.Namespace) -> int:
    header, _, _ = _load_from_args(a)
    obs = None if a.observed in ("", "-") else a.observed
    d = mem_fraction_differs(header, obs)
    mf = header["cell"]["mem_fraction"]
    print("mem_fraction_differs=%s expected=%s observed=%s" % ("-" if d is None else int(d), "-" if mf is None else mf, "-" if obs is None else obs))
    return 0


def _tri(s: Optional[str]) -> Optional[bool]:
    if s is None or s == "" or s == "-":
        return None
    if s in ("1", "true", "yes"):
        return True
    if s in ("0", "false", "no"):
        return False
    raise ListError("expected 0, 1, true or false, got %r" % s)


def _opt_int(s: Optional[str]) -> Optional[int]:
    if s is None or s in ("", "-"):
        return None
    try:
        return int(s)
    except ValueError:
        raise ListError("expected an integer, got %r" % s)


def cmd_record(a: argparse.Namespace) -> int:
    header, runs, _ = _load_from_args(a)
    run = run_by_id(runs, a.run_id)
    meta = None
    if a.meta_json:
        try:
            with open(a.meta_json, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            meta = None
    mf_given = a.mem_fraction_observed is not None
    mf_obs = _parse_float(a.mem_fraction_observed) if mf_given and a.mem_fraction_observed not in ("", "-") else None
    rec = build_run_record(header, run, job_id=a.job_id, node=a.node, state=a.state, start_attempts=_opt_int(a.start_attempts),
                           engine_start_s=_opt_int(a.engine_start_s), pool_tokens=_opt_int(a.pool_tokens),
                           pool_differs=_tri(a.pool_differs), start_verified=_tri(a.start_verified), load_start=_opt_int(a.load_start),
                           meta=meta, mem_fraction_observed=mf_obs, mem_fraction_compared=mf_given)
    arc = build_arc_record(header, run, steps=read_steps(a.steps_file), load_start=_opt_int(a.load_start), load_end=_opt_int(a.load_end),
                           load_rc=_opt_int(a.load_rc))
    _write(a.out, json.dumps(rec, indent=1, sort_keys=True) + "\n")
    _write(a.arc_out or os.path.join(os.path.dirname(os.path.abspath(a.out)), "arc_record.json"), json.dumps(arc, indent=1, sort_keys=True) + "\n")
    print("run_record run=%s state=%s out=%s" % (a.run_id, a.state, a.out))
    return 0


COLUMNS_HELP = """\
columns of 'runs' (tab-separated, no header line, one line per run of the job in listed order; no field is ever empty, a null is '-'):
  1 order       2 run_id      3 load (session|synthetic|none)   4 cache (on|off)   5 duration_s   6 seed
  7 arm or '-'  8 name or '-' 9 run_planned_s (start_s+pre_s+duration_s+gen_tail_s+after_s)
  10 folder (the run's folder under $JOB_DIR/runs/, '%02d_<run_id>')
"""

JOB_CHECK_HELP = """\
job-check compares what the list expects with what this job observed and writes --out (default job_record.json):
  {format: delta_job_record/1, list_id, job, pin, checked_utc, all_equal, refused, restart_count, context, checks: [{name, expected,
  observed, equal}], list_file}.
Checks, by name: list_sha256 (sha256 of the list file against --sha256), job_exists, time_limit_s (Slurm's limit, any Slurm form,
against the list's HH:MM:SS), hardware_string (first line of --hardware-file), engine_version_line (the 'sglang version:' line of
ENV_DIR/flag_check.txt), pip_freeze_sglang_sha256 / pip_freeze_swapp_sha256 / hf_snapshot_sha256 (sha256 of those files in --env-dir),
tree_result (the 'result=' line of --tree-check-file, written by verify_tree.py, must be ok), tree_manifest_sha256 (its 'manifest_sha256='
line against --tree-sha256; a missing file or option is a difference), last_date (now not after the header's), started_markers (only
when --state-dir is given: no run of the job has a 'started' folder in <state-dir>/<run_id>/ unless --restart-count is above 0),
restart_on_preemptible_partition (only with --restart-count above 0 and --partition), partition_family (only with --partition).
Format /2 adds (they use --repo, the tree the job runs from): set_paths_exist (every "<path>.json:<key>" word of the job's runs names a
file of the tree; expected [] observed the missing ones), start_gate_files (only when start_gate is not null: the sha256 of the reference
and the tolerance file), fill_reproduces (only when fill is not null: "python -I <tree>/slurm/delta/cellb_lists.py verify LIST --repo
<tree>" exits 0; observed "reproduced", "verifier missing", "timeout ..." or "differs (exit N): ..."). A /1 list gets none of the three.
A list_sha256 that differs is refused under EVERY pin (exit 2, refused=true), as for a strict pin; every other difference is refused only
under pin strict.
With --before-flag-check the engine_version_line check is left out (the record lists it under 'skipped'): the job calls the check once
before its flag check, so that a refusal does not wait for it, and once after. --engine and --state-dir go into the record's context.
Output on stdout: one line 'job_check list=.. job=.. pin=.. checks=N all_equal=true|false refused=true|false' and, for every check
that differs, a line 'MISMATCH <name> expected=<json> observed=<json>'.
Exit: 0 when all are equal or the pin is 'record' (and the list's sha256 is the given one); 2 when the pin is 'strict' and something
differs, or the list's sha256 differs whatever the pin; 1 when the list is invalid or an argument is wrong (the job treats every non-zero
exit as a refusal).
"""

RECORD_HELP = """\
record writes --out (run_record.json, format delta_run_record/2, a file of the job's phase 1) and, beside it, the SEALED arc_record.json
(format delta_arc_record/1; --arc-out names another place) for run RUN_ID of LIST. The values come from the shell; options not given are null.
  --job-id --node --state (done|failed|cut|...)  --start-attempts N  --engine-start-s N  --pool-tokens N  --pool-differs 0|1
  --start-verified true|false  --load-start EPOCH  --load-end EPOCH  --load-rc N
  --mem-fraction-observed X  the mem_fraction_static the engine logged ('-' when it was not found); the record then holds
                   engine.mem_fraction_observed and engine.mem_fraction_differs (null without the option, and when the header has no mem_fraction)
  --steps-file F   arc_steps.tsv: no header, 5 tab-separated columns: step (R0..R7), start, end, exit status, result (ok|failed|timeout)
  --meta-json F    the generator's meta.json (session runs only). WHITELIST, nothing else of it is copied: into the record's 'generator'
                   object {status, hardware, engine_label, seeds, start_state_verified, slurm_env: {node, job_id}, abort_reason (text,
                   first 200 characters), t_end_s, t_abort_s, requests_total_ge_1 (whether 'requests_total' is at least 1)}; the last
                   four are read from meta['outcome'], else the top level.
run_record.json holds list_id, run_id, job, order, load, cache, arm, seed, duration_s from the list, the state, the engine's start facts
and load_run.start_epoch. It holds NO step, no time of an after-run step, and no end time or exit status of the load: those, and 'steps'
(the parsed file) and 'steps_all_ok' (true when the steps are exactly R0..R7 and every result is ok), are in arc_record.json only.
"""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="runlist.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("list", metavar="LIST", help="the run-list file (runlists/<name>.jsonl)")
        p.add_argument("--repo", default=None, help="the repository top, for the check of each config file and its sha256 "
                       "(default: the parent of the list's folder)")
        p.add_argument("--no-file-check", action="store_true", help="skip the check that config files exist with the named sha256")

    p = sub.add_parser("validate", help="every rule of the format", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="validate LIST: prints 'ok' (exit 0) or one fault per line (exit 1).")
    common(p)
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("plan", help="planned seconds and time limit of a job", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="plan LIST JOB: validates the list, prints ONE line "
                       "'planned_s=N time_limit=HH:MM:SS time_limit_s=N margin_s=N runs=N' (words separated by one blank).")
    common(p)
    p.add_argument("job", metavar="JOB")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("header", help="the header's scalar fields", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="header LIST: validates the list and prints one 'dotted.key<TAB>value' line for every scalar of the "
                       "header except 'jobs' (for example cell.tp, cell.kv_tokens, cell.mem_fraction (empty when null), allow.start_s, "
                       "after.caps_s.R2, sample_s, pin, list_id), then 'list_sha256<TAB>H' (sha256 of the file). null is an empty value.")
    common(p)
    p.set_defaults(fn=cmd_header)
    p = sub.add_parser("runs", help="one tab-separated line per run of a job", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="runs LIST JOB: the runs of the job in listed order.\n" + COLUMNS_HELP)
    common(p)
    p.add_argument("job", metavar="JOB")
    p.set_defaults(fn=cmd_runs)
    p = sub.add_parser("argv", help="the generator's argument vector", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="argv LIST RUN_ID: the vector, one word per line. session: the config path, the run name, '--seed', "
                       "the seed, then '--set' and the word, for each --set word, in order. synthetic: '--duration-s' D '--tokens' T "
                       "'--seed' N (options of probe_prefill.py). none: nothing. Read it with: while IFS= read -r w; do ...; done.")
    common(p)
    p.add_argument("run_id", metavar="RUN_ID")
    p.set_defaults(fn=cmd_argv)
    p = sub.add_parser("job-check", help="expected against observed, writes job_record.json", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="job-check LIST JOB --sha256 H --time-limit T --hardware-file F --env-dir D "
                       "[--tree-check-file F2 --tree-sha256 H2 --state-dir S --restart-count N --partition P ...]\n\n" + JOB_CHECK_HELP)
    common(p)
    p.add_argument("job", metavar="JOB")
    p.add_argument("--sha256", required=True, help="the list's sha256 as the submission gave it (RUNLIST_SHA256)")
    p.add_argument("--time-limit", required=True, help="Slurm's time limit of this job (any Slurm form)")
    p.add_argument("--hardware-file", required=True, help="hardware_string.txt of this job")
    p.add_argument("--env-dir", required=True, help="the folder with pip_freeze_sglang.txt, pip_freeze_swapp.txt, hf_snapshot.txt, flag_check.txt")
    p.add_argument("--tree-check-file", default=None, help="tree_check.txt written by verify_tree.py")
    p.add_argument("--tree-sha256", default=None, help="the manifest's expected sha256 (TREE_SHA256)")
    p.add_argument("--state-dir", default=None, help="runlist_state/<list_id> folder holding <run_id>/started markers")
    p.add_argument("--restart-count", type=int, default=0, help="SLURM_RESTART_COUNT (default 0)")
    p.add_argument("--partition", default=None)
    p.add_argument("--account", default=None)
    p.add_argument("--job-id", default=None)
    p.add_argument("--node", default=None)
    p.add_argument("--engine", default=None, help="the engine kind the job runs (sglang or mock); recorded in the context, and compared with --engine-expected "
                   "(the check engine_kind: a difference, so a refusal under pin strict)")
    p.add_argument("--engine-expected", default="sglang", help="the engine kind the check expects (default sglang; the job passes mock only for a test tree)")
    p.add_argument("--before-flag-check", action="store_true",
                   help="leave the engine_version_line check out (flag_check.txt is not written yet); the record lists it under 'skipped'")
    p.add_argument("--now", default=None, help="ISO time with zone to use as now (tests)")
    p.add_argument("--out", default="job_record.json")
    p.set_defaults(fn=cmd_job_check)
    p = sub.add_parser("list-check", help="the checks format /2 adds, for the login node", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="list-check LIST JOB --repo TREE: set_paths_exist, start_gate_files and fill_reproduces of the job check against the "
                       "tree TREE (the submit helper runs it on the login node, so that a refusal costs no queue wait). Output as job-check: one "
                       "line 'list_check list=.. job=.. checks=N all_equal=true|false' and a 'MISMATCH name expected=.. observed=..' line for each "
                       "difference; exit 0 when all are equal (a /1 list has none of the checks), 2 when one differs, 1 for a bad argument.")
    common(p)
    p.add_argument("job", metavar="JOB")
    p.set_defaults(fn=cmd_list_check)
    p = sub.add_parser("last-date", help="has the header's last_date passed", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="last-date LIST [--planned-s N] [--now ISO]: prints 'ok ...' and exits 0 while the run's planned end "
                       "(now + N seconds, N default 0) is not after the header's last_date (or it is null), 'passed last_date=.. now=.. "
                       "[planned_s=.. planned_end=..]' and exits 3 after it. The job asks before it starts each run, with the run's planned "
                       "seconds, and applies the answer only under pin strict (marker skipped_date); a record pin goes on.")
    common(p)
    p.add_argument("--planned-s", type=int, default=0, help="the run's planned seconds (runs, column 9)")
    p.add_argument("--now", default=None, help="ISO time with zone to use as now (tests)")
    p.set_defaults(fn=cmd_last_date)
    p = sub.add_parser("job-meta", help="node_group and exclude_nodes of a job", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="job-meta LIST JOB: three lines 'key<TAB>value': format (the list's format), node_group ('-' for null) and "
                       "exclude_nodes (comma-separated node names, '-' for none; a /1 list has none). No value holds a blank or a tab.")
    common(p)
    p.add_argument("job", metavar="JOB")
    p.set_defaults(fn=cmd_job_meta)
    for nm, fn, hp in (("node-check", cmd_node_check, "node-check LIST JOB --hostname H --state-root R: exit 0 and 'ok node=..' when this node may run "
                        "the job; exit 2 and 'node_excluded node=..' when the node is in the job's exclude_nodes, or 'node_used node=.. group=..' "
                        "when the job has a node_group and <R>/_nodes/<group>/<node> exists. R is $RESULTS_ROOT/runlist_state. Format /2 only "
                        "(a /1 list: exit 0). Names are compared by their short form (before the first dot). Exit 1: a bad argument, or R "
                        "is not a folder while the job has a node_group."),
                       ("node-claim", cmd_node_claim, "node-claim LIST JOB --hostname H --state-root R: prints the folder a run that begins on "
                        "this node must make (mkdir -p) and write info.txt in: <R>/_nodes/<group>/<node>; '-' when the job has no node_group "
                        "or the list is format /1.")):
        p = sub.add_parser(nm, help=hp.split(":")[0], formatter_class=argparse.RawDescriptionHelpFormatter, description=hp)
        common(p)
        p.add_argument("job", metavar="JOB")
        p.add_argument("--hostname", required=True, help="the node's host name (hostname)")
        p.add_argument("--state-root", required=True, help="$RESULTS_ROOT/runlist_state")
        p.set_defaults(fn=fn)
    p = sub.add_parser("mem-check", help="the engine's mem_fraction_static against the header's", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="mem-check LIST OBSERVED: prints 'mem_fraction_differs=0|1|- expected=.. observed=..' (exit 0): 1 when the header's "
                       "cell.mem_fraction is a number and OBSERVED (the mem_fraction_static the engine logged, '-' if not found) is another number "
                       "or missing, '-' when the header has none. Recorded per run beside pool_differs, never a refusal.")
    common(p)
    p.add_argument("observed", metavar="OBSERVED")
    p.set_defaults(fn=cmd_mem_check)
    p = sub.add_parser("record", help="a run's run_record.json", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="record LIST RUN_ID --out run_record.json [options]\n\n" + RECORD_HELP)
    common(p)
    p.add_argument("run_id", metavar="RUN_ID")
    p.add_argument("--out", required=True)
    for opt in ("job-id", "node", "state", "start-attempts", "engine-start-s", "pool-tokens", "pool-differs", "start-verified",
                "load-start", "load-end", "load-rc", "steps-file", "meta-json", "mem-fraction-observed", "arc-out"):
        p.add_argument("--" + opt, default=None)
    p.set_defaults(fn=cmd_record)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return int(a.fn(a))
    except ListError as e:
        print(str(e), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
