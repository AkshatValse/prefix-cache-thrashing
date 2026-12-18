#!/usr/bin/env python3
"""The run lists of cell B as generators, and the proof that a list is the generators' output (standard library only, Python 3.9+).

Round R2a, design COORD/icml-2027/R2_DESIGN_2026-11-16.md A.2, A.3, A.5 and the job half of A.6, R2_SPEC_2026-11-17.md Sec. 1.

Every list of the cell (C0R, E0a, Stage C, E0b, E2, the dose probe, the D7 runs, resubmissions, repeats) and the three shakedown lists
S4, S5 and S6-overload are written by one function of this file from plain inputs:
  * ``prereg/cellb/freeze_inputs.json`` (format ``cellb_freeze_inputs/1``, :data:`INPUTS_HELP`): every number Freeze D fixes;
  * for the lists of fill 2 (E2, dose) and the D7 list the records of the earlier stages (the files named in :data:`RECORDS`), the
    selection of slurm/delta/cellb_rules.py and the registration;
  * for a resubmission or a repeat a source list and a spec file (:data:`TODO_HELP`).
The list's ``fill`` block names the sha256 of cellb_rules.py and of every input; ``verify LIST --repo TREE`` rebuilds the list from the
tree's own copies of those inputs and requires BYTE EQUALITY (exit 0 or 1). The job runs it as ``fill_reproduces`` (runlist.py
``run_verifier``) and so does the submit helper on the login node, so a list that was edited by one byte, or built from a record that is not
the committed one, never starts an engine under pin strict.

Command line (python3 -I slurm/delta/cellb_lists.py SUB ...): verify, c0r, e0a, stagec, e0b, e2, dose, d7, resubmit, repeat, s4, s5,
s6-overload, s6-real, s7-strict, rehearsal-inputs. Each generator writes the list to --out (default runlists/<list_id>.jsonl of --repo) and prints one line per
job with its planned seconds and time limit. ``--help`` of each says what it reads.

The registered lists are format /2, pin from the inputs (strict), ``last_date`` from the inputs, and the header blocks cell, env, after,
sample_s byte-equal in every list of the cell (:func:`header`). Time limit of every job (R-TIME): the smallest multiple of 300 s that is at
least planned_s + start_s + 120. A strict list's after-run check lasts the sum of its caps, so ``allow.after_s`` (and ``allow_c0r.after_s``) IS
that sum (runlist.py refuses a strict list that plans less). The generators of C0R and S5 (and ``verify`` of a C0R list) read PARTIAL inputs:
the header blocks alone must be valid, every other key may be null ("not frozen yet"; :func:`validate_inputs`).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent                    # slurm/delta of the tree this copy of the code is in
TOP = HERE.parents[1]                                     # its repository top


def _load(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)           # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)                          # type: ignore[union-attr]
    return mod


gen = _load("delta_runlist_gen_module", TOP / "analysis" / "delta" / "runlist_gen.py")   # build_list, closed_words, e2_words, rotate
rl = gen.rl                                                                              # slurm/delta/runlist.py of the same tree
rules = _load("cellb_rules_module", HERE / "cellb_rules.py")

INPUTS_FORMAT = "cellb_freeze_inputs/1"
TODO_FORMAT = "cellb_todo_spec/1"
PROFILES = ("registered", "rehearsal")
KINDS = ("c0r", "e0a", "stagec", "e0b", "e2", "dose", "d7", "rs", "rep")
FROZEN_KINDS = ("c0r", "e0a", "stagec", "e0b")            # rebuilt from the freeze inputs alone (header fill null)
FILL_KINDS = ("e2", "dose", "d7", "rs", "rep")            # header fill names the rules and every input

# the files the lists read (paths relative to the repository top); the registration is a path the caller gives
FREEZE_INPUTS = "prereg/cellb/freeze_inputs.json"
RECORDS = {"e0a_calibration": "prereg/cellb/records/e0a_calibration.json", "stagec_record": "prereg/cellb/records/stagec_record.json",
           "e0b_record": "prereg/cellb/records/e0b_record.json", "selection": "prereg/cellb/records/fill2_selection.json",
           "stagec_record_d7": "prereg/cellb/records/stagec_record_d7.json"}
STAGEC_RECORD, STAGEC_RECORD_D7 = RECORDS["stagec_record"], RECORDS["stagec_record_d7"]
FILL_ROLES = tuple(r for r in RECORDS if r != "stagec_record_d7")      # the roles with a command-line option: the D7 path is chosen through --stagec-record
CALIB_PATH = RECORDS["e0a_calibration"]                   # the E0b words name it (design A.5): it arrives in the wave-2 tree
RULES_REL = "slurm/delta/cellb_rules.py"
RE_REGISTRATION = re.compile(r"^configs/agentload_prereg_cellb_[0-9]{8}\.yaml\Z")

# design A.3 constants
E0A_N = 32                                                # the closed population of the cache-off runs
E0A_NODE_GROUP = "cellb-e0a"
C0R_NODE_GROUP = "cellb-c0r"
RUN_NAMES = {"e0_miss": "agentload_e0_miss", "c_closed": "agentload_c_closed", "e0_cap": "agentload_e0_cap", "e2_burst": "agentload_e2_burst"}
ROLE_SUFFIX = {"e0_miss": "_e0_miss.yaml", "c_closed": "_c_closed.yaml", "e0_cap": "_e0_cap.yaml", "e2_burst": "_e2_burst.yaml"}
C0R_SHORT_S, C0R_LONG_S, C0R_SEED = 600, 2700, 0
LIST_IDS = {"c0r": "cellb_c0r", "e0a": "cellb_e0a", "stagec": "cellb_stagec", "e0b": "cellb_e0b", "e2": "cellb_e2_f2", "dose": "cellb_dose_f2",
            "d7": "cellb_d7_f1"}

# R-TIME and the plan
TIME_STEP_S = 300
TIME_EXTRA_S = 120

# S6-overload (see the comment at s6_overload)
S6_RATE_MULT = "1.67"
S6_LAMBDA_REF = 1.0
S6_DURATION_S = 1200
S6_T_BURST_S = 300
S6_BURST_N = 200
S6_BURST_WIDTH_S = 60

REGISTERED_CELL = {"hardware_string": "NVIDIA A100-SXM4-40GB, 40960 MiB x4", "partition_family": "gpuA100x4", "gpus": 4,
                   "model": "Qwen/Qwen2.5-32B-Instruct", "hf_revision": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
                   "engine_version_line": "sglang version: 0.5.22", "tp": 4, "context_len": 49152, "policy": "fcfs", "refresh": 1,
                   "engine_extra_args": "", "engine_label": "sglang-fcfs-r1-cellb"}
REGISTERED_MEM_FRACTION = 0.9                             # R2_SPEC Sec. 1 item 1 (the header carries it; the job compares the engine's logged fraction with it)
REGISTERED_POOLS = (300000, 275000)                       # R2_SPEC Sec. 1 item 2 (a load test decides which; generators take the pool as a parameter)
REGISTERED_ALLOW = {"setup_s": 600, "job_start_burn_s": 85, "start_s": 600, "pre_s": 180, "gen_tail_s": 30, "margin_s": 600}   # after_s = sum of caps; setup_s and start_s 600: cold-node start (2026-11-18)
# after_s is REPLACED by the sum of the caps (as for header.allow): a strict list's after-run check lasts the sum of its caps, and C0R is a strict list
# (fix round 3, A3). The 450 kept here is only the number the first design gave (before the constant time); the registered profile compares
# header.allow_c0r with this dict with after_s replaced, and no plan or limit is written into the code as a constant.
REGISTERED_ALLOW_C0R = {"setup_s": 600, "job_start_burn_s": 85, "start_s": 600, "pre_s": 150, "gen_tail_s": 30, "after_s": 450, "margin_s": 120}   # setup_s and start_s 600: cold-node start (2026-11-18)
REGISTERED_FIXED = {                                      # every number the design (A.2, A.7, E.3, E.6) gives a value for
    "job_prefix": "cb", "seeds_e0a": [0, 1, 2], "seeds_e2": [0, 1, 2, 3], "seed_stagec": 0, "seed_e0b": 0, "dose_seed": 0,
    "e0b_mults": [1.25, 1.5, 1.75, 2.0, 2.5, 3.0],
    "durations": {"e0a": 2700, "stagec": 2700, "e0b": 8700, "e2": 8700, "dose": 8700},
    "warmup_s": 900, "t_burst_s": 1200, "burst_width_s": 60, "a2_limit": 0.05, "cache_off_max": 0.01, "n_cap_margin": 0.05, "salt": 1,
    "points": {"round": 0.05, "lo": 1.1, "hi_frac": 0.9, "fit_frac": 0.8, "end_window_s": 300}}
FI_KEYS = ("format", "profile", "last_date", "job_prefix", "header", "seeds_e0a", "seeds_e2", "seed_stagec", "seed_e0b", "dose_seed",
           "stagec_grid", "stagec_jobs", "stagec_peak", "e0b_mults", "durations", "warmup_s", "t_burst_s", "burst_width_s", "burst_n", "dose_sizes", "d7",
           "a2_limit", "cache_off_max", "points", "n_cap_margin", "salt", "rotation", "engine_label", "configs", "speed")
# the lists made from PARTIAL inputs (C0R is generated before the predictions, the workload files of the cell and the speed reference exist; S5 is
# its shakedown): the keys that must be valid, the others must only be present and may be null (validate_inputs, partial)
PARTIAL_KINDS = ("c0r", "s5")
PARTIAL_CORE_KEYS = ("format", "profile", "job_prefix", "last_date", "header", "engine_label")
HEADER_BLOCK_KEYS = ("pin", "cell", "env", "after", "allow", "allow_c0r", "sample_s")
DURATION_KEYS = ("e0a", "stagec", "e0b", "e2", "dose")
D7_KEYS = ("n_min", "hit_below", "metric")
PEAK_KEYS = ("populations", "seeds")
REGISTERED_PEAK_POPULATIONS = 5                           # round-3 point 2b: three seeds at the five populations around the predicted peak
POINT_KEYS = ("round", "lo", "hi_frac", "fit_frac", "end_window_s")

INPUTS_HELP = """\
prereg/cellb/freeze_inputs.json, format cellb_freeze_inputs/1 (design A.7). Every key is required; for the generators of C0R and S5 (and for
verify of a C0R list) only format, profile, job_prefix, last_date, header (all seven blocks) and engine_label must be valid: every other key
must be present and may be null ("not frozen yet"), and a value that is not null is checked as in a full file.
  format          "cellb_freeze_inputs/1"
  profile         "registered" (cell B: the 32B on gpuA100x4; the fixed numbers of the design are checked) or "rehearsal" (the 7B on the A40
                  partition, pool 150000, pin strict from "rehearsal-inputs", short durations; design F step 11; only the structure is checked)
  last_date       ISO time with a zone (registered), or null; job_prefix "cb"
  header          {pin, cell (the 14 keys of format /2: kv_tokens and mem_fraction are numbers given here), env (the three sha256 values),
                   after (R1's after-run block with caps_s), allow and allow_c0r (registered lists; after_s equals the sum of the caps in both), sample_s}
  seeds_e0a, seeds_e2, seed_stagec, seed_e0b, dose_seed, stagec_grid (ints), stagec_jobs (how many jobs hold the grid; 4 registered),
  stagec_peak {populations, seeds} (the peak window of Stage C: populations are consecutive members of stagec_grid, ascending, five in the
  registered profile and one or more in the rehearsal profile; seeds are exactly [seed_stagec + 1, seed_stagec + 2]: at each of these
  populations Stage C makes, besides the grid run, one run with each of the two seeds, in the extra jobs sc_x1 and sc_x2),
  e0b_mults, durations {e0a, stagec, e0b, e2, dose}, warmup_s, t_burst_s, burst_width_s, burst_n,
  dose_sizes (the burst sizes of the dose probe, none equal to burst_n; 4 registered), d7 {n_min, hit_below, metric}, a2_limit,
  cache_off_max, points {round, lo, hi_frac, fit_frac, end_window_s}, n_cap_margin, salt, rotation (the rule's text), engine_label (equal to
  header.cell.engine_label), configs {path: sha256} (the four workload files of the lists, one per role by the end of the file name:
  *_e0_miss.yaml, *_c_closed.yaml, *_e0_cap.yaml, *_e2_burst.yaml, and any other file Freeze D binds), speed (null, or {reference: {path,
  sha256}, tolerance: {path, sha256}}: the start gate of the registered lists; required in the registered profile)
"""
TODO_HELP = """\
the spec of a resubmission or a repeat (format cellb_todo_spec/1), a file of the repository (runlists/<list_id>.spec.json):
  {format, kind: "resubmit"|"repeat", k: 1.., source_list: "runlists/<list>.jsonl",
   jobs: [{name: new job name, source_job: a job of the source list, runs: [run ids of that job, in the source order],
           exclude_nodes: [node names, optional], node_group: optional (default: the source job's)}]}
resubmit keeps each run id and its words (the original never began); repeat gives each run the id <id>.r1 (an .r1 run is never repeated).
The new list is cellb_rs_<k> or cellb_rep_<k>: header cell, env, after, allow, sample_s, last_date, pin and start_gate of the source list.
"""


class InputsError(ValueError):
    def __init__(self, faults: Sequence[str]):
        self.faults = list(faults)
        super().__init__("\n".join(self.faults))


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_path(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def ptext(m: Any) -> str:
    """A multiple as it is written in an id: the shortest decimal text of the float with the point written p (1.35 -> 1p35, 2.0 -> 2p0)."""
    return repr(float(m)).replace(".", "p")


def rate_text(m: Any) -> str:
    """The text of a rate multiple in the ``arrivals.rate_mult=`` word: ``%.2f`` (never 1.3500000000000001)."""
    return "%.2f" % float(m)


def time_limit(allow: Dict[str, Any], durations: Sequence[int]) -> Tuple[int, str]:
    """(planned seconds, R-TIME limit): the smallest multiple of 300 s at least planned_s + start_s + 120 (design A.2)."""
    planned = rl.planned_seconds(allow, durations)
    need = planned + int(allow["start_s"]) + TIME_EXTRA_S
    return planned, rl.format_hms(int(math.ceil(need / float(TIME_STEP_S))) * TIME_STEP_S)


def _rel(repo: Path, p: Any) -> str:
    """A path relative to the repository with forward slashes (an absolute path must lie inside the repository)."""
    q = Path(p)
    if not q.is_absolute():
        return q.as_posix()
    try:
        return q.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        raise InputsError(["%s is not inside the repository %s" % (p, repo)])


def _read_json(repo: Path, rel: str, what: str) -> Any:
    p = repo / rel
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as e:
        raise InputsError(["cannot read %s %s: %s" % (what, rel, e)])


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ------------------------------------------------------------------------------------------------ the inputs: validation and loading
def config_role_paths(fi: Dict[str, Any]) -> Dict[str, str]:
    """Role -> path of the four workload files of ``fi['configs']`` (the role is the end of the file name); a role with no file or two
    files raises InputsError."""
    out: Dict[str, str] = {}
    faults = []
    for role, suf in ROLE_SUFFIX.items():
        hit = sorted(p for p in fi["configs"] if p.endswith(suf))
        if len(hit) != 1:
            faults.append("configs: the role %s (a file name ending %s) has %d files: %s" % (role, suf, len(hit), hit))
        else:
            out[role] = hit[0]
    if faults:
        raise InputsError(faults)
    return out


def _peak_faults(fi: Dict[str, Any], reg: bool, unset: Any) -> List[str]:
    """The faults of the key ``stagec_peak`` (the peak window of Stage C, round-3 point 2b): {populations, seeds}. ``populations``: a non-empty
    list of distinct members of ``stagec_grid``, ascending, CONSECUTIVE in the sorted grid (no grid value between two of them left out); exactly
    five in the registered profile, one or more in the rehearsal profile. ``seeds``: exactly [seed_stagec + 1, seed_stagec + 2] in both."""
    pk = fi["stagec_peak"]
    if unset("stagec_peak"):
        return []
    if not (isinstance(pk, dict) and set(pk) == set(PEAK_KEYS)):
        return ["stagec_peak must be {populations: list of grid values, seeds: [seed_stagec + 1, seed_stagec + 2]}"]
    f: List[str] = []
    ps, g = pk["populations"], fi["stagec_grid"]
    if not (isinstance(ps, list) and ps and all(_is_int(x) for x in ps) and len(set(ps)) == len(ps)):
        f.append("stagec_peak.populations must be a non-empty list of distinct integers")
    elif ps != sorted(ps):
        f.append("stagec_peak.populations must be ascending")
    elif reg and len(ps) != REGISTERED_PEAK_POPULATIONS:
        f.append("stagec_peak.populations must hold exactly %d populations in the registered profile" % REGISTERED_PEAK_POPULATIONS)
    elif not unset("stagec_grid") and isinstance(g, list) and g and all(_is_int(x) for x in g):
        sg = sorted(g)
        out = [x for x in ps if x not in sg]
        if out:
            f.append("stagec_peak.populations %s are not members of stagec_grid" % out)
        elif sg[sg.index(ps[0]):sg.index(ps[0]) + len(ps)] != ps:
            f.append("stagec_peak.populations must be consecutive in the sorted stagec_grid (a grid value lies between two of them)")
    sd = pk["seeds"]
    if not (isinstance(sd, list) and all(_is_int(x) for x in sd)):
        f.append("stagec_peak.seeds must be a list of integers, [seed_stagec + 1, seed_stagec + 2]")
    elif not unset("seed_stagec") and _is_int(fi["seed_stagec"]) and sd != [fi["seed_stagec"] + 1, fi["seed_stagec"] + 2]:
        f.append("stagec_peak.seeds must be exactly [seed_stagec + 1, seed_stagec + 2] = %s" % [fi["seed_stagec"] + 1, fi["seed_stagec"] + 2])
    return f


def validate_inputs(fi: Any, repo: Optional[Path] = None, partial: bool = False) -> List[str]:
    """Every fault of a freeze-inputs object ([] means it is valid). With ``repo`` each workload file must exist with the named sha256.

    ``partial`` is THE rule of the partial inputs (fix round 3, A4), used for the generators of C0R and S5 and for ``verify`` of a C0R list
    (:data:`PARTIAL_KINDS`) and for nothing else: the inputs are valid when the keys of :data:`PARTIAL_CORE_KEYS` (format, profile, job_prefix,
    last_date, header with all seven blocks, engine_label) are valid under the rules below; every other key of :data:`FI_KEYS` must be PRESENT and
    may be null ("not frozen yet"); a value that is not null is checked exactly as in a full file. A C0R list's bytes depend on the core keys
    alone, so a list made from a partial file verifies byte for byte against the completed file."""
    f: List[str] = []
    if not isinstance(fi, dict):
        return ["the inputs are not a JSON object"]
    for k in FI_KEYS:
        if k not in fi:
            f.append("missing key %r" % k)
    for k in fi:
        if k not in FI_KEYS:
            f.append("unknown key %r" % k)
    if f:
        return f

    def unset(k: str) -> bool:      # a key that is null in a PARTIAL file (never a core key): its checks are skipped
        return partial and k not in PARTIAL_CORE_KEYS and fi[k] is None

    if fi["format"] != INPUTS_FORMAT:
        f.append("format must be %r, got %r" % (INPUTS_FORMAT, fi["format"]))
    prof = fi["profile"]
    if prof not in PROFILES:
        f.append("profile must be one of %s, got %r" % (PROFILES, prof))
    reg = prof == "registered"
    ld = fi["last_date"]
    if ld is None:
        if reg:
            f.append("last_date must be an ISO time in the registered profile")
    elif rl.parse_iso(ld) is None:
        f.append("last_date must be null or an ISO time with a zone, got %r" % (ld,))
    if not (isinstance(fi["job_prefix"], str) and re.match(r"^[a-z0-9]{1,8}\Z", fi["job_prefix"])):
        f.append("job_prefix must be 1 to 8 lower-case letters or digits")
    # the header blocks
    h = fi["header"]
    if not isinstance(h, dict) or set(h) != set(HEADER_BLOCK_KEYS):
        f.append("header must hold exactly %s" % ", ".join(HEADER_BLOCK_KEYS))
        return f
    if h["pin"] not in ("strict", "record"):
        f.append("header.pin must be strict or record")
    if reg and h["pin"] != "strict":
        f.append("header.pin must be strict in the registered profile")
    if not isinstance(h["cell"], dict) or set(h["cell"]) != set(rl.CELL_KEYS_2):
        f.append("header.cell must hold exactly %s" % ", ".join(rl.CELL_KEYS_2))
        return f
    if not isinstance(h["env"], dict) or set(h["env"]) != set(rl.ENV_KEYS):
        f.append("header.env must hold exactly %s" % ", ".join(rl.ENV_KEYS))
    if not isinstance(h["after"], dict) or set(h["after"]) != set(rl.AFTER_KEYS) or not isinstance(h["after"].get("caps_s"), dict):
        f.append("header.after must hold exactly %s (caps_s an object)" % ", ".join(rl.AFTER_KEYS))
        return f
    for nm in ("allow", "allow_c0r"):
        if not isinstance(h[nm], dict) or set(h[nm]) != set(rl.ALLOW_KEYS):
            f.append("header.%s must hold exactly %s" % (nm, ", ".join(rl.ALLOW_KEYS)))
            return f
    if not _is_int(h["sample_s"]) or h["sample_s"] < 1:
        f.append("header.sample_s must be a positive integer")
    kv = h["cell"]["kv_tokens"]
    if not (_is_int(kv) and kv >= 1):
        f.append("header.cell.kv_tokens must be a positive integer (the pool is a number the inputs give, never 'native' in a cell list)")
    if reg:
        mf = h["cell"]["mem_fraction"]
        if not (_is_num(mf) and mf == REGISTERED_MEM_FRACTION):
            f.append("header.cell.mem_fraction must be %s in the registered profile (R2_SPEC Sec. 1 item 1: the engine's own fraction gives a pool of "
                     "154,153 tokens, below either registered pool), got %r" % (REGISTERED_MEM_FRACTION, mf))
        if not (_is_int(kv) and kv in REGISTERED_POOLS):
            f.append("header.cell.kv_tokens must be one of %s in the registered profile (R2_SPEC Sec. 1 item 2: Akshat's rule of 2026-11-16 22:45 applied "
                     "to the memory a process can use), got %r" % (list(REGISTERED_POOLS), kv))
        for k, v in REGISTERED_CELL.items():
            if h["cell"].get(k) != v:
                f.append("header.cell.%s must be %r in the registered profile, got %r" % (k, v, h["cell"].get(k)))
        if h["sample_s"] != 1:
            f.append("header.sample_s must be 1 in the registered profile")
        caps = h["after"]["caps_s"]
        if all(_is_int(v) for v in caps.values()):
            # a strict list's after-run check lasts the sum of its caps (constant time), so BOTH allowances take that sum as after_s (fix round 3, A2, A3)
            want = dict(REGISTERED_ALLOW, after_s=sum(caps.values()))
            if h["allow"] != want:
                f.append("header.allow must be %s in the registered profile (after_s is the sum of the caps, %d)" % (want, sum(caps.values())))
            want_c0r = dict(REGISTERED_ALLOW_C0R, after_s=sum(caps.values()))
            if h["allow_c0r"] != want_c0r:
                f.append("header.allow_c0r must be %s in the registered profile (after_s is the sum of the caps, %d)" % (want_c0r, sum(caps.values())))
        for k, v in REGISTERED_FIXED.items():
            if not unset(k) and fi[k] != v:
                f.append("%s must be %r in the registered profile, got %r" % (k, v, fi[k]))
    if fi["engine_label"] != h["cell"].get("engine_label"):
        f.append("engine_label %r differs from header.cell.engine_label %r" % (fi["engine_label"], h["cell"].get("engine_label")))
    # seeds, grids, sizes (a key that is null in a partial file is skipped; every other value is checked as in a full file)
    for k in ("seeds_e0a", "seeds_e2"):
        v = fi[k]
        if not unset(k) and not (isinstance(v, list) and v and all(_is_int(x) and x >= 0 for x in v) and len(set(v)) == len(v)):
            f.append("%s must be a non-empty list of distinct non-negative integers" % k)
    for k in ("seed_stagec", "seed_e0b", "dose_seed", "salt"):
        if not unset(k) and not (_is_int(fi[k]) and fi[k] >= 0):
            f.append("%s must be a non-negative integer" % k)
    g = fi["stagec_grid"]
    if not unset("stagec_grid") and not (isinstance(g, list) and g and all(_is_int(x) and x >= 1 for x in g) and len(set(g)) == len(g)):
        f.append("stagec_grid must be a non-empty list of distinct positive integers")
    elif not unset("stagec_grid") and not unset("stagec_jobs"):
        if not (_is_int(fi["stagec_jobs"]) and fi["stagec_jobs"] >= 1 and len(g) % fi["stagec_jobs"] == 0):
            f.append("stagec_jobs must be a positive integer that divides the %d grid values" % len(g))
        elif reg and (len(g) != 16 or fi["stagec_jobs"] != 4):
            f.append("the registered profile has 16 grid values in 4 jobs")
    elif unset("stagec_grid") and not unset("stagec_jobs") and not (_is_int(fi["stagec_jobs"]) and fi["stagec_jobs"] >= 1):
        f.append("stagec_jobs must be a positive integer")
    f.extend(_peak_faults(fi, reg, unset))
    em = fi["e0b_mults"]
    if not unset("e0b_mults"):
        if not (isinstance(em, list) and em and all(_is_num(x) and x > 0 for x in em) and em == sorted(set(em))):
            f.append("e0b_mults must be an ascending list of distinct positive numbers")
        elif any(float(rate_text(x)) != float(x) for x in em):
            f.append("every e0b multiple must be written exactly by %%.2f, got %r" % (em,))
    du = fi["durations"]
    du_ok = isinstance(du, dict) and set(du) == set(DURATION_KEYS) and all(_is_int(v) and v >= 1 for v in du.values())
    if not unset("durations") and not du_ok:
        f.append("durations must hold exactly %s, positive integers" % ", ".join(DURATION_KEYS))
    for k in ("warmup_s", "t_burst_s", "burst_width_s", "burst_n"):
        if not unset(k) and not (_is_int(fi[k]) and fi[k] >= 1):
            f.append("%s must be a positive integer" % k)
    if du_ok and _is_int(fi["t_burst_s"]) and fi["t_burst_s"] >= min(du["e2"], du["dose"]):
        f.append("t_burst_s must be shorter than the e2 and dose durations")
    ds = fi["dose_sizes"]
    if not unset("dose_sizes"):
        if not (isinstance(ds, list) and ds and all(_is_int(x) and x >= 1 for x in ds) and len(set(ds)) == len(ds)):
            f.append("dose_sizes must be a non-empty list of distinct positive integers")
        else:
            if fi["burst_n"] in ds:
                f.append("dose_sizes must not contain the E2 burst size %r (it is the fifth point)" % (fi["burst_n"],))
            if reg and len(ds) != 4:
                f.append("the registered profile has 4 dose sizes")
    d7 = fi["d7"]
    if not unset("d7"):
        if not (isinstance(d7, dict) and set(d7) == set(D7_KEYS) and _is_int(d7["n_min"]) and d7["n_min"] >= 1 and _is_num(d7["hit_below"])
                and isinstance(d7["metric"], str) and d7["metric"]):
            f.append("d7 must be {n_min: positive integer, hit_below: number, metric: text}")
        elif reg and (d7["hit_below"] != 0.85 or d7["metric"] != "hit_frac_followup"):
            f.append("d7.hit_below must be 0.85 and d7.metric hit_frac_followup in the registered profile")
    for k in ("a2_limit", "cache_off_max", "n_cap_margin"):
        if not unset(k) and not (_is_num(fi[k]) and fi[k] >= 0):
            f.append("%s must be a non-negative number" % k)
    pt = fi["points"]
    if not unset("points"):
        if not (isinstance(pt, dict) and set(pt) == set(POINT_KEYS) and all(_is_num(v) for v in pt.values())):
            f.append("points must hold exactly %s, numbers" % ", ".join(POINT_KEYS))
        elif pt["round"] != 0.05:
            f.append("points.round must be 0.05")
    if not unset("rotation") and not (isinstance(fi["rotation"], str) and fi["rotation"]):
        f.append("rotation must be a text")
    # the workload files
    cf = fi["configs"]
    if unset("configs"):
        pass
    elif not isinstance(cf, dict) or not cf:
        f.append("configs must be a non-empty object {path: sha256}")
    else:
        for pth, sha in cf.items():
            if not rl._safe_relpath(pth):
                f.append("configs: %r is not a path relative to the repository top" % (pth,))
            if not (isinstance(sha, str) and rl.RE_SHA.match(sha)):
                f.append("configs: the sha256 of %s must be 64 lower-case hex digits" % pth)
        try:
            roles = config_role_paths(fi)
        except InputsError as e:
            f.extend(e.faults)
            roles = {}
        if repo is not None:
            for pth, sha in cf.items():
                p = Path(repo).joinpath(*pth.split("/"))
                if not p.is_file():
                    f.append("configs: %s does not exist under %s" % (pth, repo))
                elif sha256_path(p) != sha:
                    f.append("configs: %s has sha256 %s, the inputs say %s" % (pth, sha256_path(p), sha))
        del roles
    sp = fi["speed"]
    if sp is None:
        if reg and not unset("speed"):
            f.append("speed must name the reference and the tolerance file in the registered profile")
    else:
        ok = isinstance(sp, dict) and set(sp) == {"reference", "tolerance"}
        for k in (("reference", "tolerance") if ok else ()):
            e = sp[k]
            ok = ok and isinstance(e, dict) and set(e) == {"path", "sha256"} and rl._safe_relpath(e["path"])                 and isinstance(e["sha256"], str) and rl.RE_SHA.match(e["sha256"]) is not None
        if not ok:
            f.append("speed must be null or {reference: {path, sha256}, tolerance: {path, sha256}}")
    return f


def load_inputs(path: Any, repo: Optional[Path] = None, partial: bool = False) -> Dict[str, Any]:
    """Read and validate a freeze-inputs file; raises InputsError with every fault. ``partial``: the rule of :func:`validate_inputs` for the
    generators of C0R and S5 and for ``verify`` of a C0R list (:data:`PARTIAL_KINDS`)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            fi = json.load(fh)
    except (OSError, ValueError) as e:
        raise InputsError(["cannot read the inputs %s: %s" % (path, e)])
    faults = validate_inputs(fi, repo, partial)
    if faults:
        raise InputsError(faults)
    return fi


# ------------------------------------------------------------------------------------------------ the header blocks
def header(fi: Dict[str, Any], kind: str, pin: Optional[str] = None) -> Dict[str, Any]:
    """The blocks every list of the cell shares, as the keyword arguments of ``runlist_gen.build_list``: pin, cell, env, allow, after,
    sample_s, last_date and start_gate. ``kind`` "registered" takes the registered allowances and the start gate of ``fi['speed']``; "c0r"
    takes the C0R allowances and NO start gate (the reference is built from these jobs). cell, env, after and sample_s are the same bytes
    in both. ``pin`` overrides the inputs' pin (the shakedowns)."""
    if kind not in ("registered", "c0r"):
        raise ValueError("kind must be registered or c0r, got %r" % (kind,))
    h = fi["header"]
    sg = None
    if kind == "registered" and fi["speed"] is not None:
        sp = fi["speed"]
        sg = {"reference": sp["reference"]["path"], "reference_sha256": sp["reference"]["sha256"], "tolerance": sp["tolerance"]["path"],
              "tolerance_sha256": sp["tolerance"]["sha256"]}
    return {"pin": pin or h["pin"], "cell": copy.deepcopy(h["cell"]), "env": dict(h["env"]),
            "allow": dict(h["allow"] if kind == "registered" else h["allow_c0r"]), "after": copy.deepcopy(h["after"]),
            "sample_s": h["sample_s"], "last_date": fi["last_date"], "start_gate": sg}


def list_id_for(fi: Dict[str, Any], kind: str) -> str:
    base = LIST_IDS[kind]
    return base.replace("cellb_", "cellb_rh_", 1) if fi["profile"] == "rehearsal" else base


# ------------------------------------------------------------------------------------------------ word builders (design A.5)
def cap_words(mult: str, duration_s: int, salt: int, calib_ref: str) -> List[str]:
    """The words of an E0b run, in the order mode_cap (slurm/common.sh lines 399-401) hands them to run_gen after the salt: the rate
    multiple, ``arrivals.lambda_ref="<calib_ref>:lambda_miss_turns_based"`` (the reference is a path, so the list is frozen as bytes and the
    record arrives in the wave-2 tree), and the duration. ``mult`` is the text of the multiple (``%.2f``)."""
    return [gen.salt_word(salt), "arrivals.rate_mult=%s" % mult, 'arrivals.lambda_ref="%s:lambda_miss_turns_based"' % calib_ref,
            "run.duration_s=%d" % duration_s]


def _session(fi: Dict[str, Any], role: str, run_id: str, seed: int, duration_s: int, words: List[str], cache: str, arm: Optional[str]) -> Dict[str, Any]:
    return {"run_id": run_id, "load": "session", "config": config_role_paths(fi)[role], "name": RUN_NAMES[role], "seed": seed,
            "duration_s": duration_s, "set": words, "cache": cache, "arm": arm}


def _plain(run_id: str, load: str, duration_s: int, seed: int = 0) -> Dict[str, Any]:
    return {"run_id": run_id, "load": load, "seed": seed, "duration_s": duration_s, "cache": "on", "arm": None}


def _job(allow: Dict[str, Any], runs: List[Dict[str, Any]], node_group: Optional[str] = None, exclude_nodes: Sequence[str] = ()) -> Dict[str, Any]:
    _, tl = time_limit(allow, [r["duration_s"] for r in runs])
    return {"time_limit": tl, "node_group": node_group, "exclude_nodes": sorted(set(exclude_nodes)), "runs": runs}


def _build(repo: Path, fi: Optional[Dict[str, Any]], hdr: Dict[str, Any], list_id: str, stage: str, jobs: Dict[str, Dict[str, Any]],
           fill: Optional[Dict[str, Any]] = None) -> bytes:
    kw = dict(hdr)
    start_gate = kw.pop("start_gate")
    return gen.build_list(list_id=list_id, stage=stage, jobs=jobs, repo=repo, fmt=2, start_gate=start_gate, fill=fill, **kw)


# ------------------------------------------------------------------------------------------------ the frozen lists
def c0r(fi: Dict[str, Any], repo: Path) -> bytes:
    """cellb_c0r (design A.3): c0r_01..c0r_10, each a synthetic run of 600 s and a run with no load (the even jobs in the reverse order), and
    c0r_L1, c0r_L2, a synthetic run of 2,700 s and a run with no load. node_group cellb-c0r, no start gate."""
    hdr = header(fi, "c0r")
    allow = hdr["allow"]
    jobs: Dict[str, Dict[str, Any]] = {}
    for i in range(1, 11):
        jn = "c0r_%02d" % i
        runs = [_plain(jn + "_syn", "synthetic", C0R_SHORT_S, C0R_SEED), _plain(jn + "_none", "none", 0)]
        jobs[jn] = _job(allow, runs[::-1] if i % 2 == 0 else runs, C0R_NODE_GROUP)
    for jn in ("c0r_L1", "c0r_L2"):
        jobs[jn] = _job(allow, [_plain(jn + "_syn", "synthetic", C0R_LONG_S, C0R_SEED), _plain(jn + "_none", "none", 0)], C0R_NODE_GROUP)
    return _build(repo, fi, hdr, list_id_for(fi, "c0r"), "c0r", jobs)


def e0a(fi: Dict[str, Any], repo: Path) -> bytes:
    """cellb_e0a: one job per seed, one run each: cache off, closed population 32, ``durations.e0a`` s; node_group cellb-e0a."""
    hdr = header(fi, "registered")
    d = fi["durations"]["e0a"]
    jobs = {}
    for k in fi["seeds_e0a"]:
        run = _session(fi, "e0_miss", "e0a_s%d" % k, k, d, gen.closed_words(E0A_N, d, fi["salt"]), "off", None)
        jobs["e0a_s%d" % k] = _job(hdr["allow"], [run], E0A_NODE_GROUP)
    return _build(repo, fi, hdr, list_id_for(fi, "e0a"), "e0a", jobs)


def stagec(fi: Dict[str, Any], repo: Path) -> bytes:
    """cellb_stagec: the grid in ``stagec_jobs`` jobs by cellb_rules.stagec_layout (job j, ``sc_j<j>``, holds indices j, j+jobs, ... rotated
    left by j; run ids ``sc_n<n>``); cache on, closed population n, ``durations.stagec`` s, seed ``seed_stagec``. After them the EXTRA jobs of the
    peak window (round-3 point 2b, ``stagec_peak``): job ``sc_x<k>`` holds one run at every population of the window, with the k-th seed of
    ``stagec_peak.seeds``, by cellb_rules.stagec_extra_layout; run id ``sc_n<n>_s<seed>``, the same words as the grid run of that population."""
    hdr = header(fi, "registered")
    d = fi["durations"]["stagec"]
    jobs = {}
    for j, ns in enumerate(rules.stagec_layout(fi["stagec_grid"], fi["stagec_jobs"])):
        runs = [_session(fi, "c_closed", "sc_n%d" % n, fi["seed_stagec"], d, gen.closed_words(n, d, fi["salt"]), "on", None) for n in ns]
        jobs["sc_j%d" % j] = _job(hdr["allow"], runs)
    pk = fi["stagec_peak"]
    for k, (seed, ns) in enumerate(rules.stagec_extra_layout(pk["populations"], pk["seeds"]), 1):
        runs = [_session(fi, "c_closed", "sc_n%d_s%d" % (n, seed), seed, d, gen.closed_words(n, d, fi["salt"]), "on", None) for n in ns]
        jobs["sc_x%d" % k] = _job(hdr["allow"], runs)
    return _build(repo, fi, hdr, list_id_for(fi, "stagec"), "stagec", jobs)


def e0b(fi: Dict[str, Any], repo: Path) -> bytes:
    """cellb_e0b: one job per multiple, one open run from empty, ``durations.e0b`` s, seed ``seed_e0b``; the rate reference is the PATH of the
    E0a record (:data:`CALIB_PATH`), so a job whose tree lacks it is refused by ``set_paths_exist``."""
    hdr = header(fi, "registered")
    d = fi["durations"]["e0b"]
    jobs = {}
    for m in fi["e0b_mults"]:
        run = _session(fi, "e0_cap", "e0b_m%s" % ptext(m), fi["seed_e0b"], d, cap_words(rate_text(m), d, fi["salt"], CALIB_PATH), "on", None)
        jobs["e0b_m%s" % ptext(m)] = _job(hdr["allow"], [run])
    return _build(repo, fi, hdr, list_id_for(fi, "e0b"), "e0b", jobs)


# ------------------------------------------------------------------------------------------------ the lists of the later fills
def fill_block(repo: Path, list_id: str, kind: str, inputs: Sequence[str]) -> Dict[str, Any]:
    """The header ``fill``: the sha256 of the tree's cellb_rules.py, every input (path -> sha256) and a fill_id that is a function of both, so
    that a different input gives a different id."""
    rp = repo / RULES_REL
    if not rp.is_file():
        raise InputsError(["%s does not exist under %s" % (RULES_REL, repo)])
    ins = {}
    for rel in inputs:
        p = repo.joinpath(*rel.split("/"))
        if not p.is_file():
            raise InputsError(["the input %s does not exist under %s" % (rel, repo)])
        ins[rel] = sha256_path(p)
    rs = sha256_path(rp)
    fid = "%s-%s" % (kind, sha256_bytes(canonical_json({"rules_sha256": rs, "inputs": ins, "list_id": list_id}).encode("utf-8"))[:16])
    return {"rules_sha256": rs, "inputs": ins, "fill_id": fid}


def _paths(paths: Optional[Dict[str, str]]) -> Dict[str, str]:
    p = dict(RECORDS)
    p["freeze_inputs"] = FREEZE_INPUTS
    p.update(paths or {})
    return p


def _selection(repo: Path, rel: str) -> Dict[str, Any]:
    sel = _read_json(repo, rel, "the selection")
    if not isinstance(sel, dict) or sel.get("format") != rules.SELECTION_FORMAT:
        raise InputsError(["%s is not a %s file" % (rel, rules.SELECTION_FORMAT)])
    code = (sel.get("outcome") or {}).get("code")
    if code != rules.OUTCOME_E2:
        raise InputsError(["%s has outcome %r: no E2 list and no dose list is made" % (rel, code)])
    return sel


def _calibration(repo: Path, rel: str, sel: Dict[str, Any]) -> Tuple[float, float]:
    cal = _read_json(repo, rel, "the E0a record")
    f = []
    lam = cal.get("lambda_miss_turns_based") if isinstance(cal, dict) else None
    unc = cal.get("all_miss_uncached_tokens_per_s") if isinstance(cal, dict) else None
    for k, v in (("lambda_miss_turns_based", lam), ("all_miss_uncached_tokens_per_s", unc)):
        if not (_is_num(v) and v > 0):
            f.append("%s: %s must be a positive number, got %r" % (rel, k, v))
    if not f and float(lam) != float(sel["lambda_ref"]):
        f.append("the selection's lambda_ref %r differs from %s's %r" % (sel["lambda_ref"], rel, lam))
    if f:
        raise InputsError(f)
    return float(lam), float(unc)


def _stagec_record(repo: Path, rel: str, kind: str) -> Dict[str, Any]:
    """The Stage C record at ``rel`` for a list of ``kind`` ("e2", "dose" or "d7"), with the content rules of round 4 (the PC side's finding V1):
    the keys the job side reads are ``d7.fires`` and ``d7.already_run`` (both booleans; a record without them is refused with the key named) and,
    for the D7 list, ``n_cap``. A record at the plain path (:data:`STAGEC_RECORD`) is the one BEFORE D7: ``d7.already_run`` must be false; an E2
    or dose list built from it is refused when ``d7.fires`` is true (the record of record is then the one at :data:`STAGEC_RECORD_D7`), and the D7
    list is refused when it is not true. A record at the ``_d7`` path is the one after D7: ``d7.already_run`` must be true, and only an E2 or a
    dose list reads it. Any other path is refused, in both profiles, with both fixed paths named."""
    if rel not in (STAGEC_RECORD, STAGEC_RECORD_D7):      # in both profiles: a list built from a third path could never be accepted by verify
        raise InputsError(["the Stage C record is read at one of two fixed paths only, %s (before D7) or %s (after D7; the D7 list reads the plain path only), not %s"
                           % (STAGEC_RECORD, STAGEC_RECORD_D7, rel)])
    rec = _read_json(repo, rel, "the Stage C record")
    d7b = rec.get("d7") if isinstance(rec, dict) else None
    f = []
    for k in ("fires", "already_run"):
        if not (isinstance(d7b, dict) and isinstance(d7b.get(k), bool)):
            f.append("%s: d7.%s must be true or false (the Stage C record's d7 block), got %r" % (rel, k, d7b.get(k) if isinstance(d7b, dict) else d7b))
    if f:
        raise InputsError(f)
    after = rel == STAGEC_RECORD_D7
    if kind == "d7" and rel != STAGEC_RECORD:
        raise InputsError(["the D7 list reads the Stage C record at %s only, not %s (the record after D7 is at %s)" % (STAGEC_RECORD, rel, STAGEC_RECORD_D7)])
    if after and not d7b["already_run"]:
        raise InputsError(["%s has d7.already_run false: the record after D7 says true" % rel])
    if not after and d7b["already_run"]:
        raise InputsError(["%s has d7.already_run true: a record at this path is the one before D7 (the record after D7 is at %s)" % (rel, STAGEC_RECORD_D7)])
    if kind == "d7" and d7b["fires"] is not True:
        raise InputsError(["%s has d7.fires %r: no D7 list is made unless D7 fires" % (rel, d7b["fires"])])
    if kind in ("e2", "dose") and not after and d7b["fires"]:
        raise InputsError(["D7 fired: the record of record is %s (this list names %s)" % (STAGEC_RECORD_D7, rel)])
    return rec


def _registration(repo: Path, rel: str) -> Tuple[str, str]:
    if not RE_REGISTRATION.match(rel):
        raise InputsError(["the registration %r must be configs/agentload_prereg_cellb_<YYYYMMDD>.yaml" % (rel,)])
    p = repo.joinpath(*rel.split("/"))
    if not p.is_file():
        raise InputsError(["the registration %s does not exist under %s" % (rel, repo)])
    return rel, sha256_path(p)


def _e2_style_words(fi: Dict[str, Any], arm: str, mult: float, lam: float, unc: float, reg: Tuple[str, str], *, duration_s: int,
                    n_cap: Optional[int] = None, burst_n: Optional[int] = None) -> List[str]:
    """E2 words (design A.5). The registered profile never passes the burst width (the registered file holds it) and passes the burst size
    only for a dose run; the rehearsal profile, whose files are the plain parent configs, passes both so that a short burst fits a short run."""
    rehearsal = fi["profile"] == "rehearsal"
    return gen.e2_words(arm, rate_text(mult), duration_s=duration_s, t_burst_s=fi["t_burst_s"], salt=fi["salt"], lambda_ref=lam,
                        uncached_tokens_ref=unc, prereg_sha256=reg[1], prereg_file=reg[0], n_cap=n_cap,
                        burst_n=burst_n if burst_n is not None else (fi["burst_n"] if rehearsal else None),
                        burst_width_s=fi["burst_width_s"] if rehearsal else None)


def e2(fi: Dict[str, Any], repo: Path, registration: str, paths: Optional[Dict[str, str]] = None) -> bytes:
    """cellb_e2_f2: one job per (rate, seed) with the three arms in the rotated order of cellb_rules.e2_arm_order (design A.3), each arm a
    run of ``durations.e2`` s with the words of design A.5. Reads the selection (its points and n_cap), the E0a record (the two references,
    as numbers) and names the registration. Refused when the selection's outcome is not an E2."""
    p = _paths(paths)
    sel = _selection(repo, p["selection"])
    lam, unc = _calibration(repo, p["e0a_calibration"], sel)
    _stagec_record(repo, p["stagec_record"], "e2")
    reg = _registration(repo, registration)
    n_cap = (sel.get("drain") or {}).get("n_cap")
    if not _is_int(n_cap):
        raise InputsError(["the selection has no integer n_cap"])
    hdr = header(fi, "registered")
    d = fi["durations"]["e2"]
    jobs = {}
    for pt in sel["points_named"]:
        name, mult = pt["name"], pt["mult"]
        ridx = 0 if name == "m1" else 1
        for s in fi["seeds_e2"]:
            runs = [_session(fi, "e2_burst", "e2_m%s_s%d_%s" % (ptext(mult), s, arm), s, d,
                             _e2_style_words(fi, arm, mult, lam, unc, reg, duration_s=d, n_cap=n_cap if arm == "capped" else None), "on", arm)
                    for arm in rules.e2_arm_order(s, ridx)]
            jobs["e2_m%s_s%d" % (ptext(mult), s)] = _job(hdr["allow"], runs)
    lid = list_id_for(fi, "e2")
    ins = [p["freeze_inputs"], p["e0a_calibration"], p["stagec_record"], p["e0b_record"], p["selection"], reg[0]]
    return _build(repo, fi, hdr, lid, "e2", jobs, fill_block(repo, lid, "e2", ins))


def dose(fi: Dict[str, Any], repo: Path, registration: str, paths: Optional[Dict[str, str]] = None) -> bytes:
    """cellb_dose_f2: one job per size of ``dose_sizes``, one BURST run at the rate m1 of the selection (the E2 words plus the burst size
    ``arrivals.burst.n=<size>``), seed ``dose_seed``, ``durations.dose`` s. Refused when the selection has no m1 among its points (the rate
    of the dose probe is m1: design E.6)."""
    p = _paths(paths)
    sel = _selection(repo, p["selection"])
    lam, unc = _calibration(repo, p["e0a_calibration"], sel)
    _stagec_record(repo, p["stagec_record"], "dose")
    reg = _registration(repo, registration)
    m1 = [x["mult"] for x in sel["points_named"] if x["name"] == "m1"]
    if not m1:
        raise InputsError(["the selection has no point m1: the dose probe has no rate (design E.6)"])
    if sel.get("dose_sizes") is not None and sorted(sel["dose_sizes"]) != sorted(fi["dose_sizes"]):
        raise InputsError(["the selection's dose sizes %r differ from the inputs' %r" % (sel["dose_sizes"], fi["dose_sizes"])])
    hdr = header(fi, "registered")
    d = fi["durations"]["dose"]
    jobs = {}
    for size in fi["dose_sizes"]:
        run = _session(fi, "e2_burst", "dose_b%d" % size, fi["dose_seed"], d,
                       _e2_style_words(fi, "burst", m1[0], lam, unc, reg, duration_s=d, burst_n=size), "on", "burst")
        jobs["dose_b%d" % size] = _job(hdr["allow"], [run])
    lid = list_id_for(fi, "dose")
    ins = [p["freeze_inputs"], p["e0a_calibration"], p["stagec_record"], p["e0b_record"], p["selection"], reg[0]]
    return _build(repo, fi, hdr, lid, "dose", jobs, fill_block(repo, lid, "dose", ins))


def d7_cells(fi: Dict[str, Any], n_cap: int) -> List[List[Tuple[int, int]]]:
    """The cells (n, seed) of the D7 runs in at most two jobs (design E.3): n_cap and its one or two neighbours in the sorted grid; at each
    population the two lowest seeds Stage C did not run there ("the two lowest seeds not yet run there"): seed_stagec+1 and +2 at a population
    outside ``stagec_peak.populations`` (Stage C ran only seed_stagec there), seed_stagec+3 and +4 at a population inside it (Stage C ran
    seed_stagec+1 and +2 there as well). The cell of population index a and seed index b (the first or the second seed of THAT population)
    goes to job (a + b) mod 2, so each job holds both seed indices and every n appears in both jobs; inside a job the cells ascend, rotated
    left by the job's index."""
    g = sorted(fi["stagec_grid"])
    if n_cap not in g:
        raise InputsError(["n_cap %r is not in the grid %r" % (n_cap, g)])
    i = g.index(n_cap)
    ns = g[max(0, i - 1):i + 2]
    jobs: List[List[Tuple[int, int]]] = [[], []]
    for a, n in enumerate(ns):
        base = fi["seed_stagec"] + (3 if n in fi["stagec_peak"]["populations"] else 1)
        for b, s in enumerate((base, base + 1)):
            jobs[(a + b) % 2].append((n, s))
    out = []
    for j, cells in enumerate(jobs):
        cells = sorted(cells)
        k = j % len(cells) if cells else 0
        out.append(cells[k:] + cells[:k])
    return [c for c in out if c]


def stagec_cells(fi: Dict[str, Any]) -> List[Tuple[int, int]]:
    """Every (n, seed) cell of the Stage C list: the grid at ``seed_stagec`` and the peak window at the seeds of ``stagec_peak``."""
    pk = fi["stagec_peak"]
    return [(n, fi["seed_stagec"]) for n in fi["stagec_grid"]] + [(n, s) for s in pk["seeds"] for n in pk["populations"]]


def _assert_d7_disjoint(fi: Dict[str, Any], layout: Sequence[Sequence[Tuple[int, int]]]) -> None:
    """D7 repeats nothing Stage C ran: no (n, seed) cell of the D7 list equals one of the Stage C list (so no run id does either: the ids
    sc_n<n>[_s<seed>] and d7_n<n>_s<seed> are made from the cell and differ in their prefix), and D7 holds no cell twice."""
    done = set(stagec_cells(fi))
    cells = [c for job in layout for c in job]
    dup = sorted(set(cells) & done)
    if dup or len(set(cells)) != len(cells):
        raise InputsError(["a D7 run would repeat a cell (n, seed) that Stage C ran or that D7 holds twice: %s" % (dup or cells)])


def d7(fi: Dict[str, Any], repo: Path, paths: Optional[Dict[str, str]] = None) -> bytes:
    """cellb_d7_f1 (only if D7 fires, design E.3): extra Stage C runs at n_cap (read from the Stage C record's key ``n_cap``) and its
    neighbours, at each the two lowest seeds Stage C did not run there (seed_stagec+1 and +2 outside ``stagec_peak.populations``, +3 and +4
    inside it), ``durations.stagec`` s, cache on, closed words, at most 3 runs per job (see d7_cells). No run id or (n, seed) cell of the
    D7 list may equal one of the Stage C list (asserted: :func:`_assert_d7_disjoint`). The record is read at the plain path only and must say
    ``d7.fires`` true and ``d7.already_run`` false (:func:`_stagec_record`)."""
    p = _paths(paths)
    rec = _stagec_record(repo, p["stagec_record"], "d7")
    n_cap = rec.get("n_cap") if isinstance(rec, dict) else None
    if not _is_int(n_cap):
        raise InputsError(["%s has no integer n_cap" % p["stagec_record"]])
    hdr = header(fi, "registered")
    d = fi["durations"]["stagec"]
    jobs = {}
    layout = d7_cells(fi, n_cap)
    _assert_d7_disjoint(fi, layout)
    for j, cells in enumerate(layout):
        runs = [_session(fi, "c_closed", "d7_n%d_s%d" % (n, s), s, d, gen.closed_words(n, d, fi["salt"]), "on", None) for n, s in cells]
        jobs["d7_j%d" % j] = _job(hdr["allow"], runs)
    lid = list_id_for(fi, "d7")
    return _build(repo, fi, hdr, lid, "d7", jobs, fill_block(repo, lid, "d7", [p["freeze_inputs"], p["stagec_record"]]))


# ------------------------------------------------------------------------------------------------ resubmission and repeat
def _todo(repo: Path, spec_rel: str) -> Dict[str, Any]:
    if not RE_SPEC.match(spec_rel):
        raise InputsError(["the spec %r must be runlists/<name>.spec.json" % (spec_rel,)])
    sp = _read_json(repo, spec_rel, "the spec")
    f: List[str] = []
    if not isinstance(sp, dict) or set(sp) != {"format", "kind", "k", "source_list", "jobs"}:
        raise InputsError(["%s must hold exactly format, kind, k, source_list, jobs" % spec_rel])
    if sp["format"] != TODO_FORMAT:
        f.append("format must be %r" % TODO_FORMAT)
    if sp["kind"] not in ("resubmit", "repeat"):
        f.append("kind must be resubmit or repeat")
    if not (_is_int(sp["k"]) and sp["k"] >= 1):
        f.append("k must be a positive integer")
    if not (isinstance(sp["source_list"], str) and rl._safe_relpath(sp["source_list"]) and sp["source_list"].endswith(".jsonl")):
        f.append("source_list must be a path of a .jsonl file relative to the repository")
    if not (isinstance(sp["jobs"], list) and sp["jobs"]):
        f.append("jobs must be a non-empty list")
    else:
        for jd in sp["jobs"]:
            ok = isinstance(jd, dict) and {"name", "source_job", "runs"} <= set(jd) <= {"name", "source_job", "runs", "exclude_nodes", "node_group"}
            if not ok or not (isinstance(jd["name"], str) and rl.RE_ID.match(jd["name"])) or not isinstance(jd["source_job"], str) \
                    or not (isinstance(jd["runs"], list) and jd["runs"] and all(isinstance(x, str) for x in jd["runs"])):
                f.append("a job of the spec is not {name, source_job, runs[, exclude_nodes, node_group]}: %r" % (jd,))
        names = [jd.get("name") for jd in sp["jobs"] if isinstance(jd, dict)]
        if len(set(names)) != len(names):
            f.append("the spec names a job twice")
    if f:
        raise InputsError(f)
    return sp


def _todo_list(repo: Path, spec_rel: str) -> bytes:
    sp = _todo(repo, spec_rel)
    src_rel = sp["source_list"]
    src_path = repo.joinpath(*src_rel.split("/"))
    try:
        data = src_path.read_bytes()
    except OSError as e:
        raise InputsError(["cannot read the source list %s: %s" % (src_rel, e)])
    faults = rl.validate_text(data, str(repo))
    if faults:
        raise InputsError(["the source list %s is not valid: %s" % (src_rel, faults[0])])
    # the source list is itself a list the rules produce (a hand-written list under runlists/ cannot feed a resubmission or a repeat): it must verify
    ok, why = verify(str(src_path), repo)
    if not ok:
        raise InputsError(["the source list %s is not a list the rules reproduce (%s): a resubmission or a repeat starts only from one" % (src_rel, why)])
    sh, sruns, _ = rl.parse_list(data)
    assert sh is not None
    if rl.list_format(sh) != 2:
        raise InputsError(["the source list %s is not format /2" % src_rel])
    repeat = sp["kind"] == "repeat"
    by_job: Dict[str, List[Dict[str, Any]]] = {}
    for r in sorted(sruns, key=lambda x: x["order"]):
        by_job.setdefault(r["job"], []).append(r)
    jobs: Dict[str, Dict[str, Any]] = {}
    for jd in sp["jobs"]:
        if jd["source_job"] not in by_job:
            raise InputsError(["the source list has no job %r" % jd["source_job"]])
        mine = by_job[jd["source_job"]]
        ids = [r["run_id"] for r in mine]
        pos = []
        for rid in jd["runs"]:
            if rid not in ids:
                raise InputsError(["run %s is not a run of job %s of the source list" % (rid, jd["source_job"])])
            pos.append(ids.index(rid))
        if pos != sorted(set(pos)):
            raise InputsError(["the runs of job %s are not listed once each in the source order" % jd["name"]])
        runs = []
        for rid in jd["runs"]:
            r = mine[ids.index(rid)]
            if repeat and rid.endswith(".r1"):
                raise InputsError(["run %s is already a repeat: an .r1 attempt is never repeated" % rid])
            spec = {"run_id": rid + ".r1" if repeat else rid, "load": r["load"], "seed": r["seed"], "duration_s": r["duration_s"],
                    "cache": r["cache"], "arm": r["arm"]}
            if r["load"] == "session":
                spec.update(config=r["config"], name=r["name"], set=list(r["set"]))
            runs.append(spec)
        sjob = sh["jobs"][jd["source_job"]]
        ng = jd["node_group"] if "node_group" in jd else sjob["node_group"]
        ex = set(sjob.get("exclude_nodes") or []) | set(jd.get("exclude_nodes") or [])
        jobs[jd["name"]] = _job(sh["allow"], runs, ng, sorted(ex))
    kind = "rep" if repeat else "rs"
    lid = "cellb_%s_%d" % (kind, sp["k"])
    hdr = {"pin": sh["pin"], "cell": sh["cell"], "env": sh["env"], "allow": sh["allow"], "after": sh["after"], "sample_s": sh["sample_s"],
           "last_date": sh["last_date"], "start_gate": sh["start_gate"]}
    return _build(repo, None, hdr, lid, kind, jobs, fill_block(repo, lid, kind, [src_rel, spec_rel]))


def resubmit(repo: Path, spec: str) -> bytes:
    """cellb_rs_<k>: runs that never began, same run ids, same words, the original grouping where the spec keeps it (design A.3, B.3)."""
    if _todo(repo, spec)["kind"] != "resubmit":
        raise InputsError(["the spec %s is not a resubmit spec" % spec])
    return _todo_list(repo, spec)


def repeat(repo: Path, spec: str) -> bytes:
    """cellb_rep_<k>: the runs of the spec as <id>.r1 in one job in the source order, on other nodes (the spec's exclude_nodes)."""
    if _todo(repo, spec)["kind"] != "repeat":
        raise InputsError(["the spec %s is not a repeat spec" % spec])
    return _todo_list(repo, spec)


# ------------------------------------------------------------------------------------------------ the rehearsal profile and the shakedowns
def rehearsal_inputs(repo: Path, env: Optional[Dict[str, str]] = None, strict: bool = False) -> Dict[str, Any]:
    """The inputs of the rehearsal profile (design F step 11): the 7B on the A40 partition, pool 150,000, short durations, the existing
    workload files of the repository with their sha256, no start gate. ``strict`` False (the default) is the base of the shakedown lists S4,
    S6-overload and S7 strict, which are committed and queued: pin record, the shakedown's after-run block and allowances, so those lists keep
    their bytes. ``strict`` True is the profile of the dress rehearsal (round 4, lead decision D6): the registered path, so pin STRICT, the
    after-run block of S7 with R6 150 (:data:`REHEARSAL_STRICT_CAPS`, sum 513, ``drain_s`` 20, ``warm_s`` 30) and ``allow.after_s`` = ``allow_c0r.after_s`` = the sum
    of the caps (rule A2 of fix round 3); every other number is the same. Both variants carry ``stagec_peak``: the middle population of the
    grid with the seeds [seed_stagec + 1, seed_stagec + 2]."""
    configs = {}
    for fn in ("agentload_e0_miss.yaml", "agentload_c_closed.yaml", "agentload_e0_cap.yaml", "agentload_e2_burst.yaml"):
        rel = "configs/" + fn
        configs[rel] = sha256_path(repo / "configs" / fn)
    cell = dict(gen.SHAKEDOWN_CELL, engine_label="sglang-fcfs-r1-cellb-rehearsal")
    fi = {"format": INPUTS_FORMAT, "profile": "rehearsal", "last_date": None, "job_prefix": "cb",
          "header": {"pin": "record", "cell": cell, "env": dict(env or gen.SHAKEDOWN_ENV), "after": copy.deepcopy(gen.DEFAULT_AFTER),
                     "allow": dict(gen.SHAKEDOWN_ALLOW), "allow_c0r": dict(gen.SHAKEDOWN_ALLOW), "sample_s": 1},
          "seeds_e0a": [0, 1, 2], "seeds_e2": [0], "seed_stagec": 0, "seed_e0b": 0, "dose_seed": 0, "stagec_grid": [4, 8, 16],
          "stagec_jobs": 1, "stagec_peak": {"populations": [8], "seeds": [1, 2]}, "e0b_mults": [1.25, 1.5], "durations": {"e0a": 120, "stagec": 120, "e0b": 240, "e2": 150, "dose": 240},
          "warmup_s": 30, "t_burst_s": 60, "burst_width_s": 20, "burst_n": 10, "dose_sizes": [5, 20], "d7": {"n_min": 8, "hit_below": 0.85,
          "metric": "hit_frac_followup"}, "a2_limit": 0.05, "cache_off_max": 0.01,
          "points": {"round": 0.05, "lo": 1.1, "hi_frac": 0.9, "fit_frac": 0.8, "end_window_s": 30}, "n_cap_margin": 0.05, "salt": 1,
          "rotation": "rotate([burst, noburst, capped], (seed + rate_index) mod 3)", "engine_label": "sglang-fcfs-r1-cellb-rehearsal",
          "configs": configs, "speed": None}
    if strict:
        h = fi["header"]
        h["pin"] = "strict"
        h["after"] = dict(h["after"], drain_s=S7_DRAIN_S, warm_s=S7_WARM_S, caps_s=dict(REHEARSAL_STRICT_CAPS))
        # setup_s and start_s 600: a cold node needs that long to start the engine (2026-11-18); the non-strict profile keeps the shakedown's numbers
        h["allow"] = dict(h["allow"], after_s=sum(REHEARSAL_STRICT_CAPS.values()), setup_s=600, start_s=600)
        h["allow_c0r"] = dict(h["allow_c0r"], after_s=sum(REHEARSAL_STRICT_CAPS.values()), setup_s=600, start_s=600)
    faults = validate_inputs(fi, repo)
    if faults:
        raise InputsError(faults)
    return fi


def s4(repo: Path, exclude_nodes: Sequence[str], env: Optional[Dict[str, str]] = None) -> bytes:
    """S4, the node mechanism (design F step 5): TWO one-run A40 jobs (a run with no load) in the node_group ``sd-test``; the second job's
    ``exclude_nodes`` are the nodes the caller names (the node the first job ran on, or a node the second is forced onto to see the
    ``node_excluded`` refusal). pin record, format /2."""
    if not exclude_nodes:
        raise InputsError(["S4 needs at least one node name for the second job's exclude_nodes"])
    fi = rehearsal_inputs(repo, env)
    hdr = header(fi, "registered", pin="record")
    jobs = {"s4_a": _job(hdr["allow"], [_plain("s4_a_none", "none", 0)], "sd-test"),
            "s4_b": _job(hdr["allow"], [_plain("s4_b_none", "none", 0)], "sd-test", exclude_nodes)}
    return _build(repo, fi, hdr, "shakedown_a40_s4", "shakedown", jobs)


def s6_overload(repo: Path, env: Optional[Dict[str, str]] = None) -> bytes:
    """S6-overload (design F step 5): ONE open run of 1,200 s of the 7B on the A40 partition (pool 150,000, pin record) at a rate far above
    what the server can serve, with a burst, so that about two thousand sessions are open at the end, and the generator's own limit of 4,000
    requests in flight (run.max_inflight, which aborts the run) is not reached.

    How the rate is chosen (all numbers from the notes): the all-miss capacity of the 7B, E0a on A100, is lambda_miss = 0.0715 sessions/s
    (notes/LOG.md line 413), and the A40 is slower, so at most 0.0715 * 1200 = 86 sessions can finish in the run; a session has one request in
    flight at most (its turns are sequential, workload.mean_turns 15), so open sessions bound the in-flight requests. The reference is the
    number 1.0 sessions/s and the multiple 1.67, a Poisson rate of 1.67 sessions/s: 1.67 * 1200 = 2,004 arrivals plus the burst of 200 sessions
    at t = 300 s make about 2,204 sessions, of which at least about 2,100 are still open at the end, and even three standard deviations of
    the arrival count (about 135) stay far below 4,000. The allowances use the SUM of the caps as after_s (910 s) because an overloaded
    server may need all of them; the limit is then 01:00:00, the interactive partition's hour."""
    fi = rehearsal_inputs(repo, env)
    hdr = header(fi, "registered", pin="record")
    hdr["allow"] = dict(hdr["allow"], after_s=sum(hdr["after"]["caps_s"].values()))
    words = gen.e2_words("burst", S6_RATE_MULT, duration_s=S6_DURATION_S, t_burst_s=S6_T_BURST_S, salt=fi["salt"], lambda_ref=S6_LAMBDA_REF,
                         uncached_tokens_ref=gen.SHAKEDOWN_UNCACHED_REF, prereg_sha256="none", prereg_file="none", burst_n=S6_BURST_N,
                         burst_width_s=S6_BURST_WIDTH_S)
    run = _session(fi, "e2_burst", "s6_overload_open", 0, S6_DURATION_S, words, "on", "burst")
    data = _build(repo, fi, hdr, "shakedown_a40_s6_overload", "shakedown", {"s6": _job(hdr["allow"], [run])})
    return data


def s5(fi: Dict[str, Any], repo: Path) -> bytes:
    """S5 (design F step 6, R2_SPEC Sec. 1 item 4): the 32B on gpuA100x4 with the cell B header of ``fi`` and the allowances of a C0R job,
    pin record, the shape of a short C0R job: a synthetic run of 600 s, then a run with no load. Made from PARTIAL inputs (header blocks alone,
    :func:`validate_inputs`). The plan and the limit follow from R-TIME and the allowances (``allow_c0r.after_s`` is the sum of the caps): the
    generator prints them and no longer refuses a plan of 3,600 s or more; the lead chooses the partition. The interactive partitions take at
    most one hour, so a limit above 01:00:00 needs the batch partition (gpuA100x4)."""
    hdr = header(fi, "c0r", pin="record")
    job = _job(hdr["allow"], [_plain("s5_syn", "synthetic", C0R_SHORT_S, C0R_SEED), _plain("s5_none", "none", 0)])
    return _build(repo, fi, hdr, "shakedown_a100_s5", "shakedown", {"s5": job})


# S6-real (Stage 0 of cell B; lead decision D8 of PRE_FREEZE_LEAD_DECISIONS_2026-11-18.md)
S6_REAL_LIST_ID = "shakedown_a100_s6_real"
S6_REAL_JOB = "s6_real"                                   # the submit helper names the job cb0-shakedown-s6_real (no registered prefix cb-)
S6_REAL_DURATION_S = 1200


def s6_real(fi: Dict[str, Any], repo: Path) -> bytes:
    """S6-real (D8): the first look at the 32B under the real workload. ONE job ``s6_real``, list id ``shakedown_a100_s6_real``, stage
    ``shakedown``, pin ``record`` (the strict padding and the pin checks are shown by C0R and the rehearsal; this job shows the memory margin, the
    engine log and the after-run steps after a loaded run), no node group, the registered header (cell, env, after, allowances, ``last_date`` and
    the start gate that the registered lists carry). ONE run: closed, cache on, the largest population of ``stagec_grid``, 1,200 s, seed
    ``seed_stagec``, the words and the workload file of a Stage C run. It reads COMPLETE inputs: a null ``stagec_grid`` (partial inputs) is refused.
    The plan and the time limit follow from R-TIME and the allowances; the batch partition gpuA100x4 takes the limit."""
    for k in ("stagec_grid", "seed_stagec", "salt", "configs", "speed"):
        if fi.get(k) is None:
            raise InputsError(["S6-real needs complete inputs: %s is null" % k])
    n = max(fi["stagec_grid"])
    hdr = header(fi, "registered", pin="record")
    run = _session(fi, "c_closed", "s6_real_n%d" % n, fi["seed_stagec"], S6_REAL_DURATION_S, gen.closed_words(n, S6_REAL_DURATION_S, fi["salt"]), "on", None)
    return _build(repo, fi, hdr, S6_REAL_LIST_ID, "shakedown", {S6_REAL_JOB: _job(hdr["allow"], [run])})


# S7 strict (fix round 3, A6): the strict shakedown of the A40 partition. The after-run caps are tight so that the plan holds the padded check.
S7_LIST_ID = "shakedown_a40_s7_strict"
S7_CAPS = {"R0": 60, "R1": 25, "R2": 60, "R3": 60, "R4": 60, "R5": 90, "R6": 70, "R7": 8}      # sum 433 (the committed S7 list keeps them)
REHEARSAL_STRICT_CAPS = dict(S7_CAPS, R6=150)                                                   # sum 513: the strict rehearsal inputs (R6 150, 2026-11-18); S7 keeps R6 70
S7_DRAIN_S, S7_WARM_S = 20, 30
S7_MAX_PLAN_S = 2700                                                                            # a plan of this many seconds or more is refused


def s7_strict(repo: Path, env: Optional[Dict[str, str]] = None) -> bytes:
    """S7 strict (fix round 3, A6): ONE job ``s7`` of the rehearsal cell (the 7B on the A40 partition, pool 150,000, TP 4), pin STRICT, format /2,
    stage shakedown, two runs: a closed run with the cache on (``agentload_c_closed``, 16 sessions, 180 s) and a closed run with the cache OFF
    (``agentload_e0_miss``, 16 sessions, 120 s), the words the rehearsal profile builds (salt, ``arrivals.closed_n``, ``run.duration_s``). The
    ``after`` block is the shakedown's with tight caps (:data:`S7_CAPS`, sum 433), ``drain_s`` 20, ``warm_s`` 30, and ``allow.after_s`` equal to
    the sum; the other allowances are the shakedown's. It shows, on a real engine and before C0R, the strict pin rules, the constant time and both
    cache modes. The generator refuses a plan of 2,700 s or more."""
    fi = rehearsal_inputs(repo, env)
    hdr = header(fi, "registered", pin="strict")
    hdr["after"] = dict(hdr["after"], drain_s=S7_DRAIN_S, warm_s=S7_WARM_S, caps_s=dict(S7_CAPS))
    hdr["allow"] = dict(hdr["allow"], after_s=sum(S7_CAPS.values()))
    on = _session(fi, "c_closed", "s7_r1_closed_n16", 0, 180, gen.closed_words(16, 180, fi["salt"]), "on", None)
    off = _session(fi, "e0_miss", "s7_r2_miss_n16", 0, 120, gen.closed_words(16, 120, fi["salt"]), "off", None)
    job = _job(hdr["allow"], [on, off])
    planned, _ = time_limit(hdr["allow"], [180, 120])
    if planned >= S7_MAX_PLAN_S:
        raise InputsError(["S7 strict plans %d s, which is not under %d s" % (planned, S7_MAX_PLAN_S)])
    return _build(repo, fi, hdr, S7_LIST_ID, "shakedown", {"s7": job})


# ------------------------------------------------------------------------------------------------ verify
RE_SPEC = re.compile(r"^runlists/[A-Za-z0-9][A-Za-z0-9_.-]*\.spec\.json\Z")


def _role_path(inputs: Dict[str, str], role: str, kind: Optional[str] = None) -> Optional[str]:
    """The key of ``fill.inputs`` that plays a role: ONLY its fixed path (RECORDS, FREEZE_INPUTS), the registration's own pattern
    (configs/agentload_prereg_cellb_<YYYYMMDD>.yaml) or, for a spec, runlists/<name>.spec.json. A file of the same name in another folder plays
    no role (the first version matched by the file name, so a record kept under another folder was rebuilt from and verified)."""
    if role == "freeze_inputs":
        return FREEZE_INPUTS if FREEZE_INPUTS in inputs else None
    if role == "stagec_record" and kind in ("e2", "dose"):      # the record before D7 or the record after it: EXACTLY ONE of the two paths is named
        hit = [x for x in (STAGEC_RECORD, STAGEC_RECORD_D7) if x in inputs]
        if len(hit) == 2:
            raise InputsError(["fill.inputs names both %s and %s: a list of fill 2 reads exactly one Stage C record" % (STAGEC_RECORD, STAGEC_RECORD_D7)])
        return hit[0] if hit else None
    if role in RECORDS:
        return RECORDS[role] if RECORDS[role] in inputs else None
    pat = RE_REGISTRATION if role == "registration" else RE_SPEC
    hit = [p for p in inputs if pat.match(p)]
    return hit[0] if len(hit) == 1 else None


def _only(ins: Dict[str, str], used: Sequence[str], stage: str) -> None:
    """Every key of fill.inputs must play a role of the rule of its stage: a list whose header names an input that no rule reads is refused."""
    extra = sorted(set(ins) - set(used))
    if extra:
        raise InputsError(["fill.inputs of a %s list names %s, which the rule of that stage does not read (the inputs are %s)" % (
            stage, ", ".join(extra), ", ".join(sorted(used)))])


def rebuild(hdr: Dict[str, Any], repo: Path, inputs_path: Optional[str] = None) -> bytes:
    """The bytes the rules give for the list whose header is ``hdr``: its stage names the builder, its ``fill.inputs`` (or, for a frozen list,
    the default path of the freeze inputs) name the inputs, which are read from ``repo``. Raises InputsError when an input is missing or
    differs from the sha256 the header names."""
    stage = hdr.get("stage")
    if stage not in KINDS:
        raise InputsError(["no rule rebuilds a list of stage %r" % (stage,)])
    fill = hdr.get("fill")
    if stage in FROZEN_KINDS:
        if fill is not None:
            raise InputsError(["a list of stage %s has no fill block, this one has one" % stage])
        fi = load_inputs(repo / (inputs_path or FREEZE_INPUTS), repo, partial=stage in PARTIAL_KINDS)      # a C0R list: the partial rule (A4)
        return {"c0r": c0r, "e0a": e0a, "stagec": stagec, "e0b": e0b}[stage](fi, repo)
    if not isinstance(fill, dict) or not isinstance(fill.get("inputs"), dict):
        raise InputsError(["a list of stage %s needs a fill block" % stage])
    ins = fill["inputs"]
    for rel, sha in ins.items():
        p = repo.joinpath(*rel.split("/")) if rl._safe_relpath(rel) else None
        if p is None or not p.is_file():
            raise InputsError(["the input %s does not exist under %s" % (rel, repo)])
        if sha256_path(p) != sha:
            raise InputsError(["the input %s has sha256 %s, the list names %s" % (rel, sha256_path(p), sha)])
    if stage in ("rs", "rep"):
        spec = _role_path(ins, "spec")
        if spec is None:
            raise InputsError(["fill.inputs names no spec file (runlists/<name>.spec.json)"])
        if len(ins) != 2:
            raise InputsError(["fill.inputs of a %s list is the source list and the spec, not %d files" % (stage, len(ins))])
        return (resubmit if stage == "rs" else repeat)(repo, spec)
    fpath = _role_path(ins, "freeze_inputs")
    if fpath is None:
        raise InputsError(["fill.inputs names no freeze_inputs.json"])
    fi = load_inputs(repo / fpath, repo)
    paths = {"freeze_inputs": fpath}
    if stage == "d7":
        sr = _role_path(ins, "stagec_record", "d7")             # the D7 list accepts only the plain path
        if sr is None:
            raise InputsError(["fill.inputs names no stagec_record.json"])
        _only(ins, [fpath, sr], stage)
        return d7(fi, repo, dict(paths, stagec_record=sr))

    for role in ("e0a_calibration", "stagec_record", "e0b_record", "selection"):
        pth = _role_path(ins, role, stage)
        if pth is None:
            raise InputsError(["fill.inputs names no %s" % RECORDS[role].rsplit("/", 1)[-1]])
        paths[role] = pth
    reg = _role_path(ins, "registration")
    if reg is None:
        raise InputsError(["fill.inputs names no registration (configs/agentload_prereg_cellb_<YYYYMMDD>.yaml)"])
    _only(ins, [paths[r] for r in ("freeze_inputs", "e0a_calibration", "stagec_record", "e0b_record", "selection")] + [reg], stage)
    return (e2 if stage == "e2" else dose)(fi, repo, reg, paths)


def first_difference(a: bytes, b: bytes) -> str:
    la, lb = a.decode("utf-8", "replace").split("\n"), b.decode("utf-8", "replace").split("\n")
    for i in range(max(len(la), len(lb))):
        x = la[i] if i < len(la) else None
        y = lb[i] if i < len(lb) else None
        if x != y:
            if i == 0:
                try:
                    ja, jb = json.loads(x or "{}"), json.loads(y or "{}")
                    keys = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
                    return "line 1 (the header) differs in %s" % ", ".join(keys)
                except ValueError:
                    pass
            return "line %d differs" % (i + 1)
    return "the files differ"


def verify(list_path: str, repo: Path, inputs_path: Optional[str] = None) -> Tuple[bool, str]:
    """(True, 'reproduced ...') when the list is byte for byte the rules' output from the tree's own inputs, else (False, reason)."""
    try:
        data = Path(list_path).read_bytes()
    except OSError as e:
        return False, "cannot read the list: %s" % e
    hdr, _, faults = rl.parse_list(data)
    if hdr is None or faults:
        return False, "the list does not parse: %s" % (faults[0] if faults else "no header")
    if rl.list_format(hdr) != 2:
        return False, "only format delta_run_list/2 lists have a rule"
    try:
        built = rebuild(hdr, repo, inputs_path)
    except InputsError as e:
        return False, "cannot rebuild: %s" % e.faults[0]
    except (ValueError, KeyError, TypeError) as e:
        return False, "cannot rebuild: %s: %s" % (type(e).__name__, e)
    if built != data:
        return False, "the list is not the rules' output: %s" % first_difference(built, data)
    return True, "reproduced list_id=%s stage=%s sha256=%s" % (hdr["list_id"], hdr["stage"], sha256_bytes(data))


# ------------------------------------------------------------------------------------------------ command line
def _emit(data: bytes, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        fh.write(data)
    hdr, _, _ = rl.parse_list(data)
    assert hdr is not None
    print("%s list_id=%s sha256=%s jobs=%d" % (out, hdr["list_id"], sha256_bytes(data), len(hdr["jobs"])))
    for jn, jd in hdr["jobs"].items():
        print("  job %s runs=%d planned_s=%d time_limit=%s" % (jn, len(jd["runs"]), jd["planned_s"], jd["time_limit"]))


def _default_out(repo: Path, data: bytes) -> Path:
    hdr, _, _ = rl.parse_list(data)
    assert hdr is not None
    return repo / "runlists" / (hdr["list_id"] + ".jsonl")


def _common(p: argparse.ArgumentParser, inputs: bool = True) -> None:
    p.add_argument("--repo", default=str(TOP), help="the repository top (default: the tree this file is in)")
    if inputs:
        p.add_argument("--inputs", default=None, help="the freeze inputs, relative to --repo (default %s)" % FREEZE_INPUTS)
    p.add_argument("--out", default=None, help="where to write the list (default runlists/<list_id>.jsonl of --repo)")


def _records_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--registration", required=True, help="configs/agentload_prereg_cellb_<YYYYMMDD>.yaml, relative to --repo")
    for role in FILL_ROLES:
        rel = RECORDS[role]
        h = "default %s" % rel
        if role == "stagec_record":
            h += "; after D7 has run, name %s instead" % STAGEC_RECORD_D7
        p.add_argument("--" + role.replace("_", "-"), default=rel, help=h)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="cellb_lists.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("verify", help="the list is the rules' output (exit 0) or not (exit 1); a C0R list is verified against partial inputs too")
    p.add_argument("list", metavar="LIST")
    p.add_argument("--repo", default=str(TOP))
    p.add_argument("--inputs", default=None, help="frozen lists only: the freeze inputs relative to --repo (default %s)" % FREEZE_INPUTS)
    for kind in ("c0r", "e0a", "stagec", "e0b"):
        _common(sub.add_parser(kind, help="write the list cellb_%s" % kind, description=INPUTS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter))
    for kind in ("e2", "dose"):
        q = sub.add_parser(kind, help="write the list of fill 2: %s" % kind, description=INPUTS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
        _common(q)
        _records_args(q)
    q = sub.add_parser("d7", help="write the D7 list (reads the Stage C record at the plain path, which must say d7.fires true and d7.already_run false)", description=INPUTS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(q)
    q.add_argument("--stagec-record", default=STAGEC_RECORD, help="default %s (the only path the D7 list reads)" % STAGEC_RECORD)
    for kind in ("resubmit", "repeat"):
        q = sub.add_parser(kind, help="write cellb_%s_<k>" % ("rs" if kind == "resubmit" else "rep"), description=TODO_HELP,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        _common(q, inputs=False)
        q.add_argument("--spec", required=True, help="the spec file relative to --repo")
    q = sub.add_parser("s4", help="shakedown S4: two one-run A40 jobs in one node group")
    _common(q, inputs=False)
    q.add_argument("--exclude-node", action="append", required=True, help="a node the second job must refuse (repeatable)")
    q.add_argument("--env-dir", default=None)
    q = sub.add_parser("s5", help="shakedown S5: the 32B, the cell B header, a synthetic run and a run with no load (partial inputs: header blocks alone)",
                       description=INPUTS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(q)
    q = sub.add_parser("s6-real", help="shakedown S6-real: the 32B, one closed cache-on run of 1,200 s at the largest Stage C population, pin record (complete inputs)",
                       description=INPUTS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(q)
    q = sub.add_parser("s7-strict", help="shakedown S7 strict: the 7B on the A40 partition, pin strict, a closed run with the cache on and one with it off")
    _common(q, inputs=False)
    q.add_argument("--env-dir", required=True, help="a folder with pip_freeze_sglang.txt, pip_freeze_swapp.txt, hf_snapshot.txt (the real A40 job's)")
    q = sub.add_parser("s6-overload", help="shakedown S6-overload: one open run at an overload rate, A40")
    _common(q, inputs=False)
    q.add_argument("--env-dir", default=None)
    q = sub.add_parser("rehearsal-inputs", help="write the inputs file of the rehearsal profile (pin strict, the caps of S7: the registered path)",
                       description="Writes the freeze inputs of the dress rehearsal: pin STRICT, the after-run caps of S7 with R6 150 (sum 513) and allow.after_s equal to that sum, so that every stage list the generators write from them is a strict list (padded, held to the pin rules); every other number is the rehearsal profile's.")
    q.add_argument("--repo", default=str(TOP))
    q.add_argument("--out", required=True)
    q.add_argument("--env-dir", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "verify":
            ok, msg = verify(a.list, Path(a.repo), a.inputs)
            print(msg)
            return 0 if ok else 1
        repo = Path(a.repo)
        env = gen.shakedown_env(Path(a.env_dir)) if getattr(a, "env_dir", None) else None
        if a.cmd == "rehearsal-inputs":
            fi = rehearsal_inputs(repo, env, strict=True)
            with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(fi, sort_keys=True, indent=1) + "\n")
            print(a.out)
            return 0
        fi = None
        if hasattr(a, "inputs"):
            fi = load_inputs(repo / (a.inputs or FREEZE_INPUTS), repo, partial=a.cmd in PARTIAL_KINDS)
        if a.cmd in ("c0r", "e0a", "stagec", "e0b"):
            data = {"c0r": c0r, "e0a": e0a, "stagec": stagec, "e0b": e0b}[a.cmd](fi, repo)
        elif a.cmd in ("e2", "dose"):
            paths = dict({role: _rel(repo, getattr(a, role)) for role in FILL_ROLES}, freeze_inputs=_rel(repo, a.inputs or FREEZE_INPUTS))
            data = (e2 if a.cmd == "e2" else dose)(fi, repo, _rel(repo, a.registration), paths)
        elif a.cmd == "d7":
            data = d7(fi, repo, {"stagec_record": _rel(repo, a.stagec_record), "freeze_inputs": _rel(repo, a.inputs or FREEZE_INPUTS)})
        elif a.cmd == "resubmit":
            data = resubmit(repo, _rel(repo, a.spec))
        elif a.cmd == "repeat":
            data = repeat(repo, _rel(repo, a.spec))
        elif a.cmd == "s4":
            data = s4(repo, a.exclude_node, env)
        elif a.cmd == "s5":
            data = s5(fi, repo)
        elif a.cmd == "s6-real":
            data = s6_real(fi, repo)
        elif a.cmd == "s7-strict":
            data = s7_strict(repo, env)
        else:
            data = s6_overload(repo, env)
        _emit(data, Path(a.out) if a.out else _default_out(repo, data))
        return 0
    except InputsError as e:
        print("refused:\n" + "\n".join(e.faults), file=sys.stderr)
        return 1
    except ValueError as e:
        print("refused: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
