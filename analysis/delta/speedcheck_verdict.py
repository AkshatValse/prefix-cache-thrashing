#!/usr/bin/env python3
"""The speed-check verdict: compares speed-check files with a reference and a tolerance. Nothing else is ever read.

Plan decision 7: the repeat decision is made by a script that reads only the speed-check files, frozen before any outcome
file is opened. This script enforces that in code: every path it opens must have a base name of the form
``speedcheck_G_<...>.json`` or ``speedcheck_P_<...>.json`` (reference files: ``speedcheck_reference_<...>.json``) and a
``format`` field of ``speedcheck_G/1``, ``speedcheck_P/1`` or ``speedcheck_reference/1``. With ``--dir`` it lists the directory
and opens only the names that match; it never opens another file of a run directory, and a path argument that does not
match is refused with exit status 2 before it is opened.

The reference is NOT measured yet (C0 has not run). This tool takes the tolerance as an argument and applies nothing of
its own. Commands:
  make-reference --out speedcheck_reference_<id>.json [--note TEXT] FILES...   from Part G files (start and end, never warm) and Part P files
  verdict --reference REF --tolerance 0.03 [--expect-gpus N] [--dir D | FILES...] [--out speedcheck_verdict_<id>.json]
Exit status: 0 no flag, 1 at least one flag or a check that could not be evaluated, 2 refused or unreadable input.

Cell B (round R2a, design COORD/icml-2027/R2_DESIGN_2026-11-16.md D.1 to D.4 and D.7). The commands above are unchanged and keep judging the
files of the bring-up job C0. Three more commands, on references of format ``speedcheck_reference/2`` and tolerance files of format
``speedcheck_tolerance/1``:
  make-reference-cellb --out speedcheck_reference_<id>.json --tolerance-out speedcheck_tolerance_<id>.json [--note T] FILES...
        the reference of the run-list path from C0R files: G files of class ``start`` (when start) and ``after`` (when after_<run id>) per
        GPU name, P files pooled over the after-run probes (run arc); per metric and class the tolerance of R-TOL (below).
  gate --reference REF --tolerance-file TOL FILE
        the job's start gate (D.4): judges ONE G start file. Prints one word and exits 0 for ok (a pass) or gate_off (every metric was
        dropped), exits 2 for flagged, missing or erroneous. The details go to standard error. Standard library only.
  jobs --reference REF --tolerance-file TOL --wave W --out-dir D [--utc STAMP] --job FOLDER LIST JOBNAME BEGAN [--job ...]
        the verdict of D.7 (``cellb_speed_verdict/1``), the JOB as the unit, written to D/SPEEDCHECK_VERDICT_<W>_<UTC>.json. BEGAN is
        the comma-separated run ids of the job that began (the caller takes them from the classification), or '-'.
The four metrics (D.1): G iterations per second, G mean power draw and G mean SM clock per GPU (flag if the ratio is below 1 - tol), and P
median seconds per prompt (flag if above 1 + tol). R-TOL: tol = max(0.03, 2 x the largest |x / median - 1| over every observation of the
reference of that metric and class); a metric whose tol is above 0.04 is unusable and dropped; no observation is removed by hand. The
arithmetic is exact (fractions of the decimal text of each number), so a deviation of exactly 2 % gives tol 0.04, which is usable. Cell B
commands open ONLY speed-check files (speedcheck_G_*.json, speedcheck_P_*.json, speedcheck_reference_*.json, speedcheck_tolerance_*.json)
and run-list files (*.jsonl), by exact name: they never list a job folder.
Part G is judged per GPU on iterations per second against the reference of that GPU model (flag if the ratio is below
1 - tolerance); Part P on the median seconds per prompt against the reference of its run id (flag if above 1 + tolerance). A file whose burn or
probe parameters differ from the reference's is not comparable and is flagged, never compared. A check that
cannot be evaluated (a missing GPU, a file with errors, no reference for the model) counts as a flag.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import statistics
import sys
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

NAME_RE = re.compile(r"^speedcheck_(G|P)_[A-Za-z0-9._-]+\.json$")
REF_RE = re.compile(r"^speedcheck_reference_[A-Za-z0-9._-]+\.json$")
OUT_RE = re.compile(r"^speedcheck_verdict_[A-Za-z0-9._-]+\.json$")
FORMATS = {"G": "speedcheck_G/1", "P": "speedcheck_P/1"}


class Refused(Exception):
    pass


def load(path: str, kind: Optional[str]) -> Dict[str, Any]:
    """Open one speed-check file (kind G, P or ref) after checking its name, and check its format field."""
    base = os.path.basename(path)
    if kind == "ref":
        if not REF_RE.match(base):
            raise Refused("refused: %s is not a speed-check reference file (name must be speedcheck_reference_<id>.json)" % path)
    elif not NAME_RE.match(base):
        raise Refused("refused: %s is not a speed-check file (name must be speedcheck_G_<..>.json or speedcheck_P_<..>.json)" % path)
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    want = "speedcheck_reference/1" if kind == "ref" else FORMATS[base[len("speedcheck_")]]
    if not isinstance(doc, dict) or doc.get("format") != want:
        raise Refused("refused: %s has format %r, expected %r" % (path, doc.get("format") if isinstance(doc, dict) else None, want))
    return doc


G_PARAM_KEYS = ("op", "size", "warmup_s", "duration_s", "sync_every")       # what the burn does; not what it records
P_PARAM_KEYS = ("n", "tokens", "seed", "max_tokens", "warmup_n")
G_WHEN_OK = ("start", "end")      # the warm file of C0 (no warm-up, a long and thermally settled run) is never a reference or a judged file


def _params(doc: Dict[str, Any], keys: Sequence[str]) -> Dict[str, Any]:
    p = doc.get("params") or {}
    return {k: p.get(k) for k in keys}


def make_reference(files: List[str], out: str, note: str) -> Dict[str, Any]:
    """From Part G files of C0 (start and end of each job) and, if given, Part P files: per GPU model the median iterations
    per second over every GPU of the G files, the largest relative deviation of one GPU from that median and the number of
    GPUs; per run id of the P files the median of their median seconds per prompt. The burn parameters (size, warm-up,
    duration, sync interval) are stored, and the tool REFUSES inputs whose parameters differ from one another, a G file whose
    'when' is not start or end (the warm file), and a file that recorded errors. No tolerance is chosen here."""
    per: Dict[str, List[float]] = {}
    pmeds: Dict[str, List[float]] = {}
    pparams: Dict[str, Dict[str, Any]] = {}
    gparams: Optional[Dict[str, Any]] = None
    srcs = []
    for p in files:
        base = os.path.basename(p)
        kind = "G" if base.startswith("speedcheck_G_") else "P"
        doc = load(p, kind)
        srcs.append(base)
        if doc.get("errors"):
            raise Refused("refused: %s recorded errors and cannot enter a reference: %s" % (p, "; ".join(map(str, doc["errors"]))[:200]))
        if kind == "G":
            if doc.get("when") not in G_WHEN_OK:
                raise Refused("refused: %s has when=%r; only start and end files enter a reference (the warm file differs in its warm-up and duration)"
                              % (p, doc.get("when")))
            cur = _params(doc, G_PARAM_KEYS)
            if gparams is not None and cur != gparams:
                raise Refused("refused: %s has burn parameters %s, the files before it have %s" % (p, cur, gparams))
            gparams = cur
            for g in doc.get("gpus", []):
                if "iters_per_s" in g:
                    per.setdefault(str(g.get("name", "?")), []).append(float(g["iters_per_s"]))
        else:
            run = str(doc.get("run"))
            cur = _params(doc, P_PARAM_KEYS)
            if run in pparams and cur != pparams[run]:
                raise Refused("refused: %s has probe parameters %s, the earlier files of run %s have %s" % (p, cur, run, pparams[run]))
            pparams[run] = cur
            if doc.get("median_s") is None:
                raise Refused("refused: %s has no median time" % p)
            pmeds.setdefault(run, []).append(float(doc["median_s"]))
    ref: Dict[str, Any] = {"format": "speedcheck_reference/1", "sources": srcs, "note": note, "G_params": gparams, "G": {}, "P": {}}
    for name, v in per.items():
        med = statistics.median(v)
        ref["G"][name] = {"iters_per_s": med, "n_gpus": len(v), "max_rel_dev": max(abs(x / med - 1) for x in v),
                          "min": min(v), "max": max(v)}
    for run, v in pmeds.items():
        ref["P"][run] = {"median_s": statistics.median(v), "n_files": len(v), "params": pparams[run], "min": min(v), "max": max(v)}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(ref, f, indent=1)
    return ref


def judge(ref: Dict[str, Any], tol: float, g_docs: List[Dict[str, Any]], p_docs: List[Dict[str, Any]],
          expect: Optional[int], names: Dict[int, str]) -> Dict[str, Any]:
    flags: List[str] = []
    rows: List[Dict[str, Any]] = []
    for d in g_docs:
        tag = "G_%s" % d.get("when")
        if d.get("when") not in G_WHEN_OK:
            flags.append("%s: when=%r is not judged (only start and end)" % (tag, d.get("when")))
            continue
        if ref.get("G_params") is None or _params(d, G_PARAM_KEYS) != ref.get("G_params"):
            flags.append("%s: the burn parameters %s differ from the reference's %s: not comparable" % (tag, _params(d, G_PARAM_KEYS), ref.get("G_params")))
            continue
        if d.get("errors"):
            flags.append("%s: the check recorded errors: %s" % (tag, "; ".join(d["errors"])[:200]))
        gp = d.get("gpus", [])
        if expect is not None and len(gp) != expect:
            flags.append("%s: %d GPUs measured, %d expected" % (tag, len(gp), expect))
        for g in gp:
            name = str(g.get("name", "?"))
            r = ref.get("G", {}).get(name)
            if "iters_per_s" not in g or r is None:
                flags.append("%s GPU %s: cannot be evaluated (%s)" % (tag, g.get("smi_id"), "no result" if "iters_per_s" not in g else "no reference for " + name))
                continue
            ratio = g["iters_per_s"] / r["iters_per_s"]
            slow = ratio < 1 - tol
            rows.append({"part": "G", "when": d.get("when"), "gpu": g.get("smi_id"), "name": name, "ratio": ratio, "flag": slow})
            if slow:
                flags.append("%s GPU %s: %.4f of the reference (limit %.4f)" % (tag, g.get("smi_id"), ratio, 1 - tol))
    for d in p_docs:
        tag = "P_%s_%s" % (d.get("run"), d.get("when"))
        m = d.get("median_s")
        r = ref.get("P", {}).get(str(d.get("run")))
        if d.get("errors") or m is None:
            flags.append("%s: the probe recorded errors or no time" % tag)
        elif r is None:
            flags.append("%s: no reference for run id %s" % (tag, d.get("run")))
        elif _params(d, P_PARAM_KEYS) != r.get("params"):
            flags.append("%s: the probe parameters %s differ from the reference's %s: not comparable" % (tag, _params(d, P_PARAM_KEYS), r.get("params")))
        else:
            ratio = m / r["median_s"]
            rows.append({"part": "P", "when": d.get("when"), "run": d.get("run"), "ratio": ratio, "flag": ratio > 1 + tol})
            if ratio > 1 + tol:
                flags.append("%s: %.4f of the reference time (limit %.4f)" % (tag, ratio, 1 + tol))
    if not g_docs and not p_docs:
        flags.append("no speed-check file was given: a check that cannot run counts as a flag")
    return {"format": "speedcheck_verdict/1", "tolerance": tol, "flags": flags, "rows": rows, "flagged": bool(flags)}


# ================================================================================================ cell B (round R2a)
TOL_RE = re.compile(r"^speedcheck_tolerance_[A-Za-z0-9._-]+\.json\Z")
VERDICT_OUT_RE = re.compile(r"^SPEEDCHECK_VERDICT_[A-Za-z0-9._-]+_[0-9]{8}T[0-9]{6}Z\.json\Z")
RE_WAVE = re.compile(r"^[A-Za-z0-9.-]{1,32}\Z")
RE_UTC = re.compile(r"^[0-9]{8}T[0-9]{6}Z\Z")
RE_RUN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
REF2_FORMAT = "speedcheck_reference/2"
TOL_FORMAT = "speedcheck_tolerance/1"
VERDICT_FORMAT = "cellb_speed_verdict/1"
TOL_FLOOR = Fraction(3, 100)              # R-TOL: tol = max(0.03, 2 x max relative deviation of the reference)
TOL_UNUSABLE_ABOVE = Fraction(4, 100)     # a metric whose tol is above 0.04 is unusable and dropped
POWER_FIELDS = ("power.draw", "power.draw.instant")       # the sampled field the job resolved (gpu_fields.py), first one present
CLOCK_FIELDS = ("clocks.sm", "clocks.current.sm")
G_METRICS = ("g_iters_per_s", "g_power_w", "g_sm_clock_mhz")
P_METRIC = "p_median_s"
CLASSES = {"g_iters_per_s": ("start", "after"), "g_power_w": ("start", "after"), "g_sm_clock_mhz": ("start", "after"), "p_median_s": ("arc",)}
METRIC_KEYS = [m + "/" + c for m in G_METRICS + (P_METRIC,) for c in CLASSES[m]]


def when_class(when: Any) -> Optional[str]:
    """The G class of a file: ``start`` for when start, ``after`` for when after_<run id>, None for anything else (warm, end, ...)."""
    if when == "start":
        return "start"
    if isinstance(when, str) and when.startswith("after_") and RE_RUN.match(when[len("after_"):]):
        return "after"
    return None


def _dec(x: Any) -> Fraction:
    """The exact value of the decimal text of a number (the shortest text that reads back as the same float)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("not a number: %r" % (x,))
    if isinstance(x, int):
        return Fraction(x)
    if x != x or abs(x) == float("inf"):
        raise ValueError("not a finite number: %r" % (x,))
    return Fraction(repr(float(x)))


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def _median_exact(vals: Sequence[float]) -> Fraction:
    v = sorted(_dec(x) for x in vals)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _short(host: Any) -> Optional[str]:
    return host.split(".", 1)[0] if isinstance(host, str) and host else None


def g_metrics_of(g: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """The three G metrics of one GPU entry of a G file: iterations per second, the mean of the sampled power field and the mean of the
    sampled SM clock field (None when the file has no such number)."""
    out: Dict[str, Optional[float]] = {"g_iters_per_s": g.get("iters_per_s") if _num(g.get("iters_per_s")) else None}
    smi = g.get("smi") if isinstance(g.get("smi"), dict) else {}
    for key, fields in (("g_power_w", POWER_FIELDS), ("g_sm_clock_mhz", CLOCK_FIELDS)):
        val = None
        for f in fields:
            st = smi.get(f)
            if isinstance(st, dict) and _num(st.get("mean")):
                val = st["mean"]
                break
        out[key] = val
    return out


def _read_checked(path: str, kind: str) -> Tuple[Dict[str, Any], str]:
    """(document, sha256 of the file's bytes) of a reference (ref2), a tolerance file (tol) or a speed-check file (G or P), after the name
    and the format field are checked. Raises Refused for a wrong name or format, OSError or ValueError for an unreadable file."""
    base = os.path.basename(path)
    if kind == "ref2":
        ok, want = REF_RE.match(base), REF2_FORMAT
    elif kind == "tol":
        ok, want = TOL_RE.match(base), TOL_FORMAT
    else:
        ok, want = NAME_RE.match(base) and base.startswith("speedcheck_%s_" % kind), FORMATS[kind]
    if not ok:
        raise Refused("refused: %s is not a speed-check %s file by its name" % (path, {"ref2": "reference", "tol": "tolerance"}.get(kind, kind)))
    with open(path, "rb") as f:
        raw = f.read()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict) or doc.get("format") != want:
        raise Refused("refused: %s has format %r, expected %r" % (path, doc.get("format") if isinstance(doc, dict) else None, want))
    return doc, hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------------------------------------ the reference and R-TOL
def build_reference_v2(files: List[str], note: str = "") -> Dict[str, Any]:
    """The reference of the run-list path from the speed-check files of C0R (no tolerance is chosen here, see :func:`build_tolerance`).
    G files: when start (class start) or after_<run id> (class after, the readings after saturated and after idle runs pooled); per class,
    GPU name and metric the median over every observation. P files: run arc (the after-run probes), pooled, one median. The burn parameters
    of every G file must be equal, the probe parameters of every P file must be equal, every G file must hold the same number of GPUs, and a
    file that recorded errors, or another kind of file (warm, end), is REFUSED. Per metric and class the document holds the median per GPU
    name and the largest relative deviation of any observation from its median (the input of R-TOL); a metric that is not present in every
    observation of its class is marked absent and is unusable."""
    obs: Dict[str, Dict[str, List[float]]] = {}       # metric/class -> name -> values
    missing: Dict[str, bool] = {}
    gparams: Optional[Dict[str, Any]] = None
    pparams: Optional[Dict[str, Any]] = None
    n_gpus: Optional[int] = None
    srcs = []
    for p in files:
        base = os.path.basename(p)
        kind = "G" if base.startswith("speedcheck_G_") else "P"
        doc, _ = _read_checked(p, kind)
        srcs.append(base)
        if doc.get("errors"):
            raise Refused("refused: %s recorded errors and cannot enter a reference: %s" % (p, "; ".join(map(str, doc["errors"]))[:200]))
        if kind == "G":
            cls = when_class(doc.get("when"))
            if cls is None:
                raise Refused("refused: %s has when=%r; only start and after_<run id> files enter the reference" % (p, doc.get("when")))
            cur = _params(doc, G_PARAM_KEYS)
            if gparams is not None and cur != gparams:
                raise Refused("refused: %s has burn parameters %s, the files before it have %s" % (p, cur, gparams))
            gparams = cur
            gp = doc.get("gpus")
            if not isinstance(gp, list) or not gp:
                raise Refused("refused: %s holds no GPU" % p)
            if n_gpus is not None and len(gp) != n_gpus:
                raise Refused("refused: %s holds %d GPUs, the files before it hold %d" % (p, len(gp), n_gpus))
            n_gpus = len(gp)
            for g in gp:
                name = str(g.get("name", "?"))
                for m, v in g_metrics_of(g).items():
                    key = m + "/" + cls
                    if v is None:
                        missing[key] = True
                    else:
                        obs.setdefault(key, {}).setdefault(name, []).append(float(v))
        else:
            if doc.get("run") != "arc":
                raise Refused("refused: %s has run=%r; only the after-run probes (run arc) enter the reference" % (p, doc.get("run")))
            cur = _params(doc, P_PARAM_KEYS)
            if pparams is not None and cur != pparams:
                raise Refused("refused: %s has probe parameters %s, the files before it have %s" % (p, cur, pparams))
            pparams = cur
            if not _num(doc.get("median_s")):
                raise Refused("refused: %s has no median time" % p)
            obs.setdefault(P_METRIC + "/arc", {}).setdefault("arc", []).append(float(doc["median_s"]))
    metrics: Dict[str, Any] = {}
    for key in METRIC_KEYS:
        by = obs.get(key)
        if not by or missing.get(key):
            metrics[key] = {"absent": True, "by_name": {}, "n_obs": sum(len(v) for v in (by or {}).values()), "max_rel_dev": None}
            continue
        names: Dict[str, Any] = {}
        dev = Fraction(0)
        n_obs = 0
        for name in sorted(by):
            vals = by[name]
            med = float(_median_exact(vals))
            md = _dec(med)
            names[name] = {"median": med, "n": len(vals), "min": min(vals), "max": max(vals)}
            if md == 0:
                dev = max(dev, Fraction(10 ** 6))         # a zero median cannot be a reference: the deviation is unbounded, the metric unusable
            else:
                dev = max([dev] + [abs(_dec(x) / md - 1) for x in vals])
            n_obs += len(vals)
        metrics[key] = {"absent": False, "by_name": names, "n_obs": n_obs, "max_rel_dev": float(dev)}
    return {"format": REF2_FORMAT, "sources": sorted(srcs), "note": note, "G_params": gparams, "G_n_gpus": n_gpus, "P_params": pparams,
            "metrics": metrics}


def build_tolerance(ref: Dict[str, Any], reference_sha256: str) -> Dict[str, Any]:
    """R-TOL, exactly as written (design D.3): for each metric and class ``tol = max(0.03, 2 x max_rel_dev)``, where max_rel_dev is the
    largest |x / median - 1| over every observation of the reference (per GPU name for G, per file for P); a metric whose tol is above
    0.04 is unusable and dropped; no observation is removed by hand. A metric that is absent from the reference is unusable. The arithmetic
    is exact: ``max_rel_dev`` is read from its decimal text, so a deviation of 0.02 gives tol 0.04 exactly, which is usable."""
    out: Dict[str, Any] = {}
    for key in METRIC_KEYS:
        m = ref["metrics"].get(key)
        if m is None or m.get("absent") or m.get("max_rel_dev") is None:
            out[key] = {"max_rel_dev": None, "tol": None, "usable": False, "reason": "not in every observation of the reference"}
            continue
        d = _dec(m["max_rel_dev"])
        tol = max(TOL_FLOOR, 2 * d)
        usable = tol <= TOL_UNUSABLE_ABOVE
        out[key] = {"max_rel_dev": m["max_rel_dev"], "tol": float(tol), "usable": bool(usable),
                    "reason": "usable" if usable else "tol %.4f is above 0.04: dropped" % float(tol)}
    return {"format": TOL_FORMAT, "rule": "R-TOL", "reference_sha256": reference_sha256, "floor": float(TOL_FLOOR),
            "unusable_above": float(TOL_UNUSABLE_ABOVE), "metrics": out}


def _write_json(path: str, doc: Dict[str, Any], exclusive: bool = False) -> bytes:
    raw = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
    with open(path, "xb" if exclusive else "wb") as f:
        f.write(raw)
    return raw


# ------------------------------------------------------------------------------------------------ judging one reading
def usable_metrics(tol: Dict[str, Any]) -> Dict[str, float]:
    return {k: float(v["tol"]) for k, v in tol["metrics"].items() if v.get("usable") and _num(v.get("tol"))}


def judge_reading(ref: Dict[str, Any], tol: Dict[str, Any], doc: Optional[Dict[str, Any]], kind: str, cls: str,
                  expect_when: Optional[str] = None) -> Dict[str, Any]:
    """One reading against the reference. Returns {status, reasons, rows}; status is ``missing`` (doc is None), ``erroneous`` (the file
    recorded errors, has other burn or probe parameters than the reference's so that it is not comparable, another number of GPUs, another
    ``when`` than the expected one, no reference for a GPU's name, or lacks the number of a usable metric), ``flagged`` (a usable metric is
    outside its tolerance) or ``ok``. A row is {metric, gpu, name, value, reference, ratio, limit, flag}; only usable metrics are judged."""
    if doc is None:
        return {"status": "missing", "reasons": ["the reading is missing"], "rows": []}
    use = usable_metrics(tol)
    bad: List[str] = []
    rows: List[Dict[str, Any]] = []
    flags: List[str] = []
    if doc.get("errors"):
        bad.append("the check recorded errors: %s" % "; ".join(map(str, doc["errors"]))[:200])
    if expect_when is not None and doc.get("when") != expect_when:
        bad.append("when=%r, expected %r" % (doc.get("when"), expect_when))
    if kind == "G":
        if ref.get("G_params") is None or _params(doc, G_PARAM_KEYS) != ref["G_params"]:
            bad.append("the burn parameters %s differ from the reference's %s: not comparable" % (_params(doc, G_PARAM_KEYS), ref.get("G_params")))
        gp = doc.get("gpus")
        if not isinstance(gp, list):
            bad.append("no GPU list")
            gp = []
        if ref.get("G_n_gpus") is not None and len(gp) != ref["G_n_gpus"]:
            bad.append("%d GPUs measured, %s expected" % (len(gp), ref["G_n_gpus"]))
        for g in gp:
            name = str(g.get("name", "?"))
            vals = g_metrics_of(g)
            for m in G_METRICS:
                key = m + "/" + cls
                if key not in use:
                    continue
                r = ref["metrics"][key]["by_name"].get(name)
                if r is None:
                    bad.append("GPU %s %s: no reference for %s" % (g.get("smi_id"), m, name))
                elif vals[m] is None:
                    bad.append("GPU %s %s: the reading has no number" % (g.get("smi_id"), m))
                else:
                    ratio = _dec(vals[m]) / _dec(r["median"])
                    limit = 1 - _dec(use[key])
                    flag = ratio < limit
                    rows.append({"metric": m, "gpu": g.get("smi_id"), "name": name, "value": vals[m], "reference": r["median"],
                                 "ratio": float(ratio), "limit": float(limit), "flag": bool(flag)})
                    if flag:
                        flags.append("GPU %s %s: %.4f of the reference (limit %.4f)" % (g.get("smi_id"), m, float(ratio), float(limit)))
    else:
        if doc.get("run") != "arc":
            bad.append("run=%r, expected arc" % (doc.get("run"),))
        if ref.get("P_params") is None or _params(doc, P_PARAM_KEYS) != ref["P_params"]:
            bad.append("the probe parameters %s differ from the reference's %s: not comparable" % (_params(doc, P_PARAM_KEYS), ref.get("P_params")))
        key = P_METRIC + "/arc"
        if key in use:
            r = ref["metrics"][key]["by_name"].get("arc")
            if not _num(doc.get("median_s")):
                bad.append("the probe has no time")
            elif r is None:
                bad.append("no reference for the probe")
            else:
                ratio = _dec(doc["median_s"]) / _dec(r["median"])
                limit = 1 + _dec(use[key])
                flag = ratio > limit
                rows.append({"metric": P_METRIC, "gpu": None, "name": "arc", "value": doc["median_s"], "reference": r["median"],
                             "ratio": float(ratio), "limit": float(limit), "flag": bool(flag)})
                if flag:
                    flags.append("%s: %.4f of the reference time (limit %.4f)" % (P_METRIC, float(ratio), float(limit)))
    status = "erroneous" if bad else ("flagged" if flags else "ok")
    return {"status": status, "reasons": bad + flags, "rows": rows}


def _read_reading(path: str, kind: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """(doc, None), or (None, 'missing'), or (None, 'unreadable: ...'). Opens exactly this path, whose name the caller built."""
    try:
        doc, _ = _read_checked(path, kind)
        return doc, None
    except FileNotFoundError:
        return None, "missing"
    except (Refused, OSError, ValueError) as e:
        return None, "unreadable: %s" % str(e)[:200]


def _load_pair(ref_path: str, tol_path: str) -> Tuple[Dict[str, Any], Dict[str, Any], str, str]:
    ref, rsha = _read_checked(ref_path, "ref2")
    tol, tsha = _read_checked(tol_path, "tol")
    if tol.get("reference_sha256") != rsha:
        raise Refused("refused: %s was made for a reference with sha256 %s, not %s" % (tol_path, tol.get("reference_sha256"), rsha))
    if not isinstance(tol.get("metrics"), dict) or not isinstance(ref.get("metrics"), dict):
        raise Refused("refused: the reference or the tolerance file has no metrics")
    # FAIL CLOSED: the tolerance must be R-TOL applied to THIS reference, exactly. An empty, renamed or loosened file (whose reference_sha256 is
    # right) would otherwise turn the gate off, judge nothing or accept a slow reading
    if set(tol["metrics"]) != set(METRIC_KEYS) or not all(isinstance(v, dict) and isinstance(v.get("usable"), bool) for v in tol["metrics"].values()):
        raise Refused("refused: %s does not hold exactly the %d metrics of R-TOL, each with a true or false 'usable'" % (tol_path, len(METRIC_KEYS)))
    if tol != build_tolerance(ref, rsha):
        raise Refused("refused: %s is not the tolerance R-TOL gives for the reference %s (build_tolerance recomputed from the reference differs)" % (tol_path, ref_path))
    return ref, tol, rsha, tsha


# ------------------------------------------------------------------------------------------------ the start gate (D.4)
def gate(ref_path: str, tol_path: str, file_path: str) -> Tuple[str, List[str]]:
    """Judge ONE G start file. Returns (word, details): ok, gate_off (every metric was dropped by R-TOL: the gate is off), flagged, missing or
    erroneous. Only ok and gate_off pass. The file must be named speedcheck_G_start.json."""
    try:
        ref, tol, _, _ = _load_pair(ref_path, tol_path)
    except FileNotFoundError as e:
        return "erroneous", ["the reference or the tolerance file is missing: %s" % e]
    except (Refused, OSError, ValueError) as e:
        return "erroneous", [str(e)[:300]]
    if not usable_metrics(tol):
        return "gate_off", ["every metric is unusable by R-TOL: no start gate"]
    base = os.path.basename(file_path)
    if base != "speedcheck_G_start.json":
        return "erroneous", ["the file must be speedcheck_G_start.json, got %s" % base]
    doc, why = _read_reading(file_path, "G")
    if doc is None:
        return ("missing" if why == "missing" else "erroneous"), [why or "missing"]
    j = judge_reading(ref, tol, doc, "G", "start", expect_when="start")
    return j["status"], j["reasons"]


# ------------------------------------------------------------------------------------------------ the verdict of a wave (D.2, D.7)
def _job_runs_of_list(list_path: str, job: str) -> Tuple[str, List[str], str]:
    """(list_id, the job's run ids in order, sha256 of the list file). Reads the run-list file only (its first line is the header)."""
    if not list_path.endswith(".jsonl"):
        raise Refused("refused: %s is not a run-list file (.jsonl)" % list_path)
    with open(list_path, "rb") as f:
        raw = f.read()
    head = json.loads(raw.split(b"\n", 1)[0].decode("utf-8"))
    jd = (head.get("jobs") or {}).get(job) if isinstance(head, dict) else None
    if not isinstance(jd, dict) or not isinstance(jd.get("runs"), list):
        raise Refused("refused: %s has no job %r" % (list_path, job))
    return str(head.get("list_id")), [str(x) for x in jd["runs"]], hashlib.sha256(raw).hexdigest()


def judge_job(ref: Dict[str, Any], tol: Dict[str, Any], folder: str, list_path: str, job: str, began: List[str]) -> Dict[str, Any]:
    """The verdict of one JOB (R-SPEED): flagged iff any reading is flagged on a usable metric, or a reading the job should hold is missing,
    recorded errors, or has parameters that differ from the reference's. The readings the job should hold: speedcheck_G_start.json, and for
    each run that BEGAN speedcheck_P_arc_<id>.json and speedcheck_G_after_<id>.json. A job in which no run began and which left no start
    reading took no reading and is not judged. When every metric was dropped nothing is judged and no job is flagged. Opens only those
    files (exact names, never a listing of the folder) and the list. Every run that began is a flagged run of a flagged job."""
    list_id, runs, list_sha = _job_runs_of_list(list_path, job)
    for r in began:
        if r not in runs:
            raise Refused("refused: run %s is not a run of job %s of %s" % (r, job, list_path))
    if [r for r in runs if r in began] != began:
        raise Refused("refused: the runs that began in job %s are not in the job's order" % job)
    use = usable_metrics(tol)
    readings: List[Dict[str, Any]] = []
    seen: Dict[str, Optional[str]] = {"node": None, "slurm_job": None}

    def take(name: str, kind: str, cls: str, run: Optional[str], expect_when: str) -> None:
        doc, why = _read_reading(os.path.join(folder, name), kind)
        if doc is not None:
            seen["node"] = seen["node"] or _short(doc.get("host"))
            seen["slurm_job"] = seen["slurm_job"] or (str(doc["job"]) if doc.get("job") is not None else None)
        j = judge_reading(ref, tol, doc, kind, cls, expect_when=expect_when)
        if doc is None and why and why != "missing":
            j = {"status": "erroneous", "reasons": [why], "rows": []}
        readings.append({"file": name, "kind": kind, "class": cls, "run": run, "status": j["status"], "reasons": j["reasons"], "rows": j["rows"]})

    take("speedcheck_G_start.json", "G", "start", None, "start")
    for rid in began:
        take("speedcheck_P_arc_%s.json" % rid, "P", "arc", rid, rid)
        take("speedcheck_G_after_%s.json" % rid, "G", "after", rid, "after_%s" % rid)
    judged = bool(use) and (bool(began) or readings[0]["status"] != "missing")
    bad = [r for r in readings if r["status"] != "ok"]
    flagged = bool(judged and bad)
    reasons = []
    if judged:
        for r in bad:
            reasons.append("%s: %s%s" % (r["file"], r["status"], (" (" + "; ".join(r["reasons"])[:300] + ")") if r["reasons"] else ""))
    note = None
    if not use:
        note = "every metric is unusable by R-TOL: nothing is judged"
    elif not judged:
        note = "no run began and no start reading was taken: not judged"
    return {"job": job, "list_id": list_id, "list_sha256": list_sha, "slurm_job": seen["slurm_job"], "node": seen["node"],
            "began": list(began), "judged": bool(judged), "flagged": flagged, "reasons": reasons,
            "flagged_runs": list(began) if flagged else [], "note": note, "readings": readings}


def run_jobs(ref_path: str, tol_path: str, jobs: Sequence[Tuple[str, str, str, List[str]]], wave: str, out_dir: str,
             utc: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """Judge every job and write ``SPEEDCHECK_VERDICT_<wave>_<UTC>.json`` (cellb_speed_verdict/1) into ``out_dir`` (an existing file is never
    overwritten). ``jobs``: (job folder, list file, job name, run ids that began). Returns (path, document)."""
    if not RE_WAVE.match(wave):
        raise Refused("refused: the wave name must be letters, digits, '.' or '-'")
    stamp = utc or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not RE_UTC.match(stamp):
        raise Refused("refused: --utc must look like 20261201T103000Z")
    out = os.path.join(out_dir, "SPEEDCHECK_VERDICT_%s_%s.json" % (wave, stamp))
    if not VERDICT_OUT_RE.match(os.path.basename(out)):
        raise Refused("refused: %s is not a verdict file name" % out)
    ref, tol, rsha, tsha = _load_pair(ref_path, tol_path)
    use = usable_metrics(tol)
    res = [judge_job(ref, tol, f, lp, jn, b) for f, lp, jn, b in jobs]
    block = []
    for j in res:
        if j["flagged"] and j["node"]:
            block.append({"node": j["node"], "job": j["job"], "list_id": j["list_id"], "reason": j["reasons"][0] if j["reasons"] else ""})
    doc = {"format": VERDICT_FORMAT, "wave": wave, "created_utc": stamp, "reference_sha256": rsha, "tolerance_sha256": tsha,
           "metrics": {k: {"usable": k in use, "tol": tol["metrics"][k].get("tol")} for k in METRIC_KEYS if k in tol["metrics"]},
           "all_metrics_dropped": not use, "jobs": res, "blocklist_add": block}
    os.makedirs(out_dir, exist_ok=True)
    _write_json(out, doc, exclusive=True)
    return out, doc


def _cmd_make_reference_cellb(a: argparse.Namespace) -> int:
    if not REF_RE.match(os.path.basename(a.out)):
        raise Refused("refused: the reference name must be speedcheck_reference_<id>.json")
    if not TOL_RE.match(os.path.basename(a.tolerance_out)):
        raise Refused("refused: the tolerance name must be speedcheck_tolerance_<id>.json")
    ref = build_reference_v2(a.files, a.note)
    raw = _write_json(a.out, ref)
    tol = build_tolerance(ref, hashlib.sha256(raw).hexdigest())
    _write_json(a.tolerance_out, tol)
    for k in METRIC_KEYS:
        t = tol["metrics"][k]
        print("%s: %s, max deviation %s, tol %s" % (k, "usable" if t["usable"] else "DROPPED (%s)" % t["reason"],
                                                   "-" if t["max_rel_dev"] is None else "%.4f" % t["max_rel_dev"],
                                                   "-" if t["tol"] is None else "%.4f" % t["tol"]))
    return 0


def _cmd_gate(a: argparse.Namespace) -> int:
    word, details = gate(a.reference, a.tolerance_file, a.file)
    print(word)
    for d in details:
        print("detail: " + d, file=sys.stderr)
    return 0 if word in ("ok", "gate_off") else 2


def _cmd_jobs(a: argparse.Namespace) -> int:
    jobs = []
    for folder, lst, jn, began in a.job:
        jobs.append((folder, lst, jn, [] if began == "-" else began.split(",")))
    out, doc = run_jobs(a.reference, a.tolerance_file, jobs, a.wave, a.out_dir, a.utc)
    print(out)
    print("speed verdict wave=%s jobs=%d flagged=%d blocklist_add=%d" % (a.wave, len(doc["jobs"]), sum(1 for j in doc["jobs"] if j["flagged"]),
                                                                       len(doc["blocklist_add"])))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-reference")
    m.add_argument("--out", required=True)
    m.add_argument("--note", default="")
    m.add_argument("files", nargs="+")
    v = sub.add_parser("verdict")
    v.add_argument("--reference", required=True)
    v.add_argument("--tolerance", type=float, required=True)
    v.add_argument("--expect-gpus", type=int, default=None)
    v.add_argument("--dir", default=None)
    v.add_argument("--out", default=None)
    v.add_argument("files", nargs="*")
    mc = sub.add_parser("make-reference-cellb")
    mc.add_argument("--out", required=True)
    mc.add_argument("--tolerance-out", required=True)
    mc.add_argument("--note", default="")
    mc.add_argument("files", nargs="+")
    mc.set_defaults(fn=_cmd_make_reference_cellb)
    gt = sub.add_parser("gate")
    gt.add_argument("--reference", required=True)
    gt.add_argument("--tolerance-file", required=True)
    gt.add_argument("file")
    gt.set_defaults(fn=_cmd_gate)
    jb = sub.add_parser("jobs")
    jb.add_argument("--reference", required=True)
    jb.add_argument("--tolerance-file", required=True)
    jb.add_argument("--wave", required=True)
    jb.add_argument("--out-dir", required=True)
    jb.add_argument("--utc", default=None)
    jb.add_argument("--job", nargs=4, action="append", required=True, metavar=("FOLDER", "LIST", "JOBNAME", "BEGAN"))
    jb.set_defaults(fn=_cmd_jobs)
    a = ap.parse_args(argv)
    if getattr(a, "fn", None) is not None:
        try:
            return int(a.fn(a))
        except Refused as e:
            print(str(e), file=sys.stderr)
            return 2
        except (OSError, ValueError) as e:
            print("unreadable input: %s" % e, file=sys.stderr)
            return 2
    try:
        if a.cmd == "make-reference":
            if not REF_RE.match(os.path.basename(a.out)):
                raise Refused("refused: the output name must be speedcheck_reference_<id>.json")
            ref = make_reference(a.files, a.out, a.note)
            for k, r in ref["G"].items():
                print("%s: median %.3f it/s over %d GPUs, largest deviation %.4f" % (k, r["iters_per_s"], r["n_gpus"], r["max_rel_dev"]))
            for k, r in ref["P"].items():
                print("probe run %s: median %.4f s over %d file(s)" % (k, r["median_s"], r["n_files"]))
            return 0
        if a.out and not OUT_RE.match(os.path.basename(a.out)):
            raise Refused("refused: the verdict output name must be speedcheck_verdict_<id>.json (no other file may be overwritten)")
        paths = list(a.files)
        if a.dir:
            paths += [os.path.join(a.dir, n) for n in sorted(os.listdir(a.dir)) if NAME_RE.match(n)]
        ref = load(a.reference, "ref")
        g_docs, p_docs = [], []
        for p in paths:
            kind = "G" if os.path.basename(p).startswith("speedcheck_G_") else "P"
            doc = load(p, kind if NAME_RE.match(os.path.basename(p)) else None)
            (g_docs if kind == "G" else p_docs).append(doc)
        res = judge(ref, a.tolerance, g_docs, p_docs, a.expect_gpus, {})
    except Refused as e:
        print(str(e), file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print("unreadable input: %s" % e, file=sys.stderr)
        return 2
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1)
    for fl in res["flags"]:
        print("FLAG " + fl)
    print("speedcheck verdict: %s (tolerance %s, %d row(s))" % ("FLAGGED" if res["flagged"] else "no flag", a.tolerance, len(res["rows"])))
    return 1 if res["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
