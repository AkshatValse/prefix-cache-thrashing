#!/usr/bin/env python3
"""nvidia-smi field names for the Delta job path: read the driver's own list, never a hard-coded one.

The job writes the full text of ``nvidia-smi --help-query-gpu`` to a file at start. This tool

* ``resolve``: intersects a list of WANTED fields with the names that help text offers, checks the result with one trial
  query on the node (a field that the help text offers but the query refuses is dropped, so no hard-coded or misread name
  can make the sampler exit), writes the chosen fields to a file and the wanted-but-missing ones to a report;
* ``check-inventory``: reads the inventory table that the job queried with the resolved inventory fields and checks that
  every GPU of the job is present, distinct, and equal in name and memory.

NOT VERIFIED (nothing was read on a Delta node when this was written): the exact layout of the help text (this parser
takes every double-quoted name at the start of a line, and falls back to every double-quoted name in the text if that
finds fewer than five), the text of the driver's refusal of an unknown field (the trial falls back to one query per field,
which needs no message text), and which of the wanted names the driver offers. The report file says what happened.

Standard library only, written for Python 3.9 and later (the login node's python is 3.9).
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# A wanted item is ("alt", [names in order of preference]) : the first one the driver offers is used,
# or ("prefix", [prefixes in order of preference]) : every offered name under the first prefix that has any
# (the static ".supported" field is left out of the per-sample list).
SAMPLER_WANTED = [
    ("alt", ["timestamp"]),
    ("alt", ["index"]),
    ("alt", ["pci.bus_id"]),
    ("alt", ["utilization.gpu"]),
    ("alt", ["memory.used"]),
    ("alt", ["memory.free"]),
    ("alt", ["memory.reserved"]),
    ("alt", ["power.draw", "power.draw.instant"]),
    ("alt", ["enforced.power.limit", "power.limit"]),
    ("alt", ["temperature.gpu"]),
    ("alt", ["temperature.memory"]),
    ("alt", ["clocks.sm", "clocks.current.sm"]),
    ("alt", ["clocks.mem", "clocks.current.memory"]),
    ("alt", ["pstate"]),
    ("alt", ["fan.speed"]),
    ("prefix", ["clocks_event_reasons.", "clocks_throttle_reasons."]),
]

INVENTORY_WANTED = [
    ("alt", ["index"]),
    ("alt", ["name"]),
    ("alt", ["pci.bus_id"]),
    ("alt", ["serial"]),
    ("alt", ["uuid"]),
    ("alt", ["memory.total"]),
    ("alt", ["driver_version"]),
    ("alt", ["vbios_version"]),
]

WANTED = {"sampler": SAMPLER_WANTED, "inventory": INVENTORY_WANTED}

_STRICT = re.compile(r'^\s*"([a-z][a-z0-9_.]*)"(?:\s+or\s+"([a-z][a-z0-9_.]*)")*\s*$')
_NAME = re.compile(r'"([a-z][a-z0-9_.]*)"')


def parse_help(text: str) -> List[str]:
    """The field names that the help text offers, in file order, without repeats."""
    names: List[str] = []
    for line in text.splitlines():
        if _STRICT.match(line):
            names.extend(_NAME.findall(line))
    if len(set(names)) < 5:                      # layout not as assumed: take every quoted name that looks like a field
        names = [n for n in _NAME.findall(text) if "." in n or "_" in n or n in ("index", "name", "uuid", "serial", "pstate", "timestamp")]
    seen = set()
    out = []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def choose(wanted: Sequence[Tuple[str, List[str]]], offered: Sequence[str]) -> Tuple[List[str], List[str], List[str]]:
    """(chosen fields, wanted items that are missing, notes about alternatives)."""
    have = set(offered)
    chosen: List[str] = []
    missing: List[str] = []
    notes: List[str] = []
    for kind, names in wanted:
        if kind == "alt":
            hit = [n for n in names if n in have]
            if hit:
                chosen.append(hit[0])
                if hit[0] != names[0]:
                    notes.append("%s not offered, using %s" % (names[0], hit[0]))
            else:
                missing.append(" or ".join(names))
        else:
            fam = None
            for p in names:
                if any(o.startswith(p) for o in offered):
                    fam = p
                    break
            if fam is None:
                missing.append(" or ".join(p + "*" for p in names))
            else:
                got = [o for o in offered if o.startswith(fam) and not o.endswith(".supported")]
                chosen.extend(got)
                notes.append("%d fields under %s" % (len(got), fam))
    return chosen, missing, notes


def _query(smi: str, fields: Sequence[str], timeout: float = 60.0) -> Tuple[int, str]:
    try:
        r = subprocess.run([smi, "--query-gpu=" + ",".join(fields), "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:      # no such program, or no answer in time
        return 127, "%s: %s" % (type(e).__name__, e)
    return r.returncode, (r.stdout + r.stderr)


def prune(smi: str, fields: List[str], log: List[str]) -> List[str]:
    """Keep the fields that a real query accepts. One trial for all; if it fails, one trial per field."""
    if not fields:
        return []
    rc, out = _query(smi, fields)
    if rc == 0:
        log.append("trial query of %d fields: ok" % len(fields))
        return list(fields)
    log.append("trial query of %d fields failed (rc %d): %s" % (len(fields), rc, out.strip().splitlines()[0][:200] if out.strip() else "no output"))
    keep = []
    for f in fields:
        rc1, out1 = _query(smi, [f])
        if rc1 == 0:
            keep.append(f)
        else:
            log.append("field %s refused by the driver: %s" % (f, out1.strip().splitlines()[0][:200] if out1.strip() else "no output"))
    return keep


def resolve(set_name: str, help_text: str, smi: str) -> Tuple[List[str], List[str]]:
    """The chosen fields and the report lines."""
    wanted = WANTED[set_name]
    offered = parse_help(help_text)
    report = ["field set: %s" % set_name, "help text names parsed: %d" % len(offered)]
    if not offered:
        report.append("the help text is empty or has no field names: every wanted name is tried with a real query instead")
        cand: List[str] = []
        for kind, names in wanted:
            if kind == "alt":
                for n in names:
                    rc, _ = _query(smi, [n])
                    if rc == 0:
                        cand.append(n)
                        break
                else:
                    report.append("missing (no help text; refused or no nvidia-smi): " + " or ".join(names))
            else:
                report.append("missing (cannot enumerate without the help text): " + " or ".join(p + "*" for p in names))
        return cand, report
    chosen, missing, notes = choose(wanted, offered)
    for n in notes:
        report.append("note: " + n)
    for m in missing:
        report.append("missing (not offered by this driver): " + m)
    final = prune(smi, chosen, report)
    for f in chosen:
        if f not in final:
            report.append("dropped after the trial: " + f)
    report.append("chosen: " + ",".join(final))
    return final, report


def _col(header: List[str], field: str) -> Optional[int]:
    for i, h in enumerate(header):
        if h.strip().lower().startswith(field.lower()):
            return i
    return None


def check_inventory(text: str, expect_n: Optional[int], ref: Optional[str]) -> Tuple[bool, List[str], str]:
    """(ok, lines for the report, hardware string 'name, memory xN' or '')."""
    rows = [r for r in csv.reader(io.StringIO(text), skipinitialspace=True) if r]
    lines: List[str] = []
    if len(rows) < 2:
        return False, ["inventory table has no GPU rows"], ""
    header, body = rows[0], rows[1:]
    ok = True
    n = len(body)
    lines.append("GPUs listed: %d (expected %s)" % (n, expect_n if expect_n is not None else "not given"))
    if expect_n is not None and n != expect_n:
        ok = False
        lines.append("FAIL: %d GPUs listed, %d expected for this partition" % (n, expect_n))
    ci, cn, cm = _col(header, "index"), _col(header, "name"), _col(header, "memory.total")
    if cn is None or cm is None:
        return False, lines + ["FAIL: the inventory has no name or memory.total column (header: %s)" % ",".join(header)], ""
    names = [r[cn].strip() for r in body]
    mems = [r[cm].strip() for r in body]
    for k, label in ((cn, "name"), (cm, "memory.total")):
        vals = sorted({r[k].strip() for r in body})
        if len(vals) != 1:
            ok = False
            per = ", ".join("GPU %s: %s" % (r[ci].strip() if ci is not None else i, r[k].strip()) for i, r in enumerate(body))
            lines.append("FAIL: the GPUs differ in %s: %s" % (label, per))
    for field in ("uuid", "pci.bus_id", "serial"):
        c = _col(header, field)
        if c is None:
            lines.append("note: no %s column in the inventory" % field)
            continue
        vals = [r[c].strip() for r in body]
        real = [v for v in vals if v and not v.startswith("[N/A]") and v.upper() != "N/A"]
        if field != "serial" and len(set(real)) != len(vals):
            ok = False
            lines.append("FAIL: %s values are missing or repeated: %s" % (field, ",".join(vals)))
        elif field == "serial" and not real:
            lines.append("note: serial is N/A on every GPU")
    hw = "%s, %s x%d" % (names[0], mems[0], n)
    if ref:
        import fnmatch
        if not fnmatch.fnmatchcase("%s, %s" % (names[0], mems[0]), ref):
            ok = False
            lines.append("FAIL: hardware '%s, %s' does not match DELTA_HW_REF '%s'" % (names[0], mems[0], ref))
        else:
            lines.append("hardware matches DELTA_HW_REF '%s'" % ref)
    lines.append("hardware string: " + hw)
    return ok, lines, hw


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve")
    r.add_argument("--set", required=True, choices=sorted(WANTED))
    r.add_argument("--help-file", required=True)
    r.add_argument("--smi", default="nvidia-smi")
    r.add_argument("--out-fields", required=True)
    r.add_argument("--report", required=True)
    c = sub.add_parser("check-inventory")
    c.add_argument("--file", required=True)
    c.add_argument("--expect-n", type=int, default=None)
    c.add_argument("--ref", default="")
    c.add_argument("--out", required=True)
    c.add_argument("--hw-out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "resolve":
        try:
            text = open(a.help_file, encoding="utf-8", errors="replace").read()
        except OSError as e:
            text = ""
            print("cannot read %s: %s" % (a.help_file, e), file=sys.stderr)
        fields, report = resolve(a.set, text, a.smi)
        with open(a.out_fields, "w", encoding="utf-8", newline="\n") as f:
            f.write(",".join(fields) + "\n")
        with open(a.report, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(report) + "\n")
        print("\n".join(report), file=sys.stderr)
        return 0 if fields else 1
    try:
        text = open(a.file, encoding="utf-8", errors="replace").read()
    except OSError as e:
        print("FATAL: cannot read the inventory %s: %s" % (a.file, e), file=sys.stderr)
        return 1
    ok, lines, hw = check_inventory(text, a.expect_n, a.ref or None)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.hw_out, "w", encoding="utf-8", newline="\n") as f:
        f.write(hw + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
