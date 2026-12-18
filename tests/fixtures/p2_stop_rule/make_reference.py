"""Reference decisions of the Freeze A stop rule, taken from the simulator-side reference ``analysis/icml_p2/e1_final.py::event``.

Why this file exists. FREEZE_A.md Sec. 7.2 (lines 1178-1181) defines the stop rule: "A run ends at the first bin boundary at which
the event is confirmed, the current run of low bins has length at least two, and at least 600 sessions are in the system." The
event is that of Sec. 7.1 (lines 1157-1174), whose reference implementation is ``e1_final.event`` (line 1173). Its ``t_stop`` is
the bin edge at which the rule ends a run. The harness branch (icml/p2-harness) does not hold ``analysis/icml_p2``, so the client
cannot be compared with ``e1_final`` directly. This script is run ONCE in a checkout that holds Freeze A (the p2-ab work tree at
f4b4266 or a later commit with the same e1_final.py) and writes, for every bin table below, the table and ``e1_final.event``'s
result to a JSON file in this directory. ``tests/test_agentload_stop_rule_reference.py`` replays every table through the client's
decision function and compares.

It writes only the file named by ``--out`` (and nothing in the checkout it reads: run it with PYTHONDONTWRITEBYTECODE=1 so that no
``__pycache__`` is written there either). How it was run (Git Bash, from the checkout that holds Freeze A):

    cd <p2-ab> && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src;." <python> \\
        <p2-harness>/tests/fixtures/p2_stop_rule/make_reference.py --out <p2-harness>/tests/fixtures/p2_stop_rule/e1_final_event_reference.json

The bin tables:

* ``stored``: every run of the simulator's stored open runs that ``e1_final.stage_power`` reads (``results/icml_p2/engine_design/
  raw/e1_final_runs.json``, 2,860 runs, and ``e1_final_hw_runs.json``, 1,000 runs), on the completion clock (``fc``, ``hc``,
  ``insys``: the bins that ``stage_power`` gives ``event`` for the primary, e1_final.py line 381). For each run the result is
  given for the whole table and for its first 12 and 14 bins (7,200 s and 8,400 s, the analysed horizon and the horizon cap of
  Sec. 7.9), so that stage-4-like run lengths are covered as well.
* ``branch``: hand-made tables, one or more for every branch of ``event``: low, neutral and high bins; a bin with one follow-up
  fewer than the minimum; the hit fraction at the threshold and just above it; the event's backlog condition (99 and 100) and
  the stop's (599 and 600); a stop at the end of a neutral bin; a stop on the last edge of the table; an event without a stop;
  a recovery after the event and a stop later; no low bin at all.
* ``enumerated``: every string of up to 6 bins over (high, low, neutral) with four backlog profiles (always 50; always 700;
  a step from 50 to 700 halfway; a ramp 0, 120, 240, ...).
* ``random``: 3,000 random tables (seed 20261113): 2 to 16 bins, follow-ups 0 to 12, hits drawn so that both states occur, the
  backlog a random walk around 100 and 600.

JSON has no infinity: an infinite time of ``event`` is written as null.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis.icml_p2 import e1_final as F


def _t(x):
    return None if not math.isfinite(x) else float(x)


def result(fu, hit, insys):
    e = F.event(list(map(int, fu)), list(map(int, hit)), list(map(int, insys)))
    return {"t_ev": _t(e["t_ev"]), "t_conf": _t(e["t_conf"]), "t_stop": _t(e["t_stop"]), "recovered": bool(e["recovered"]),
            "t_trail": _t(e["t_trail"]), "any_low": bool(e["any_low"])}


def case(kind, name, fu, hit, insys, prefixes=()):
    c = {"kind": kind, "name": name, "fu": list(map(int, fu)), "hit": list(map(int, hit)), "insys": list(map(int, insys)),
         "result": result(fu, hit, insys)}
    if prefixes:
        c["prefix_results"] = {str(n): result(fu[:n], hit[:n], insys[:n]) for n in prefixes if n < len(fu)}
    return c


# bins as letters: h high (20 follow-ups, 18 hits), l low (20, 0), n neutral (2, 0), z neutral with no follow-up, f one follow-up
# fewer than MINFU (4, 0), g exactly MINFU and low (5, 0), t at the threshold (20, 4: 0.20, low), u just above it (20, 5: 0.25)
LET = {"h": (20, 18), "l": (20, 0), "n": (2, 0), "z": (0, 0), "f": (F.MINFU - 1, 0), "g": (F.MINFU, 0), "t": (20, 4), "u": (20, 5)}


def letters(spec, insys, name):
    fu = [LET[c][0] for c in spec]
    hit = [LET[c][1] for c in spec]
    if isinstance(insys, int):
        insys = [insys] * len(spec)
    assert len(insys) == len(spec), name
    return case("branch", name, fu, hit, insys)


def branch_cases():
    B, S = F.B_EV, F.B_STOP
    out = [
        letters("hhllllll", [20, 20, 150, 250, 350, 450, 650, 750], "e1_final test 1: event 1200, stop 4200"),
        letters("hhlhhhhh", 20, "e1_final test 2: one low bin that recovers"),
        letters("hllhllhh", [20, 30, 40, 30, 120, 180, 60, 20], "e1_final test 3: first pair without backlog, later event, recovery"),
        letters("hlnlll", [20, 90, 130, 200, 300, 400], "e1_final test 4: a neutral bin neither breaks nor confirms"),
        letters("hhll", 700, "low pair, backlog above both thresholds: stop at the pair's second bin"),
        letters("hlnl", 700, "neutral bin between two low bins: stop at the second low bin"),
        letters("hlnnnl", 700, "three neutral bins between two low bins"),
        letters("hlzlh", 700, "a bin with no follow-up between two low bins"),
        letters("hlfl", 700, "a bin with MINFU - 1 follow-ups is neutral"),
        letters("hgg", 700, "bins with exactly MINFU follow-ups are low"),
        letters("htt", 700, "hit fraction at the threshold is low"),
        letters("huuu", 700, "hit fraction just above the threshold is high: no event"),
        letters("hll", [700, 700, B - 1], "event backlog one below B_EV: no event"),
        letters("hll", [700, 700, B], "event backlog at B_EV: event"),
        letters("hllll", [0, 0, B, S - 1, S], "stop backlog one below B_STOP, then at it"),
        letters("hlll", [0, 0, B, S - 1], "event without a stop: backlog below B_STOP to the end"),
        letters("hlln", [0, 0, B, S], "stop at the end of a neutral bin"),
        letters("hllnn", [0, 0, B, B, S], "stop at the end of the second neutral bin"),
        letters("hllnl", [0, 0, B, S, S], "stop at the end of a neutral bin, not at the later low bin"),
        letters("hllhll", [0, 0, B, S, S, S], "a high bin after the event resets the run: stop two low bins later"),
        letters("hllhln", [0, 0, B, S, S, S], "after a reset one low bin is not enough, a neutral bin does not add"),
        letters("hllhlnl", [0, 0, B, S, S, S, S], "after a reset: low, neutral, low"),
        letters("hll", [0, 0, S], "stop on the last edge of the table"),
        letters("hhhh", 1000, "no low bin"),
        letters("nnnn", 1000, "only neutral bins"),
        letters("l", 1000, "a single low bin"),
        letters("ll", 1000, "two low bins from the start"),
        letters("lnnn", 1000, "a low bin followed only by neutral bins"),
        letters("lll", [50, 50, 1000], "first pair below B_EV, second pair above both"),
        letters("lln", [50, 50, 1000], "pair below B_EV, then a neutral bin with a large backlog: no event"),
        letters("lhll", [1000, 1000, 50, 1000], "recovery before any event; the event's second bin needs the backlog"),
        letters("hlhlhlhl", 1000, "alternating: never two low bins in a row"),
        letters("hlnhl", 1000, "low, neutral, high: the neutral bin does not confirm"),
        letters("hllllhllll", [0, 0, 150, 300, 400, 500, 550, 580, 590, 650], "event, recovery, a second episode, stop"),
    ]
    return out


def enumerated_cases():
    out = []
    for n in range(1, 7):
        for spec in itertools.product("hln", repeat=n):
            spec = "".join(spec)
            for pname, prof in (("50", [50] * n), ("700", [700] * n),
                                ("step", [50 if k < n // 2 else 700 for k in range(n)]),
                                ("ramp", [120 * k for k in range(n)])):
                c = letters(spec, prof, f"{spec}/{pname}")
                c["kind"] = "enumerated"
                out.append(c)
    return out


def random_cases(n=3000, seed=20261113):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        nb = int(rng.integers(2, 17))
        fu = rng.integers(0, 13, size=nb)
        # a mixture so that low, high and neutral bins all occur: per bin a hit probability of 0, 0.15, 0.5 or 0.9
        q = rng.choice([0.0, 0.15, 0.5, 0.9], size=nb, p=[0.4, 0.2, 0.2, 0.2])
        hit = rng.binomial(fu, q)
        centre = rng.choice([100, 600])
        insys = np.maximum(0, centre + np.cumsum(rng.integers(-150, 151, size=nb)) - 150).astype(int)
        out.append(case("random", f"random {i}", fu, hit, insys))
    return out


def stored_cases(repo: Path):
    out = []
    for fname in ("e1_final_runs.json", "e1_final_hw_runs.json"):
        p = repo / "results" / "icml_p2" / "engine_design" / "raw" / fname
        d = json.loads(p.read_text())
        for i, r in enumerate(d["rows"]):
            c = case("stored", f"{fname}#{i} cell={r['cell']} p={r['p']} seed={r['seed']} H={r['H']} hw={r['hw']}",
                     r["fc"], r["hc"], r["insys"], prefixes=(12, 14))
            out.append(c)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=".", help="the checkout that holds Freeze A (read only)")
    ap.add_argument("--out", required=True, help="the JSON file to write (outside the checkout that is read)")
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    out = Path(a.out).resolve()
    if repo in out.parents:
        raise SystemExit(f"refusing to write into the checkout that is read: {out}")
    src = Path(F.__file__).resolve()
    if repo not in src.parents:
        raise SystemExit(f"e1_final was imported from {src}, not from {repo}")
    cases = branch_cases() + enumerated_cases() + random_cases() + stored_cases(repo)
    doc = {
        "what": "e1_final.event (FREEZE_A.md Sec. 7.1 lines 1157-1174, Sec. 7.2 lines 1178-1181) on bin tables; written by "
                "tests/fixtures/p2_stop_rule/make_reference.py; replayed by tests/test_agentload_stop_rule_reference.py",
        "e1_final_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "constants": {"BIN": F.BIN, "THR": F.THR, "MINFU": F.MINFU, "B_EV": F.B_EV, "B_STOP": F.B_STOP},
        "python": sys.version.split()[0], "numpy": np.__version__,
        "infinite_times_are": None,
        "n_cases": len(cases),
        "cases": cases,
    }
    text = json.dumps(doc, separators=(",", ":"))
    # one case per line, so that a diff of the file is readable
    text = text.replace(',{"kind":', ',\n{"kind":')
    out.write_text(text + "\n", newline="\n")
    print(f"wrote {out}: {len(cases)} cases, e1_final sha256 {doc['e1_final_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
