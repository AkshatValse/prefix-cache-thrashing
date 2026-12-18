#!/usr/bin/env python3
"""One plain line for the result of a closed-population smoke run (stdlib only, python 3.9 or later).

The load generator ends a run by printing a JSON object (out_dir, sessions_*, requests_*, ...; see job 24051561, slurm_log.txt).
"N of M ok" hides that the rest were cut off when the run ended: a request that is still in flight at the cut-off is counted as
cancelled, which is not an error. This helper reads the text the generator printed (anything may surround the JSON), takes the
LAST JSON object that has a requests_total field and prints

    smoke tp4: 263 ok, 2 cancelled at the cut-off, 0 errors of 265 requests; 22 sessions completed

and, when requests_error is above 0, a second line that starts with WARNING. It only reports: the exit status is 0 when a result
was found and 3 when none was (the bring-up job reports and goes on in both cases).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional


def last_result(text: str) -> Optional[dict]:
    """The last JSON object in ``text`` that carries ``requests_total``, or None."""
    dec = json.JSONDecoder()
    found = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and "requests_total" in obj:
            found = obj
        i = text.find("{", end)
    return found


def lines(result: dict, label: str) -> list:
    def f(key: str) -> str:
        v = result.get(key)
        return "?" if v is None else str(v)

    out = ["smoke %s: %s ok, %s cancelled at the cut-off, %s errors of %s requests; %s sessions completed"
           % (label, f("requests_ok"), f("requests_cancelled"), f("requests_error"), f("requests_total"), f("sessions_completed"))]
    err = result.get("requests_error")
    if isinstance(err, (int, float)) and err > 0:
        out.append("WARNING: smoke %s: %s of %s requests ended in an error (not a cut-off); the run directory %s has the requests file"
                   % (label, f("requests_error"), f("requests_total"), result.get("out_dir", "(unknown)")))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True, help="the name in the line, for example tp4")
    ap.add_argument("--file", required=True, help="the text the load generator printed")
    a = ap.parse_args(argv)
    with open(a.file, encoding="utf-8", errors="replace") as fh:
        res = last_result(fh.read())
    if res is None:
        print("smoke %s: no result of the load generator could be read from %s" % (a.label, a.file))
        return 3
    print("\n".join(lines(res, a.label)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
