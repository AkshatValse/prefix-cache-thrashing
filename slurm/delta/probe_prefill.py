#!/usr/bin/env python3
"""Part P of the speed check: an in-engine prefill probe, run when the engine is idle and its cache is flushed.

A fixed number of fixed synthetic prompts of a fixed token length (token ids drawn from a fixed seed, the prompt of
index k is the same in every call), each sent alone with max_tokens 1 to ``/v1/completions``; the wall time of each
request is recorded, and the engine's own prefill lines that the server log gained during the probe (the log is read
from the byte offset at the start). Output ``speedcheck_P_<run>_<when>.json``, format ``speedcheck_P/1``.
This tool RECORDS only; no tolerance is applied. The caller flushes the cache before the probe and after it.

With ``--duration-s D`` (D > 0) it is a prefill LOOP instead: prompts k = 0, 1, 2, ... one after another (the same prompts ``--seed``
gives) until D seconds have passed since the first one was sent (the check is made before each prompt, so the last one may end after D);
``--n`` is ignored. The file then also holds ``duration_s`` and ``n_sent`` (prompts sent, ok or not) and ``times_s`` holds the seconds of
each prompt that was answered; ``params.n`` is ``n_sent``. After a failed prompt the loop waits one second before the next, so an
engine that is down does not make it spin. Without the option nothing in the behaviour or the output changes.

NOT VERIFIED on Delta: the text of the engine's prefill line. The parser reads "#new-token: N" and
"input throughput (token/s): X" (the form of the SGLang 0.5.22 lines in the Stage 0 logs of the earlier cluster); the raw
lines are stored too, so a different form loses nothing. Standard library only (Python 3.9 and later).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import re
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

FORMAT = "speedcheck_P/1"
RE_NEW = re.compile(r"#new-token:\s*(\d+)")
RE_THR = re.compile(r"input throughput \(token/s\):\s*([0-9.]+)")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def prompt_ids(seed: int, k: int, n: int, low: int, high: int) -> List[int]:
    rng = random.Random("probe:%d:%d" % (seed, k))
    return [rng.randrange(low, high) for _ in range(n)]


def post_json(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def log_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def prefill_lines(path: str, start: int) -> List[str]:
    try:
        with open(path, "rb") as f:
            f.seek(start)
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return [l.strip()[:400] for l in text.splitlines() if "Prefill batch" in l]


def _when(v: str) -> str:
    """``--when``: 'before' or 'after' (the bring-up jobs) or a run id of a run list (letters, digits, '_', '-', '.')."""
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z", v):
        raise argparse.ArgumentTypeError("%r is not 'before', 'after' or a run id (letters, digits, '_', '-', '.')" % v)
    return v


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--when", required=True, type=_when,
                    help="before, after, or a run id (the run-list job's after-run check names its probe by run id: the file speedcheck_P_arc_<run id>.json)")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--warmup-n", type=int, default=1, help="fixed warm-up prompts sent first and not timed (their ids are 1000+i)")
    ap.add_argument("--token-low", type=int, default=1000)
    ap.add_argument("--token-high", type=int, default=100000)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--log-wait-s", type=float, default=2.0)
    ap.add_argument("--completions-path", default="/v1/completions")
    ap.add_argument("--engine-lines-out", default="",
                    help="write the engine's prefill lines to this file and keep them OUT of the probe file: the lines carry #running-req, #queue-req and "
                         "token usage, which a run-list job's phase-1 file must not hold. The probe file then has engine_prefill_lines [] and no "
                         "engine_prefill_lines_total; the two throughput fields stay (they are the P metric)")
    ap.add_argument("--duration-s", type=float, default=0.0,
                    help="loop mode: send prompts one after another until this many seconds have passed (0 = the fixed --n prompts)")
    a = ap.parse_args(argv)
    url = a.base_url.rstrip("/") + a.completions_path
    warm_errors: List[str] = []
    for k in range(a.warmup_n):   # the first prompt after a start pays for kernel and graph warm-up: it is sent, not timed
        try:
            post_json(url, {"model": a.model, "prompt": prompt_ids(a.seed, 1000 + k, a.tokens, a.token_low, a.token_high),
                            "max_tokens": 1, "temperature": 0}, a.timeout_s)
        except (urllib.error.URLError, OSError, ValueError) as e:
            warm_errors.append("warm-up prompt %d: %s: %s" % (k, type(e).__name__, e))
    off = log_size(a.server_log) if a.server_log else 0
    times: List[float] = []
    errors: List[str] = []
    started = utc_now()
    loop_t0 = time.perf_counter()
    n_sent = 0
    k = 0
    while (k < a.n) if a.duration_s <= 0 else (time.perf_counter() - loop_t0 < a.duration_s):
        body = {"model": a.model, "prompt": prompt_ids(a.seed, k, a.tokens, a.token_low, a.token_high), "max_tokens": 1,
                "temperature": 0}
        t0 = time.perf_counter()
        n_sent += 1
        try:
            post_json(url, body, a.timeout_s)
            times.append(time.perf_counter() - t0)
        except (urllib.error.URLError, OSError, ValueError) as e:
            errors.append("prompt %d: %s: %s" % (k, type(e).__name__, e))
            if a.duration_s > 0:
                time.sleep(min(1.0, max(0.0, a.duration_s - (time.perf_counter() - loop_t0))))
        k += 1
    finished = utc_now()
    time.sleep(a.log_wait_s if a.server_log else 0)
    lines = prefill_lines(a.server_log, off) if a.server_log else []
    big = []
    for l in lines:
        m, t = RE_NEW.search(l), RE_THR.search(l)
        if m and t and int(m.group(1)) >= 0.9 * min(a.tokens, 8192):
            big.append(float(t.group(1)))
    doc: Dict[str, Any] = {
        "format": FORMAT, "run": a.run, "when": a.when, "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"),
        "started_utc": started, "finished_utc": finished, "model": a.model,
        "params": {"n": n_sent if a.duration_s > 0 else a.n, "tokens": a.tokens, "seed": a.seed, "max_tokens": 1, "warmup_n": a.warmup_n},
        "warmup_errors": warm_errors,
        "times_s": times, "n_ok": len(times), "errors": errors,
        "median_s": statistics.median(times) if times else None, "min_s": min(times) if times else None,
        "max_s": max(times) if times else None,
        "engine_prefill_lines": [] if a.engine_lines_out else lines[:50],
        "engine_input_throughput_big_chunks": big,
        "engine_input_throughput_median": statistics.median(big) if big else None}
    if a.engine_lines_out:
        with open(a.engine_lines_out, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(l + "\n" for l in lines))
    else:
        doc["engine_prefill_lines_total"] = len(lines)
    if a.duration_s > 0:
        doc["duration_s"] = a.duration_s
        doc["n_sent"] = n_sent
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
    want = n_sent if a.duration_s > 0 else a.n
    print("speedcheck P %s %s: %d of %d prompts ok, median %s s, engine prefill lines %d" % (
        a.run, a.when, len(times), want, ("%.4f" % doc["median_s"]) if times else "none", len(lines)))
    return 0 if (len(times) == want and (want >= 1 or a.duration_s <= 0)) else 1


if __name__ == "__main__":
    sys.exit(main())
