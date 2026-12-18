#!/usr/bin/env python3
"""The cost-model micro-sweep (mode b0_cost): drive a running engine through cells that give the iteration-time fit clean
observations in the engine's own log.

What the existing fit reads (calibration/round6_server_log_fit/build_datasets.py): ONLY the engine's "Prefill batch" and
"Decode batch" log lines (``server.log``), cut by these rules:
* decode: two adjacent Decode lines with no Prefill line between, the same #running-req R, and #token growing by 40 R;
  the step time is R over the logged generation throughput;
* prefill: the batch after a full 8192-token chunk (chunked prefill size) of a single sequence, prefix known from the
  chunk chain or from #cached-token.
So the cells are: (1) "cold": one sequence alone, prompt length L > 8192 so that a chain of full chunks and a remainder
is logged (prefixes 0, 8192, 16384, ...); (2) "hit": a prefix of P tokens is sent, then the same prefix plus N new
tokens (a cache hit with #cached-token P, #new-token N); (3) "decode": R concurrent sequences with C prompt tokens each
and D generated tokens (ignore_eos), so that the engine logs many Decode lines at one R. The cache is flushed before
every cell. The prompt tokens are random ids from a fixed seed, so no two cells share a prefix.
Two optional kinds, planned only when asked for (every option empty by default, so an existing command line plans what it always did):
(5) "hitbatch" (--hitbatch-k, --hitbatch-prefixes, --hitbatch-new N, --hitbatch-blocker B, --hitbatch-delay-s): K different prefixes of P
tokens are sent one after another, then one "blocker" request of B random tokens is started in a thread and, after the delay, the K hits (prefix
k plus N new tokens) are sent at once; the cell waits for all. With B of two prefill chunks the hits arrive while the blocker's first chunk runs and
should be prefilled together in one batch ("Prefill batch, #new-seq: K"); whether they were is read from the engine's log, nothing here depends
on it. Every prompt is made from a tag that holds the cell id and the role (prefix<k>, blocker, hit<k>), so a rerun sends the same tokens and no
two prompts of a sweep share a prefix by accident. (6) --decode-cell R:C:D (repeatable): one extra decode cell of R sequences with C prompt
tokens and D generated tokens, id decode_R<R>_C<C>_D<D>, planned after the decode grid (the grid has one --decode-tokens for every cell).

Files written to --out-dir (and nothing else; the server log and pool.txt are the job's own files):
  cost_sweep_cells.json     every planned cell with its status (done, or skipped with the reason)
  cost_sweep_requests.jsonl one line per request: cell, kind, prompt tokens, max tokens, client seconds, status
  cost_sweep_marks.jsonl    one line per cell: server-log byte offsets before and after, UTC start and end
  cost_sweep_summary.json   counts, the time the sweep used and "status": complete, or killed (SIGTERM)

The two jsonl files are written line by line and flushed at once. On SIGTERM (a job cut at its time limit) the handler writes
cost_sweep_cells.json and cost_sweep_summary.json with status "killed" (the cell that was running is "interrupted") and exits
with status 143, so a cut sweep never looks like a short one. --max-seconds is a hard limit: no cell starts after it, and
the timeout of a request is cut so that a running cell cannot overrun it by more than a few seconds.

NOT VERIFIED: that the engine's log of a TP>1 server keeps these lines in this form (the job's server log is the check);
the default grids are a proposal, every grid is a command-line value. Standard library only (Python 3.9 and later).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import http.client
import json
import os
import random
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


REQUEST_TAIL_S = 30.0       # a request may outlive the sweep's own time budget by this many seconds


def ints(s: str) -> List[int]:
    return [int(x) for x in s.replace(" ", ",").split(",") if x]


def toks(seed: int, tag: str, n: int, lo: int, hi: int, start: int = 0) -> List[int]:
    rng = random.Random("sweep:%d:%s" % (seed, tag))
    allv = [rng.randrange(lo, hi) for _ in range(start + n)]
    return allv[start:start + n]


def post(url: str, body: Dict[str, Any], timeout: float) -> int:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        r.read()
        return r.status


def flush(url: str, tries: int = 12) -> bool:
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, http.client.HTTPException, OSError):      # a dropped connection or a half-read reply is a failed try, as in one()
            pass
        time.sleep(2)
    return False


def plan(a: argparse.Namespace) -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []
    lim = a.pool_tokens * a.pool_frac if a.pool_tokens else None
    maxctx = a.max_context

    def add(c: Dict[str, Any], need: int, total_len: int) -> None:
        if maxctx and total_len >= maxctx:
            c["status"], c["reason"] = "skipped", "length %d does not fit the context length %d" % (total_len, maxctx)
        elif lim is not None and need > lim:
            c["status"], c["reason"] = "skipped", "needs %d pool tokens, limit %d (pool %d x %.2f)" % (need, lim, a.pool_tokens, a.pool_frac)
        else:
            c["status"] = "planned"
        cells.append(c)
    for L in ints(a.cold_lengths):
        for r in range(a.reps):
            add({"id": "cold_L%d_r%d" % (L, r), "kind": "cold", "length": L, "rep": r}, L + 1, L + 1)
    for P in ints(a.hit_prefixes):
        for r in range(a.reps):
            add({"id": "hit_P%d_r%d" % (P, r), "kind": "hit", "prefix": P, "new": a.hit_new, "rep": r}, P + a.hit_new + 1, P + a.hit_new + 1)
    for K in ints(a.hitbatch_k):                       # empty by default: no hit-batch cell
        for P in ints(a.hitbatch_prefixes):
            for r in range(a.reps):
                B, N = a.hitbatch_blocker, a.hitbatch_new
                add({"id": "hitbatch_K%d_P%d_r%d" % (K, P, r), "kind": "hitbatch", "k": K, "prefix": P, "new": N, "blocker": B,
                     "delay_s": a.hitbatch_delay_s, "rep": r},
                    K * (P + N + 1) + B + 1, max(P + N + 1, B + 1))
    for R in ints(a.decode_r):
        for C in ints(a.decode_ctx):
            add({"id": "decode_R%d_C%d" % (R, C), "kind": "decode", "r": R, "ctx": C, "decode_tokens": a.decode_tokens},
                R * (C + a.decode_tokens), C + a.decode_tokens)
    for spec in (a.decode_cell or []):                 # single decode cells with their own generated length, after the grid
        R, C, D = decode_cell(spec)
        add({"id": "decode_R%d_C%d_D%d" % (R, C, D), "kind": "decode", "r": R, "ctx": C, "decode_tokens": D}, R * (C + D), C + D)
    return cells


def decode_cell(spec: str) -> List[int]:
    """One --decode-cell value R:C:D (sequences, prompt tokens, generated tokens), all positive integers."""
    parts = spec.split(":")
    try:
        v = [int(x) for x in parts]
    except ValueError:
        v = []
    if len(v) != 3 or min(v) < 1:
        raise ValueError("--decode-cell wants R:C:D with three positive integers, got %r" % spec)
    return v


def log_size(p: str) -> int:
    try:
        return os.path.getsize(p)
    except OSError:
        return 0


_exit_now = os._exit   # a test replaces this


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--pool-tokens", type=int, default=0, help="the engine's own pool size; 0 = unknown, no pool filter")
    ap.add_argument("--pool-frac", type=float, default=0.8)
    ap.add_argument("--max-context", type=int, default=0)
    ap.add_argument("--flush-path", default="/flush_cache")
    ap.add_argument("--completions-path", default="/v1/completions")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cold-lengths", default="9000,12288,18000,24576,32768,40000")
    ap.add_argument("--hit-prefixes", default="2048,8192,16384,32768")
    ap.add_argument("--hit-new", type=int, default=550)
    ap.add_argument("--decode-r", default="1,2,4,8,16,32,64")
    ap.add_argument("--decode-ctx", default="1000,4000,16000")
    ap.add_argument("--decode-tokens", type=int, default=400)
    ap.add_argument("--decode-cell", action="append", default=None, metavar="R:C:D",
                    help="repeatable: one extra decode cell of R sequences with C prompt tokens, D generated (id decode_R<R>_C<C>_D<D>), planned after the decode grid")
    ap.add_argument("--hitbatch-k", default="", help="list of K (hits sent at once); empty = no hit-batch cell")
    ap.add_argument("--hitbatch-prefixes", default="", help="list of P (prefix tokens); empty = no hit-batch cell")
    ap.add_argument("--hitbatch-new", type=int, default=550)
    ap.add_argument("--hitbatch-blocker", type=int, default=16384)
    ap.add_argument("--hitbatch-delay-s", type=float, default=0.05)
    ap.add_argument("--token-low", type=int, default=1000)
    ap.add_argument("--token-high", type=int, default=100000)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--max-seconds", type=float, default=1200.0)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    seen_cells: List[List[int]] = []
    for spec in (a.decode_cell or []):
        try:
            v = decode_cell(spec)
        except ValueError as e:
            ap.error(str(e))
        if v in seen_cells:
            ap.error("--decode-cell %s is given twice" % spec)
        seen_cells.append(v)
    os.makedirs(a.out_dir, exist_ok=True)
    url = a.base_url.rstrip("/") + a.completions_path
    furl = a.base_url.rstrip("/") + a.flush_path
    cells = plan(a)
    t_start = time.time()
    req_f = open(os.path.join(a.out_dir, "cost_sweep_requests.jsonl"), "w", encoding="utf-8", newline="\n", buffering=1)
    mark_f = open(os.path.join(a.out_dir, "cost_sweep_marks.jsonl"), "w", encoding="utf-8", newline="\n", buffering=1)
    n_fail = 0
    done_final = False

    def finalize(status: str) -> Dict[str, int]:
        nonlocal done_final
        cnt: Dict[str, int] = {}
        for c in cells:
            cnt[c["status"]] = cnt.get(c["status"], 0) + 1
        if done_final:
            return cnt
        done_final = True
        for fh in (req_f, mark_f):
            try:
                fh.flush()
            except (OSError, ValueError):
                pass
        with open(os.path.join(a.out_dir, "cost_sweep_cells.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"args": vars(a), "status": status, "cells": cells}, f, indent=1)
        with open(os.path.join(a.out_dir, "cost_sweep_summary.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"status": status, "cells_by_status": cnt, "request_failures": n_fail, "seconds_used": time.time() - t_start}, f, indent=1)
        return cnt

    def on_term(signum: int, frame: Any) -> None:
        for c in cells:
            if c["status"] == "running":
                c["status"], c["reason"] = "interrupted", "SIGTERM during the cell"
        finalize("killed")
        _exit_now(143)

    old_handler = None
    if threading.current_thread() is threading.main_thread():
        old_handler = signal.signal(signal.SIGTERM, on_term)

    def one(cell: Dict[str, Any], tag: str, prompt: List[int], max_tokens: int) -> None:
        nonlocal n_fail
        body: Dict[str, Any] = {"model": a.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
        if max_tokens > 1:
            body["ignore_eos"] = True
        # a request may not outlive the sweep's own limit by more than REQUEST_TAIL_S
        tmo = max(10.0, min(a.timeout_s, a.max_seconds - (time.time() - t_start) + REQUEST_TAIL_S))
        t0 = time.perf_counter()
        status = "ok"
        try:
            post(url, body, tmo)
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            status = "%s: %s" % (type(e).__name__, e)
            n_fail += 1
        req_f.write(json.dumps({"cell": cell["id"], "request": tag, "prompt_tokens": len(prompt), "max_tokens": max_tokens,
                                "client_s": time.perf_counter() - t0, "status": status}) + "\n")
        req_f.flush()

    if not a.plan_only:
        for c in cells:
            if c["status"] != "planned":
                continue
            if time.time() - t_start > a.max_seconds:
                c["status"], c["reason"] = "skipped", "time budget of %d s used" % a.max_seconds
                continue
            if not flush(furl):
                c["status"], c["reason"] = "failed", "the cache flush was refused"
                n_fail += 1
                continue
            c["status"] = "running"
            time.sleep(a.settle_s)
            off0, t0 = log_size(a.server_log) if a.server_log else None, utc_now()
            lo, hi = a.token_low, a.token_high
            if c["kind"] == "cold":
                one(c, "cold", toks(a.seed, c["id"], c["length"], lo, hi), 1)
            elif c["kind"] == "hit":
                pre = toks(a.seed, c["id"], c["prefix"], lo, hi)
                one(c, "prefix", pre, 1)
                one(c, "hit", pre + toks(a.seed, c["id"] + ":new", c["new"], lo, hi), 1)
            elif c["kind"] == "hitbatch":
                # K different prefixes one after another; a blocker of B tokens in a thread; after the delay the K hits at once; wait for all
                pres = [toks(a.seed, "%s:prefix%d" % (c["id"], k), c["prefix"], lo, hi) for k in range(c["k"])]
                for k in range(c["k"]):
                    one(c, "prefix%d" % k, pres[k], 1)
                blocker = threading.Thread(target=one, args=(c, "blocker", toks(a.seed, c["id"] + ":blocker", c["blocker"], lo, hi), 1), daemon=True)
                blocker.start()
                time.sleep(c["delay_s"])
                with cf.ThreadPoolExecutor(max_workers=c["k"]) as ex:
                    futs = [ex.submit(one, c, "hit%d" % k, pres[k] + toks(a.seed, "%s:hit%d" % (c["id"], k), c["new"], lo, hi), 1)
                            for k in range(c["k"])]
                    for f in futs:
                        f.result()
                blocker.join()
            else:
                with cf.ThreadPoolExecutor(max_workers=c["r"]) as ex:
                    futs = [ex.submit(one, c, "seq%d" % k, toks(a.seed, "%s:%d" % (c["id"], k), c["ctx"], lo, hi), c["decode_tokens"])
                            for k in range(c["r"])]
                    for f in futs:
                        f.result()
            c["status"] = "done"
            mark_f.write(json.dumps({"cell": c["id"], "kind": c["kind"], "log_offset_begin": off0,
                                     "log_offset_end": log_size(a.server_log) if a.server_log else None,
                                     "start_utc": t0, "end_utc": utc_now()}) + "\n")
            mark_f.flush()
    req_f.close()
    mark_f.close()
    cnt = finalize("complete")
    if old_handler is not None:
        signal.signal(signal.SIGTERM, old_handler)
    print("cost sweep: %s, %d request failure(s), %.0f s" % (cnt, n_fail, time.time() - t_start))
    done = cnt.get("done", 0)
    return 0 if (a.plan_only or (n_fail == 0 and done > 0)) else 1


if __name__ == "__main__":
    sys.exit(main())
