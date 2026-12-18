#!/usr/bin/env python3
"""Part G of the speed check: a fixed GPU burn OUTSIDE the engine, on every GPU of the node.

The workload is one bf16 matrix multiply C = A x B of fixed size (default 8192 x 8192), repeated: a fixed warm-up
(seconds, not iterations), then a fixed measured duration. Every call runs the same code path. All GPUs run together:
one child process per GPU, each child warms up, announces itself with a file, and starts its measured window when the
parent writes the "go" file, so the windows overlap. Optionally (phase "alone") each GPU is also burnt by itself, one
after the other. During the measured window each child samples ``nvidia-smi -i <id> --query-gpu=<fields>`` every
second (the fields are given by the job, resolved from the driver's own list) and keeps min, mean, max and count of the
numeric ones and a count per value of the others (throttle reasons, pstate).

The output file (``speedcheck_G_<when>.json``, format ``speedcheck_G/1``) holds, per GPU, the iterations per second and
the sampled power, temperature and clocks. This tool RECORDS only; no tolerance is applied here.

Exit status 0 if every GPU produced a result, 1 otherwise (the file is still written, with the errors). Needs torch in
the interpreter that runs it (the engine environment on the node). NOT VERIFIED on Delta: the pairing of CUDA ordinals
with nvidia-smi indices (the job exports CUDA_DEVICE_ORDER=PCI_BUS_ID and passes the nvidia-smi indices as --gpu-ids;
each child sees exactly one GPU through CUDA_VISIBLE_DEVICES).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

FORMAT = "speedcheck_G/1"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _stats(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        nums = []
        for v in vals:
            try:
                nums.append(float(v))
            except ValueError:
                pass
        if nums and len(nums) == len(vals):
            out[k] = {"n": len(nums), "min": min(nums), "mean": sum(nums) / len(nums), "max": max(nums)}
        else:
            cnt: Dict[str, int] = {}
            for v in vals:
                cnt[v] = cnt.get(v, 0) + 1
            out[k] = {"n": len(vals), "counts": cnt}
    return out


def _sample_loop(smi: str, gid: str, fields: List[str], interval: float, stop: threading.Event, rows: List[Dict[str, str]],
                 errors: List[str]) -> None:
    while not stop.is_set():
        try:
            r = subprocess.run([smi, "-i", gid, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=30)
            if r.returncode == 0 and r.stdout.strip():
                vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
                if len(vals) == len(fields):
                    rows.append(dict(zip(fields, vals)))
                else:
                    errors.append("sample has %d values for %d fields" % (len(vals), len(fields)))
            else:
                errors.append("nvidia-smi rc %d: %s" % (r.returncode, (r.stdout + r.stderr).strip()[:200]))
        except (OSError, subprocess.SubprocessError) as e:
            errors.append("%s: %s" % (type(e).__name__, e))
        stop.wait(interval)


def child(a: argparse.Namespace) -> int:
    """Burn the one GPU this process sees. Writes its result to --child-out."""
    res: Dict[str, Any] = {"smi_id": a.smi_id}
    try:
        import torch  # the engine environment's torch
        res["torch_version"] = str(torch.__version__)
        dev = torch.device("cuda", 0)
        res["name"] = str(torch.cuda.get_device_name(0))
        torch.manual_seed(1234)
        n = a.size
        x = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        y = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        z = torch.empty(n, n, device=dev, dtype=torch.bfloat16)
        t_end = time.perf_counter() + a.warmup_s
        while time.perf_counter() < t_end:
            torch.mm(x, y, out=z)
        torch.cuda.synchronize()
        open(os.path.join(a.sync_dir, "ready." + a.tag), "w").close()
        go = os.path.join(a.sync_dir, "go")
        t_wait = time.time() + a.ready_timeout_s
        while not os.path.exists(go):
            if time.time() > t_wait:
                raise RuntimeError("no go file after %d s" % a.ready_timeout_s)
            time.sleep(0.01)
        rows: List[Dict[str, str]] = []
        serr: List[str] = []
        stop = threading.Event()
        th = None
        fields = [f for f in a.smi_fields.split(",") if f]
        if fields:
            th = threading.Thread(target=_sample_loop, args=(a.smi, a.smi_id, fields, a.smi_interval_s, stop, rows, serr), daemon=True)
            th.start()
        res["start_utc"] = utc_now()
        t0 = time.perf_counter()
        iters = 0
        while True:
            for _ in range(a.sync_every):
                torch.mm(x, y, out=z)
            iters += a.sync_every
            torch.cuda.synchronize()
            if time.perf_counter() - t0 >= a.duration_s:
                break
        elapsed = time.perf_counter() - t0
        res["end_utc"] = utc_now()
        stop.set()
        if th is not None:
            th.join(timeout=35)
        res.update({"iters": iters, "elapsed_s": elapsed, "iters_per_s": iters / elapsed,
                    "tflops": 2.0 * n ** 3 * iters / elapsed / 1e12, "smi": _stats(rows), "smi_samples": len(rows)})
        if serr:
            res["smi_errors"] = serr[:5]
    except Exception as e:  # noqa: BLE001 - the parent records any failure of the check
        res["error"] = "%s: %s" % (type(e).__name__, e)
    with open(a.child_out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return 0 if "error" not in res else 1


def run_phase(a: argparse.Namespace, ids: List[str], label: str) -> List[Dict[str, Any]]:
    """One child per id, windows synchronised by the go file."""
    d = os.path.join(a.sync_dir, label)
    os.makedirs(d, exist_ok=True)
    procs = []
    for i, gid in enumerate(ids):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gid
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        out = os.path.join(d, "child.%d.json" % i)
        cmd = [sys.executable, os.path.abspath(__file__), "--child", "--child-out", out, "--smi-id", gid, "--tag", str(i),
               "--sync-dir", d, "--size", str(a.size), "--warmup-s", str(a.warmup_s), "--duration-s", str(a.duration_s),
               "--smi", a.smi, "--smi-fields", a.smi_fields, "--smi-interval-s", str(a.smi_interval_s),
               "--ready-timeout-s", str(a.ready_timeout_s), "--sync-every", str(a.sync_every)]
        procs.append((gid, out, subprocess.Popen(cmd, env=env)))
    deadline = time.time() + a.ready_timeout_s
    while time.time() < deadline:
        ready = sum(os.path.exists(os.path.join(d, "ready.%d" % i)) for i in range(len(ids)))
        if ready == len(ids) or any(p.poll() not in (None,) and not os.path.exists(os.path.join(d, "ready.%d" % k))
                                    for k, (_, _, p) in enumerate(procs)):
            break
        time.sleep(0.05)
    go_utc = utc_now()
    open(os.path.join(d, "go"), "w").close()
    results = []
    for gid, out, p in procs:
        try:
            p.wait(timeout=a.duration_s + a.ready_timeout_s)
        except subprocess.TimeoutExpired:
            p.kill()
        try:
            with open(out, encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, ValueError):
            r = {"smi_id": gid, "error": "the burn process of GPU %s left no result (exit %s)" % (gid, p.returncode)}
        r["go_utc"] = go_utc
        results.append(r)
    return results


def parent(a: argparse.Namespace) -> int:
    ids = [g for g in a.gpu_ids.split(",") if g != ""]
    phases = [p for p in a.phases.split(",") if p]
    doc: Dict[str, Any] = {
        "format": FORMAT, "when": a.when, "created_utc": utc_now(), "host": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID"), "backend": "torch",
        "params": {"op": "bf16 mm", "size": a.size, "warmup_s": a.warmup_s, "duration_s": a.duration_s, "sync_every": a.sync_every,
                   "smi_fields": a.smi_fields, "smi_interval_s": a.smi_interval_s, "phases": phases},
        "gpu_ids": ids, "gpus": [], "errors": []}
    if not ids:
        doc["errors"].append("no GPU ids given")
    else:
        os.makedirs(a.sync_dir, exist_ok=True)
        if "together" in phases:
            doc["gpus"] = run_phase(a, ids, "together")
        if "alone" in phases:
            doc["gpus_alone"] = [run_phase(a, [g], "alone_" + g)[0] for g in ids]
    for k in ("gpus", "gpus_alone"):
        for r in doc.get(k, []):
            if "error" in r:
                doc["errors"].append("%s GPU %s: %s" % (k, r.get("smi_id"), r["error"]))
    if "together" in phases and len(doc["gpus"]) != len(ids):
        doc["errors"].append("%d results for %d GPUs" % (len(doc["gpus"]), len(ids)))
    doc["finished_utc"] = utc_now()
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
    for e in doc["errors"]:
        print("speedcheck G error: " + e, file=sys.stderr)
    ok = not doc["errors"]
    print("speedcheck G %s: %s" % (a.when, " ".join("gpu%s=%.2f it/s" % (r.get("smi_id"), r.get("iters_per_s", float("nan")))
                                                    for r in doc["gpus"])))
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--when", default="start")
    ap.add_argument("--out", default="speedcheck_G.json")
    ap.add_argument("--gpu-ids", default="0")
    ap.add_argument("--phases", default="together")
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--warmup-s", type=float, default=5.0)
    ap.add_argument("--duration-s", type=float, default=20.0)
    ap.add_argument("--sync-every", type=int, default=10)
    ap.add_argument("--smi", default="nvidia-smi")
    ap.add_argument("--smi-fields", default="")
    ap.add_argument("--smi-interval-s", type=float, default=1.0)
    ap.add_argument("--sync-dir", default="burn_sync")
    ap.add_argument("--ready-timeout-s", type=float, default=600.0)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--child-out", default="")
    ap.add_argument("--smi-id", default="0")
    ap.add_argument("--tag", default="0")
    a = ap.parse_args(argv)
    return child(a) if a.child else parent(a)


if __name__ == "__main__":
    sys.exit(main())
