#!/usr/bin/env python3
"""Helpers of the FLEET job glue (slurm/fleet_common.sh). Standard library only except ``duration`` (PyYAML, present in the
load-generator environment); Python 3.9 and later (the login node's python is 3.9, the generator environment's 3.11).

Subcommands
  runs      check a run list (TSV) and print it normalised, one run per line, tab-separated
  plan      planned seconds of a fleet job (the job's own arithmetic; slurm/delta_submit.sh calls it through delta_planned_s)
  fleet     write the ``fleet`` block (SPEC Sec. 1.3) for one run as a YAML file (JSON text, which YAML reads)
  margin    the spare GPU memory per card from an nvidia-smi query, against the lead author's 512 MiB rule
  peak      the peak memory.used per GPU index from the job's sampler file (gpu_state.csv)
  duration  run.duration_s of a config after --set words (the job refuses a run whose list entry plans less)
  probe-serve  the network probe of the heterogeneous job (slurm/fleet_remote_engines.sh): answers GET /health and /v1/models on
            every engine port of component 1 BEFORE any engine starts, so that component 0 learns within minutes whether the cluster
            network lets it reach those ports; ends when --stop-file exists or after --max-s

Run list (FLEET_RUNS), one run per line, '#' starts a comment line, fields separated by TABs:
  fleet_run    run  config  seed  arm  planned_s  [sets]
  fleet_calib  run  config  seed  arm  planned_s  engine  [sets]
run: [A-Za-z0-9_-]{1,64}, unique; config: a path relative to the repository top; seed: an integer >= 0; arm: a value meta.arm
accepts (burst | noburst | capped | rescue) or "-" for none; planned_s: the run's wall seconds (at least run.duration_s); sets:
blank-separated a.b=value words passed as --set (a word cannot contain a blank); engine: one engine name of the fleet.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ENGINE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
ARMS = ("burst", "noburst", "capped", "rescue", "-")
POLICIES = ("sticky_weighted", "sticky_escape", "round_robin", "least_outstanding")
GATES = ("none", "global", "per_engine", "per_engine_shed")


class Refused(Exception):
    pass


def words(s: str) -> List[str]:
    return [w for w in (s or "").split() if w]


def expand(s: str, n: int, what: str) -> List[str]:
    """A blank-separated list: one word per engine, or a single word for all, or empty (n empty strings)."""
    w = words(s)
    if not w:
        return [""] * n
    if len(w) == 1:
        return w * n
    if len(w) != n:
        raise Refused("%s has %d words, the fleet has %d engines (give one word per engine or one for all)" % (what, len(w), n))
    return w


def parse_runs(text: str, mode: str, engines: Sequence[str]) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    seen = set()
    need = 6 if mode == "calib" else 5
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\r")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        f = line.split("\t")
        if len(f) < need or len(f) > need + 1:
            raise Refused("run list line %d: %d fields, want %d or %d (TAB-separated)" % (ln, len(f), need, need + 1))
        f = [x.strip() for x in f]
        run, cfg, seed, arm, planned = f[:5]
        if not NAME_RE.match(run):
            raise Refused("run list line %d: run name %r is not [A-Za-z0-9_-]{1,64}" % (ln, run))
        if run in seen:
            raise Refused("run list line %d: run name %r twice" % (ln, run))
        seen.add(run)
        if not cfg or cfg.startswith("/") or ".." in cfg.split("/"):
            raise Refused("run list line %d: config %r must be a path inside the repository" % (ln, cfg))
        if not seed.isdigit():
            raise Refused("run list line %d: seed %r is not an integer >= 0" % (ln, seed))
        if arm not in ARMS:
            raise Refused("run list line %d: arm %r is not one of %s" % (ln, arm, "|".join(ARMS)))
        if not planned.isdigit() or int(planned) <= 0:
            raise Refused("run list line %d: planned_s %r is not a positive integer" % (ln, planned))
        r: Dict[str, Any] = {"run": run, "config": cfg, "seed": int(seed), "arm": arm, "planned_s": int(planned), "engine": "", "sets": ""}
        rest = f[5:]
        if mode == "calib":
            r["engine"] = rest[0]
            if r["engine"] not in engines:
                raise Refused("run list line %d: engine %r is not in the fleet (%s)" % (ln, r["engine"], " ".join(engines)))
            rest = rest[1:]
        if rest:
            for w in words(rest[0]):
                if "=" not in w or w.startswith("="):
                    raise Refused("run list line %d: set word %r is not a.b=value" % (ln, w))
                if w.split("=", 1)[0] in ("server.base_url", "workload.content_salt", "run.seed"):
                    raise Refused("run list line %d: %r is set by the job itself" % (ln, w.split("=", 1)[0]))
            r["sets"] = " ".join(words(rest[0]))
        runs.append(r)
    if not runs:
        raise Refused("the run list holds no run")
    return runs


def waves(runs: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """fleet_calib: consecutive runs on distinct engines run at once (one wave); a run whose engine is already in the wave starts
    the next wave."""
    out: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for r in runs:
        if any(c["engine"] == r["engine"] for c in cur):
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def plan_seconds(mode: str, n_local: int, n_all: int, runs: Sequence[Dict[str, Any]], a: argparse.Namespace) -> int:
    start = n_local * a.startup_allow_s
    stop = n_local * a.stop_allow_s
    canary = n_all * a.canary_allow_s
    fixed = 2 * a.burn_s
    if mode == "smoke":
        k = a.n_pools
        # the engines are started once more at the chosen pool only when a later candidate was tried after it (FLEET_POOL_TRY_ALL=1
        # and more than one candidate); with one candidate, or with FLEET_POOL_TRY_ALL=0, the chosen pool's engines stay up
        again = start if (k > 1 and getattr(a, "try_all", 1)) else 0
        return fixed + k * (start + a.margin_allow_s + stop) + again + canary + a.smoke_s + a.gen_allow_s + a.gap_s + a.margin_allow_s + stop
    if mode == "run":
        per = 0
        for r in runs:
            per += canary + r["planned_s"] + a.gen_allow_s + a.gap_s
            if a.fresh:
                per += start + stop
        return fixed + start + per + stop
    if mode == "calib":
        per = 0
        for w in waves(runs):
            per += canary + max(r["planned_s"] for r in w) + a.gen_allow_s + a.gap_s
        return fixed + start + per + stop
    raise Refused("unknown mode %r" % mode)


def num_or_ref(v: str, kind: str, what: str) -> Any:
    if v == "" or v == "-" or v.lower() == "null":
        return None
    if ":" in v and not re.match(r"^[0-9.eE+-]+$", v):
        return v                                    # "path.json:key", resolved by the load generator (SPEC Sec. 1.3)
    try:
        x = int(v) if kind == "int" else float(v)
    except ValueError:
        raise Refused("%s value %r is neither a number nor a path:key reference" % (what, v))
    if (kind == "int" and x < 1) or (kind != "int" and x <= 0):
        raise Refused("%s value %r must be > 0" % (what, v))
    return x


def fleet_block(a: argparse.Namespace) -> Dict[str, Any]:
    names = words(a.names)
    urls = words(a.urls)
    n = len(names)
    if n < 1 or len(urls) != n:
        raise Refused("names (%d) and urls (%d) must be equal in number and at least one" % (n, len(urls)))
    for x in names:
        if not ENGINE_RE.match(x):
            raise Refused("engine name %r is not [A-Za-z0-9_-]{1,32}" % x)
    if len(set(names)) != n or len(set(urls)) != n:
        raise Refused("engine names and urls must be unique")
    weights = expand(a.weights, n, "FLEET_WEIGHTS")
    rates = expand(a.all_miss_tokens, n, "FLEET_ALL_MISS_TOKENS")
    lrefs = expand(a.lambda_ref, n, "FLEET_LAMBDA_REF")
    caps = expand(a.n_cap, n, "FLEET_N_CAP")
    if words(a.hardware):
        hw = expand(a.hardware, n, "FLEET_HARDWARE")
    elif getattr(a, "hardware_file", ""):
        # the heterogeneous job: one hardware string per engine, one per line (the strings hold blanks, so no word list)
        with open(a.hardware_file, encoding="utf-8") as fh:
            hw = [l.rstrip("\r\n") for l in fh if l.strip()]
        if len(hw) != n:
            raise Refused("the hardware file %s has %d lines, the fleet has %d engines" % (a.hardware_file, len(hw), n))
    else:
        hw = [a.hardware_default] * n
    if a.policy not in POLICIES:
        raise Refused("router policy %r is not one of %s" % (a.policy, "|".join(POLICIES)))
    if a.gate not in GATES:
        raise Refused("gate %r is not one of %s" % (a.gate, "|".join(GATES)))
    aimed = a.aimed_burst or None
    if aimed is not None and aimed not in names:
        raise Refused("aimed burst %r is not an engine of the fleet" % aimed)
    servers = []
    for i in range(n):
        w = num_or_ref(weights[i] or "1.0", "float", "FLEET_WEIGHTS")
        if isinstance(w, str):
            raise Refused("FLEET_WEIGHTS takes numbers only")
        servers.append({"name": names[i], "base_url": urls[i], "weight": w,
                        "all_miss_tokens_per_s": num_or_ref(rates[i], "float", "FLEET_ALL_MISS_TOKENS"),
                        "lambda_ref": num_or_ref(lrefs[i], "float", "FLEET_LAMBDA_REF"),
                        "n_cap": num_or_ref(caps[i], "int", "FLEET_N_CAP"),
                        "hardware": hw[i]})
    return {"servers": servers,
            "router": {"policy": a.policy, "rel_factor": float(a.rel_factor), "abs_gap_s": float(a.abs_gap_s)},
            "aimed_burst": aimed, "gate": a.gate}


def probe_serve(host: str, ports: Sequence[int], model: str, stop_file: str, max_s: float, ready_file: str) -> int:
    """One small HTTP listener per port on HOST (threads); /health answers 200, /v1/models lists MODEL as an engine does."""
    import os
    import socketserver
    import threading
    import time
    from http.server import BaseHTTPRequestHandler

    body_models = json.dumps({"object": "list", "data": [{"id": model, "object": "model", "owned_by": "fleet-probe"}]}).encode()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                b, code = b"ok (fleet network probe)", 200
            elif path == "/v1/models":
                b, code = body_models, 200
            else:
                b, code = b"not found", 404
            self.send_response(code)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, fmt, *args):  # one line per request on stdout: who reached which port
            print("probe %s:%s <- %s %s" % (host, self.server.server_address[1], self.client_address[0], fmt % args), flush=True)

    class S(socketserver.ThreadingTCPServer):
        allow_reuse_address = os.name != "nt"     # on Windows SO_REUSEADDR would let two listeners share a port
        daemon_threads = True

    servers = []
    bad = []
    for p in ports:
        try:
            servers.append(S((host, int(p)), H))
        except OSError as e:
            bad.append("%s:%s (%s)" % (host, p, e))
    if bad:
        for s in servers:
            s.server_close()
        print("probe: cannot listen on %s" % "; ".join(bad), file=sys.stderr, flush=True)
        return 1
    for s in servers:
        threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
    print("probe listening on %s ports %s" % (host, " ".join(str(p) for p in ports)), flush=True)
    if ready_file:
        with open(ready_file, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("listening %s %s\n" % (host, " ".join(str(p) for p in ports)))
    t0 = time.time()
    while not os.path.exists(stop_file) and time.time() - t0 < max_s:
        time.sleep(0.5)
    for s in servers:
        s.shutdown()
        s.server_close()
    print("probe stopped after %.0f s" % (time.time() - t0), flush=True)
    return 0


def margin(text: str, usable_mib: Optional[float], min_spare: float, gpus: Sequence[str]) -> List[Dict[str, Any]]:
    """Rows of ``nvidia-smi --query-gpu=index,name,memory.total,memory.used[,memory.free] --format=csv,noheader,nounits``.

    memory.total includes the driver's reserved memory (about 0.5 GiB), so total - used overstates the spare by about the size
    of the 512 MiB margin itself. The spare is therefore memory.free when the query gives it (capped by usable - used when a
    usable figure is known), else usable - used. With neither memory.free nor a usable figure the row is never margin_ok."""
    out = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 4:
            continue
        idx, name, total, used = [c.strip() for c in row[:4]]
        if gpus and idx not in gpus:
            continue
        try:
            t, u = float(total), float(used)
        except ValueError:
            continue
        free: Optional[float] = None
        if len(row) >= 5:
            try:
                free = float(row[4].strip())
            except ValueError:
                free = None
        base = usable_mib if usable_mib else t
        if free is not None:
            spare = min(free, base - u) if usable_mib else free
            known = True
        else:
            spare = base - u
            known = bool(usable_mib)
        out.append({"index": idx, "name": name, "total_mib": t, "usable_mib": base, "used_mib": u, "spare_mib": spare,
                    "margin_ok": known and spare >= min_spare})
    return out


def peak(text: str) -> Dict[str, float]:
    rd = csv.reader(io.StringIO(text))
    head = next(rd, None)
    if not head:
        return {}
    head = [h.strip().split(" ")[0] for h in head]
    if "index" not in head or "memory.used" not in head:
        return {}
    ii, iu = head.index("index"), head.index("memory.used")
    best: Dict[str, float] = {}
    for row in rd:
        if len(row) <= max(ii, iu):
            continue
        try:
            u = float(row[iu].strip().split(" ")[0])
        except ValueError:
            continue
        k = row[ii].strip()
        best[k] = max(best.get(k, 0.0), u)
    return best


def duration(cfg_path: str, sets: Sequence[str]) -> float:
    import yaml  # the generator environment has PyYAML
    with open(cfg_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    d = float((raw.get("run") or {}).get("duration_s", 0))
    for s in sets:
        k, _, v = s.partition("=")
        if k == "run.duration_s":
            d = float(yaml.safe_load(v))
    return d


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(newline="\n")  # the shell reads this output: no carriage return on Windows either
    except (AttributeError, ValueError):
        pass
    ap =argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs")
    r.add_argument("--file", required=True)
    r.add_argument("--mode", choices=["run", "calib"], required=True)
    r.add_argument("--engines", default="")
    p = sub.add_parser("plan")
    p.add_argument("--mode", choices=["smoke", "run", "calib"], required=True)
    p.add_argument("--file", default="")
    p.add_argument("--engines", default="")
    p.add_argument("--n-local", type=int, required=True)
    p.add_argument("--n-all", type=int, required=True)
    p.add_argument("--n-pools", type=int, default=0)
    for k, d in (("startup-allow-s", 600), ("stop-allow-s", 90), ("canary-allow-s", 150), ("gen-allow-s", 240), ("gap-s", 60),
                 ("burn-s", 85), ("margin-allow-s", 30), ("smoke-s", 600), ("fresh", 0), ("try-all", 1)):
        p.add_argument("--" + k, type=int, default=d)
    f = sub.add_parser("fleet")
    for k in ("names", "urls", "weights", "all-miss-tokens", "lambda-ref", "n-cap", "hardware", "hardware-default", "aimed-burst",
              "hardware-file"):
        f.add_argument("--" + k, default="")
    f.add_argument("--policy", default="sticky_weighted")
    f.add_argument("--rel-factor", default="2.0")
    f.add_argument("--abs-gap-s", default="30.0")
    f.add_argument("--gate", default="none")
    f.add_argument("--out", required=True)
    m = sub.add_parser("margin")
    m.add_argument("--smi-csv", required=True)
    m.add_argument("--usable-mib", default="")
    m.add_argument("--min-spare-mib", type=float, default=512.0)
    m.add_argument("--gpus", default="")
    m.add_argument("--names", default="")
    m.add_argument("--when", default="")
    m.add_argument("--out", required=True)
    k = sub.add_parser("peak")
    k.add_argument("--state-csv", required=True)
    du = sub.add_parser("duration")
    du.add_argument("--config", required=True)
    du.add_argument("--sets", default="")
    ps = sub.add_parser("probe-serve")
    ps.add_argument("--host", required=True)
    ps.add_argument("--ports", required=True)
    ps.add_argument("--model", required=True)
    ps.add_argument("--stop-file", required=True)
    ps.add_argument("--ready-file", default="")
    ps.add_argument("--max-s", type=float, default=7200.0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "runs":
            with open(a.file, encoding="utf-8") as fh:
                runs = parse_runs(fh.read(), a.mode, words(a.engines))
            for x in runs:
                print("\t".join([x["run"], x["config"], str(x["seed"]), x["arm"], str(x["planned_s"]), x["engine"] or "-", x["sets"] or "-"]))
            return 0
        if a.cmd == "plan":
            runs = []
            if a.mode != "smoke":
                with open(a.file, encoding="utf-8") as fh:
                    runs = parse_runs(fh.read(), a.mode, words(a.engines))
            print(plan_seconds(a.mode, a.n_local, a.n_all, runs, a))
            return 0
        if a.cmd == "fleet":
            blk = fleet_block(a)
            with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("# the fleet block of one run (SPEC Sec. 1.3), written by slurm/fleet_common.sh; JSON text, read as YAML\n")
                fh.write(json.dumps(blk, indent=2) + "\n")
            return 0
        if a.cmd == "margin":
            with open(a.smi_csv, encoding="utf-8") as fh:
                rows = margin(fh.read(), float(a.usable_mib) if a.usable_mib else None, a.min_spare_mib, words(a.gpus))
            names = words(a.names)
            gpus = words(a.gpus)
            bad = 0
            with open(a.out, "a", encoding="utf-8", newline="\n") as fh:
                for x in rows:
                    eng = names[gpus.index(x["index"])] if x["index"] in gpus and len(names) == len(gpus) else "-"
                    fh.write("\t".join([a.when or "-", eng, x["index"], x["name"], "%.0f" % x["total_mib"], "%.0f" % x["usable_mib"],
                                        "%.0f" % x["used_mib"], "%.0f" % x["spare_mib"], "yes" if x["margin_ok"] else "NO"]) + "\n")
                    bad += 0 if x["margin_ok"] else 1
            if gpus and len(rows) != len(gpus):
                print("margin: %d of %d GPUs found in the query" % (len(rows), len(gpus)), file=sys.stderr)
                return 1
            return 3 if bad else 0
        if a.cmd == "peak":
            with open(a.state_csv, encoding="utf-8") as fh:
                for idx, u in sorted(peak(fh.read()).items()):
                    print("%s\t%.0f" % (idx, u))
            return 0
        if a.cmd == "probe-serve":
            return probe_serve(a.host, [int(x) for x in words(a.ports)], a.model, a.stop_file, a.max_s, a.ready_file)
        if a.cmd == "duration":
            print("%g" % duration(a.config, words(a.sets)))
            return 0
    except Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
