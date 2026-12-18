"""Derive per-window arrival counts from a raw request trace.

Run with the isolated flag; the raw file is untrusted data and is only parsed, never executed:

    python -I derive_counts.py RAW [RAW ...] --time-col COL [--group-col COL] [--filter COL=VAL]
        [--time-unit s|ms|us|iso] [--window 10] [--reduce-min] [--jobs 4] --out PATH

Inputs: .csv, .csv.gz, .jsonl, .jsonl.gz, .parquet, .tar.gz (members .jsonl or .jsonl.gz).
COL for jsonl may be a dotted path; a segment ending in [] iterates a list, e.g.
    turns[].llm_calls[].timestamp
and a segment name[k=v] iterates the list and keeps the items whose field k equals v, e.g.
    turns[].llm_calls[initiator_type=user].timestamp
--reduce-min keeps one arrival per input record (the smallest value found in it), for example a
session start from the times of its calls.
--group-col splits the output by that column; PATH must then contain {group}.
Output CSV: window_start_s,count. Window starts are seconds from the origin (the earliest arrival over
all inputs); every window up to the last arrival is listed, empty ones with count 0.
A sidecar PATH.meta.json records the number of arrivals, the span, the origin (in raw units and as an
ISO time when the unit is a calendar time) and the parameters.
"""
import argparse
import csv
import gzip
import io
import json
import os
import re
import sys
import tarfile
from multiprocessing import Pool

import numpy as np


def _open_text(path):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


_PRED = re.compile(r"^(\w*)\[(\w+)=([^\]]*)\]$")


def _walk(obj, parts):
    """Yield the values reached by a dotted path in which a segment ending in [] iterates a list."""
    if not parts:
        yield obj
        return
    seg, rest = parts[0], parts[1:]
    m = _PRED.match(seg)
    if m:  # name[k=v]: iterate the list, keep the items whose field k equals v
        key, k, v = m.groups()
        if key:
            if not isinstance(obj, dict) or key not in obj:
                return
            obj = obj[key]
        if isinstance(obj, list):
            for x in obj:
                if isinstance(x, dict) and str(x.get(k)) == v:
                    yield from _walk(x, rest)
        return
    it = seg.endswith("[]")
    key = seg[:-2] if it else seg
    if key:
        if not isinstance(obj, dict) or key not in obj:
            return
        obj = obj[key]
    if it:
        if not isinstance(obj, list):
            return
        for x in obj:
            yield from _walk(x, rest)
    else:
        yield from _walk(obj, rest)


def _iter_jsonl(fh, a):
    parts = a["time_col"].split(".")
    gparts = a["group_col"].split(".") if a["group_col"] else None
    flt = a["filter"]
    for line in fh:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if flt:
            fk, fv = flt
            vals = list(_walk(rec, fk.split(".")))
            if not vals or str(vals[0]) != fv:
                continue
        times = [v for v in _walk(rec, parts) if v is not None]
        if not times:
            continue
        g = None
        if gparts:
            gv = list(_walk(rec, gparts))
            g = str(gv[0]) if gv else "NA"
        if a["reduce_min"]:
            times = [min(times)] if isinstance(times[0], (int, float)) else [min(times)]
        for t in times:
            yield t, g


def _to_seconds(vals, unit):
    if unit == "iso":
        import pandas as pd
        s = pd.to_datetime(pd.Series(vals), utc=True, errors="coerce", format="ISO8601")
        s = s.dropna()
        return (s - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(np.float64)
    arr = np.asarray(vals, dtype=np.float64)
    return arr / {"s": 1.0, "ms": 1e3, "us": 1e6}[unit]


def _load_one(task):
    path, a = task
    groups = {}

    def add(g, vals):
        groups.setdefault(g, []).append(vals)

    low = path.lower()
    if low.endswith(".csv") or low.endswith(".csv.gz"):
        import pandas as pd
        cols = [a["time_col"]] + ([a["group_col"]] if a["group_col"] else [])
        fcol = a["filter"][0] if a["filter"] else None
        if fcol and fcol not in cols:
            cols.append(fcol)
        df = pd.read_csv(path, usecols=cols)
        if fcol:
            df = df[df[fcol].astype(str) == a["filter"][1]]
        if a["group_col"]:
            for g, sub in df.groupby(a["group_col"]):
                add(str(g), _to_seconds(sub[a["time_col"]].tolist() if a["time_unit"] == "iso" else sub[a["time_col"]].to_numpy(), a["time_unit"]))
        else:
            col = df[a["time_col"]]
            add(None, _to_seconds(col.tolist() if a["time_unit"] == "iso" else col.to_numpy(), a["time_unit"]))
    elif low.endswith(".parquet"):
        import pyarrow.parquet as pq
        cols = [a["time_col"]] + ([a["group_col"]] if a["group_col"] else [])
        fcol = a["filter"][0] if a["filter"] else None
        if fcol and fcol not in cols:
            cols.append(fcol)
        df = pq.read_table(path, columns=cols).to_pandas()
        if fcol:
            df = df[df[fcol].astype(str) == a["filter"][1]]
        if a["group_col"]:
            for g, sub in df.groupby(a["group_col"]):
                add(str(g), _to_seconds(sub[a["time_col"]].to_numpy(), a["time_unit"]))
        else:
            add(None, _to_seconds(df[a["time_col"]].to_numpy(), a["time_unit"]))
    elif low.endswith(".jsonl") or low.endswith(".jsonl.gz"):
        with _open_text(path) as fh:
            tmp = {}
            for t, g in _iter_jsonl(fh, a):
                tmp.setdefault(g, []).append(t)
        for g, v in tmp.items():
            add(g, _to_seconds(v, a["time_unit"]))
    elif low.endswith(".tar.gz") or low.endswith(".tgz"):
        tmp = {}
        with tarfile.open(path, "r:gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                n = m.name.lower()
                if not (n.endswith(".jsonl") or n.endswith(".jsonl.gz")):
                    continue
                raw = tf.extractfile(m)
                if n.endswith(".gz"):
                    raw = gzip.open(raw, "rb")
                fh = io.TextIOWrapper(raw, encoding="utf-8")
                for t, g in _iter_jsonl(fh, a):
                    tmp.setdefault(g, []).append(t)
        for g, v in tmp.items():
            add(g, _to_seconds(v, a["time_unit"]))
    else:
        raise SystemExit("unsupported input type: " + path)
    return {g: np.concatenate(v) for g, v in groups.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", nargs="+")
    p.add_argument("--time-col", required=True)
    p.add_argument("--group-col")
    p.add_argument("--filter", help="COL=VAL, keep rows whose COL equals VAL")
    p.add_argument("--time-unit", default="s", choices=["s", "ms", "us", "iso"])
    p.add_argument("--window", type=float, default=10.0)
    p.add_argument("--reduce-min", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--clip", nargs=2, metavar=("START", "END"),
                   help="UTC ISO bounds [START, END); arrivals outside are dropped (and counted in the meta file); origin = START")
    p.add_argument("--out", required=True)
    ns = p.parse_args()
    if ns.jobs > 5:
        raise SystemExit("at most half of the cores: --jobs <= 5")
    a = dict(time_col=ns.time_col, group_col=ns.group_col, time_unit=ns.time_unit,
             reduce_min=ns.reduce_min, filter=tuple(ns.filter.split("=", 1)) if ns.filter else None)
    if ns.group_col and "{group}" not in ns.out:
        raise SystemExit("--out must contain {group} with --group-col")
    tasks = [(f, a) for f in ns.raw]
    if ns.jobs > 1 and len(tasks) > 1:
        with Pool(min(ns.jobs, len(tasks))) as pool:
            parts = pool.map(_load_one, tasks, chunksize=1)
    else:
        parts = [_load_one(t) for t in tasks]
    merged = {}
    for d in parts:
        for g, v in d.items():
            merged.setdefault(g, []).append(v)
    merged = {g: np.sort(np.concatenate(v)) for g, v in merged.items()}
    dropped = {}
    if ns.clip:
        import pandas as pd
        lo, hi = [(pd.Timestamp(x, tz="UTC") - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds() for x in ns.clip]
        for g in list(merged):
            t = merged[g]
            keep = (t >= lo) & (t < hi)
            dropped[g] = int((~keep).sum())
            merged[g] = t[keep]
        origin = lo
    else:
        origin = min(float(v[0]) for v in merged.values() if len(v))
    for g, t in merged.items():
        t = t[np.isfinite(t)]
        rel = t - origin
        nwin = int(np.floor(rel.max() / ns.window)) + 1 if len(rel) else 0
        counts = np.bincount(np.floor(rel / ns.window).astype(np.int64), minlength=nwin) if len(rel) else np.zeros(0, int)
        out = ns.out.replace("{group}", re.sub(r"[^A-Za-z0-9._-]+", "_", g)) if g is not None else ns.out
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["window_start_s", "count"])
            for i, c in enumerate(counts):
                w.writerow([("%g" % (i * ns.window)), int(c)])
        meta = dict(group=g, n_arrivals=int(len(t)), span_s=float(rel.max()) if len(rel) else 0.0,
                    window_s=ns.window, n_windows=int(nwin), origin_raw_seconds=origin,
                    inputs=[os.path.basename(f) for f in ns.raw], params={k: v for k, v in a.items()},
                    clip=ns.clip, n_dropped_outside_clip=dropped.get(g, 0))
        if ns.time_unit == "iso" or origin > 1e9:
            import datetime
            meta["origin_utc"] = datetime.datetime.fromtimestamp(origin, datetime.timezone.utc).isoformat()
        with open(out + ".meta.json", "w") as fh:
            json.dump(meta, fh, indent=1)
        print("wrote", out, meta["n_arrivals"], "arrivals,", nwin, "windows", file=sys.stderr)


if __name__ == "__main__":
    main()
