"""Describe the burstiness of the derived per-10-second arrival counts.

    python -I describe_traces.py DERIVED_DIR OUT.md

Reads every *.csv in DERIVED_DIR that has a sidecar *.csv.meta.json (written by derive_counts.py) and
writes the tables to OUT.md. Counts are non-overlapping blocks of the 10-second windows; the last
incomplete block is dropped. A statistic that needs a window longer than a twentieth of the trace is
reported as n/a.
"""
import csv
import json
import os
import sys

import numpy as np

WINS = [("10 s", 10), ("1 min", 60), ("10 min", 600), ("1 h", 3600)]
FACT = [1.25, 1.5, 2.0, 3.0]
MIN_BLOCKS = 20


def load(path):
    with open(path) as fh:
        r = csv.reader(fh)
        next(r)
        c = np.array([int(row[1]) for row in r], dtype=np.float64)
    return c[:-1] if len(c) > 1 else c  # drop the last, partial window


def blocks(c, k):
    n = len(c) // k
    return c[: n * k].reshape(n, k).sum(axis=1) if n else np.zeros(0)


def idc(b):
    m = b.mean()
    return b.var(ddof=1) / m if m > 0 else float("nan")


def fmt(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else ("%.*f" % (nd, x))


def describe(name, path):
    meta = json.load(open(path + ".meta.json"))
    c = load(path)
    dur = len(c) * 10.0
    total = c.sum()
    out = dict(name=name, n=int(total), dur=dur, rate=total / dur, meta=meta)
    stat = {}
    for lab, s in WINS:
        b = blocks(c, s // 10)
        if len(b) >= MIN_BLOCKS and b.mean() > 0:
            stat[lab] = (idc(b), b.max() / b.mean(), len(b))
        else:
            stat[lab] = (None, None, len(b))
    out["stat"] = stat
    # daily cycle: hour-of-day profile (clock of the trace origin)
    daily = None
    if dur >= 2 * 86400:
        o = meta.get("origin_utc")
        if o:
            import datetime
            t0 = datetime.datetime.fromisoformat(o)
            off = t0.hour * 3600 + t0.minute * 60 + t0.second
        else:
            # BurstGPT: raw time is seconds from 0:00 of day 1 (local time of the site)
            off = meta["origin_raw_seconds"] % 86400.0
        h = blocks(c, 360)
        hod = ((np.arange(len(h)) * 3600.0 + off) // 3600).astype(int) % 24
        prof = np.array([h[hod == k].mean() if (hod == k).any() else np.nan for k in range(24)])
        daily = (np.nanmax(prof) / np.nanmean(prof), int(np.nanargmax(prof)), np.nanmin(prof) / np.nanmean(prof))
    out["daily"] = daily
    # fraction of time above multiples of the trace mean
    frac = {}
    for lab, s in (("1 min", 60), ("10 min", 600)):
        b = blocks(c, s // 10)
        if len(b) >= MIN_BLOCKS:
            m = c.mean() * (s / 10.0)
            frac[lab] = [float((b > f * m).mean()) for f in FACT]
        else:
            frac[lab] = None
    out["frac"] = frac
    # rate against the trailing hour (what an autoscaler that tracks the last hour sees)
    trail = {}
    if len(c) >= 2 * 360:
        cs = np.concatenate([[0.0], np.cumsum(c)])
        for lab, s in (("1 min", 60), ("10 min", 600)):
            k = s // 10
            idx = np.arange(360 + k, (len(c) // k) * k + 1, k)  # block ends, with one full hour before the block
            cur = (cs[idx] - cs[idx - k]) / k
            prev = (cs[idx - k] - cs[idx - k - 360]) / 360.0
            ok = prev > 0
            r = cur[ok] / prev[ok]
            trail[lab] = [float((r > f).mean()) for f in FACT] if len(r) >= MIN_BLOCKS else None
    out["trail"] = trail
    return out


def main():
    ddir, outp = sys.argv[1], sys.argv[2]
    rows = []
    for fn in sorted(os.listdir(ddir)):
        p = os.path.join(ddir, fn)
        if fn.endswith(".csv") and os.path.exists(p + ".meta.json"):
            rows.append(describe(fn[:-4], p))
    L = []
    L.append("# Trace statistics (arrival shape only)\n")
    L.append("Computed by scripts/describe_traces.py from the per-10-second counts in this folder. "
             "Blocks are non-overlapping; the last partial window is dropped; n/a means fewer than "
             "%d blocks. IDC = variance / mean of the block counts (1 for a Poisson process at any window; "
             "at 10 min and 1 h it also carries the daily cycle, since the counts are not detrended). "
             "The threshold fractions use the mean of the whole trace, so a trace that spans a weekend or a daily cycle "
             "shows part of that structure as exceedance; when the mean count per window is below about 5, "
             "the fractions mostly reflect that counts are integers (one arrival is already several times the mean).\n" % MIN_BLOCKS)
    L.append("## Size and mean rate\n")
    L.append("| trace | requests | span (h) | mean rate (req/s) | mean per 10 s |")
    L.append("|---|---:|---:|---:|---:|")
    for o in rows:
        L.append("| %s | %d | %s | %s | %s |" % (o["name"], o["n"], fmt(o["dur"] / 3600, 2), fmt(o["rate"], 4), fmt(o["rate"] * 10, 2)))
    L.append("\n## Index of dispersion of counts, and peak-to-mean ratio of the window count\n")
    L.append("| trace | " + " | ".join("IDC %s" % l for l, _ in WINS) + " | " + " | ".join("peak/mean %s" % l for l, _ in WINS) + " |")
    L.append("|---|" + "---:|" * 8)
    for o in rows:
        s = o["stat"]
        L.append("| %s | " % o["name"] + " | ".join(fmt(s[l][0], 1) for l, _ in WINS) + " | " + " | ".join(fmt(s[l][1], 2) for l, _ in WINS) + " |")
    L.append("\n## Daily cycle (hour-of-day profile, clock of the trace: UTC unless noted)\n")
    L.append("| trace | peak hour / mean | peak hour | trough hour / mean |")
    L.append("|---|---:|---:|---:|")
    for o in rows:
        d = o["daily"]
        L.append("| %s | %s | %s | %s |" % (o["name"], fmt(d[0]) if d else "n/a (span under 2 days)", d[1] if d else "n/a", fmt(d[2]) if d else "n/a"))
    L.append("\n## Fraction of time the window rate exceeds a multiple of the trace mean\n")
    L.append("| trace | window | " + " | ".join("> %gx" % f for f in FACT) + " |")
    L.append("|---|---|" + "---:|" * len(FACT))
    for o in rows:
        for lab in ("1 min", "10 min"):
            f = o["frac"][lab]
            L.append("| %s | %s | " % (o["name"], lab) + (" | ".join(fmt(x, 4) for x in f) if f else " | ".join(["n/a"] * len(FACT))) + " |")
    L.append("\n## Fraction of time the window rate exceeds a multiple of the trailing-hour rate\n")
    L.append("The window's rate divided by the mean rate of the 1 h that ended when the window began "
             "(what an autoscaler that tracks the last hour would have seen). Needs a trace of at least 2 h.\n")
    L.append("| trace | window | " + " | ".join("> %gx" % f for f in FACT) + " |")
    L.append("|---|---|" + "---:|" * len(FACT))
    for o in rows:
        for lab in ("1 min", "10 min"):
            f = o["trail"].get(lab) if o["trail"] else None
            L.append("| %s | %s | " % (o["name"], lab) + (" | ".join(fmt(x, 4) for x in f) if f else " | ".join(["n/a"] * len(FACT))) + " |")
    with open(outp, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", outp, len(rows), "traces")


if __name__ == "__main__":
    main()
