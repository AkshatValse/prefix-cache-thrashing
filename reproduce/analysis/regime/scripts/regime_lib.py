"""Shared pieces of the operating-regime study (a MODEL study: the calibrated simulator in src/prefixmeta, driven through
scripts/drive.py by session arrivals whose intensity follows public LLM-serving arrival traces; not an engine test).

Everything that decides what a run is and how it is scored lives here, so that run_regime.py, tabulate.py and the
known-answer tests use one definition. PLAN_REGIME.md (one folder up) states the design in words; the constants below are
the plan's constants and must not be changed after the production manifest is written.

Inputs read: only the study's own derived 10-second count files (derived/*.csv, made by scripts/derive_counts.py from the
raw downloads); no raw file is read here.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent            # .../regime/scripts
STUDY = HERE.parent                               # .../regime
DERIVED = STUDY / "derived"

# ------------------------------------------------------------------ constants of the plan (PLAN_REGIME.md, Sec. 2 to 4)
BIN_S = 10.0                    # the derived count files' bin
WARMUP_S = 3600.0               # simulated from empty before scoring starts (not scored)
DAY_S = 86400.0                 # scored span of every run: one simulated day
HORIZON_S = WARMUP_S + DAY_S    # 90,000 s
WINDOW_S = 100.0                # the simulator's metric window (every prediction of the paper uses 100 s)
N_WARM_WIN = int(round(WARMUP_S / WINDOW_S))      # 36
N_DAY_WIN = int(round(DAY_S / WINDOW_S))          # 864
MIN_COUNT_PER_SMOOTH = 100.0    # smoothing rule: smallest odd number k of 10-s bins with k x (mean count per bin of the
                                # run's SCORED DAY) >= 100, chosen per (trace, offset): counting noise <= 10% at the day mean
HOURLY_BINS = 361               # the diurnal-only arm: a centred 3,610-s boxcar
BURSTGPT_MIN_DAY_ARRIVALS = 50000   # the fixed BurstGPT sub-row of R1 to R3: offsets whose scored day has >= 50,000 arrivals

# the simulator's own all-miss rate (sessions/s; SIMULATOR_NOTE.md Sec. 2, 3-seed means): the reference of every multiple
LAMBDA_MISS = {300000: 0.072187, 955757: 0.072037}
# the engine calibration's lambda_ref (for the conversion stated in the tables only)
LAMBDA_REF_ENGINE = {300000: 0.07153402100919228, 955757: 0.0717974}
# cache-on capacity, as multiples of LAMBDA_MISS (SIMULATOR_NOTE.md Sec. 2):
#   edge  = the highest multiple at which all 10 from-empty runs stayed good over 3,000 s (the operator's sizing figure)
#   peak  = the closed-loop peak mu(n) / LAMBDA_MISS (an optimistic upper bound, reported as a second utilisation column)
C_ON_EDGE = {300000: 2.0, 955757: 6.5}
C_ON_PEAK = {300000: 0.226 / LAMBDA_MISS[300000], 955757: 0.537 / LAMBDA_MISS[955757]}
CAP = {300000: 20, 955757: 64}  # the engine tests' client cap (sec3 / appG), a static FIFO session gate from t = 0
HEADROOMS = (0.30, 0.50, 0.70)  # mean load = (1 - headroom) x C_on
PEAK_UTIL_BINS = (0.0, 0.5, 0.7, 0.9, 1.1, 1.5, float("inf"))   # Table R5: peak-hour rate / C_ON_EDGE

# trap / good rules (drive.score_windows; the paper's rules on trailing windows)
STUCK_HIT_BELOW = 0.2
GOOD_HIT_ABOVE = 0.8
GOOD_BACKLOG_BELOW = 20.0
ALT_STUCK_SPAN_S = 1000.0       # labelled sensitivity of the trailing span (recomputed from stored series, no extra runs)

# the traces (derived count files); 'role' is how the plan uses each
TRACES = {
    "copilot": {"file": "copilot_sessions.csv", "role": "primary: agent-session arrivals (GitHub Copilot coding agent, 5 days)",
                "stride_s": 6 * 3600.0},
    "azure24_code": {"file": "azure24_code.csv", "role": "request arrivals, code service, strong daily cycle (7 days)",
                     "stride_s": 9 * 3600.0},
    "azure24_conv": {"file": "azure24_conv.csv", "role": "request arrivals, conversation service, smooth (7 days)",
                     "stride_s": 9 * 3600.0},
    "burstgpt": {"file": "burstgpt_12_all.csv", "role": "request arrivals, heavy-tailed (BurstGPT files 1+2, 121 days)",
                 "stride_s": 6 * 86400.0 + 3 * 3600.0},
}
N_OFFSETS = 16                  # offsets per trace: o_j = j * stride_s, j = 0..15 (all fit: o_15 + HORIZON_S <= span)

_TRACE_CACHE: Dict[str, Dict[str, Any]] = {}


# ------------------------------------------------------------------ traces
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_counts(path: Path) -> np.ndarray:
    """10-second counts of a derived file; checks that the windows are dense and start at 0, and that the row count and the
    count sum equal n_windows and n_arrivals of the file's meta.json (the start check alone is too coarse late in long traces)."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"{path}: expected two columns")
    meta = json.loads(Path(str(path) + ".meta.json").read_text(encoding="utf-8"))
    if int(meta["n_windows"]) != a.shape[0]:
        raise ValueError(f"{path}: {a.shape[0]} rows, meta n_windows {meta['n_windows']}")
    if int(meta["n_arrivals"]) != int(round(a[:, 1].sum())):
        raise ValueError(f"{path}: count sum {a[:, 1].sum():.0f}, meta n_arrivals {meta['n_arrivals']}")
    st = a[:, 0]
    # the window starts are printed with 6 significant digits (1e+07 style above 10^6 s), so the check is that row i
    # starts at 10 i within that print precision; the count of row i is then the count of bin i
    expect = BIN_S * np.arange(st.size)
    if st[0] != 0.0 or np.any(np.abs(st - expect) > 1e-5 * np.maximum(expect, 1.0) + 1e-9):
        raise ValueError(f"{path}: windows are not dense 10-s bins from 0")
    c = a[:, 1]
    if np.any(c < 0) or np.any(c != np.round(c)):
        raise ValueError(f"{path}: counts must be non-negative integers")
    return c


def smooth_bins_for(mean_per_bin: float) -> int:
    """The plan's smoothing width: the smallest ODD number k of 10-s bins with k * mean_per_bin >= 100 (so the counting noise
    of the trace itself is at most 10% of the intensity at that mean); 1 means no smoothing. Applied with the mean count per
    bin of each run's SCORED DAY (segment_info), not the whole trace's mean."""
    if not mean_per_bin > 0:
        raise ValueError("mean count per bin must be positive")
    k = max(1, int(math.ceil(MIN_COUNT_PER_SMOOTH / mean_per_bin - 1e-12)))
    return k if k % 2 == 1 else k + 1


def boxcar_segment(c: np.ndarray, o: int, nb: int, k: int) -> np.ndarray:
    """boxcar(c, k)[o:o + nb] computed on the bins it needs only (identical values: the window of bin i is
    [max(0, i - h), min(n, i + h + 1)) in both)."""
    h = k // 2
    lo, hi = max(0, o - h), min(c.size, o + nb + h)
    return boxcar(c[lo:hi], k)[o - lo:o - lo + nb]


def segment_info(name: str, offset_idx: int) -> Dict[str, Any]:
    """Per (trace, offset): arrivals and mean count per bin of the scored day, the smoothing width k of the primary and global
    arms (smooth_bins_for of the day's mean) and the relative counting noise 1/sqrt(k x day mean) at the day's mean."""
    t = trace(name)
    o = t["offset_bins"][offset_idx]
    nb = int(round(HORIZON_S / BIN_S))
    nw = int(round(WARMUP_S / BIN_S))
    day = t["counts"][o + nw:o + nb]
    m = float(day.mean())
    k = smooth_bins_for(m)
    return {"trace": name, "offset_idx": int(offset_idx), "offset_s": o * BIN_S, "day_arrivals": int(day.sum()),
            "day_mean_per_bin": m, "day_mean_over_trace_mean": m / t["mean_per_bin"], "smooth_bins": k,
            "rel_noise_at_day_mean": 1.0 / math.sqrt(k * m),
            "zero_bin_fraction_day": float(np.mean(day == 0))}


def segment_table(names: Sequence[str]) -> List[Dict[str, Any]]:
    return [segment_info(n, j) for n in names for j in range(len(trace(n)["offset_bins"]))]


def boxcar(c: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average over k (odd) bins; near the trace ends the average is over the bins that exist."""
    if k == 1:
        return c.astype(float).copy()
    h = k // 2
    cs = np.concatenate([[0.0], np.cumsum(c, dtype=float)])
    i = np.arange(c.size)
    lo = np.maximum(0, i - h)
    hi = np.minimum(c.size, i + h + 1)
    return (cs[hi] - cs[lo]) / (hi - lo)


def trace(name: str) -> Dict[str, Any]:
    """Counts, the hourly intensity (per 10-s bin) and offsets of a trace (cached per process). The primary intensity is
    smoothed per offset (segment_info / trace_pieces)."""
    if name in _TRACE_CACHE:
        return _TRACE_CACHE[name]
    spec = TRACES[name]
    path = DERIVED / spec["file"]
    c = load_counts(path)
    mean_bin = float(c.mean())
    nb_run = int(round(HORIZON_S / BIN_S))
    stride_b = int(round(spec["stride_s"] / BIN_S))
    offsets = [j * stride_b for j in range(N_OFFSETS)]
    if offsets[-1] + nb_run > c.size:
        raise ValueError(f"{name}: offset {offsets[-1]} + run does not fit in {c.size} bins")
    t = {"name": name, "path": str(path), "counts": c, "mean_per_bin": mean_bin, "mean_rate": mean_bin / BIN_S,
         "x_hourly": boxcar(c, HOURLY_BINS), "offset_bins": offsets, "n_bins": int(c.size)}
    _TRACE_CACHE[name] = t
    return t


# ------------------------------------------------------------------ schedules
def level_rate(pool: int, level: float) -> float:
    return float(level) * LAMBDA_MISS[int(pool)]


def trace_pieces(name: str, offset_idx: int, pool: int, level: float, arm: str) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
    """Piecewise-constant rate (10-s pieces) of run (trace, offset, pool, level, arm) on [0, HORIZON_S).
    arm 'primary': intensity = the trace's counts smoothed over k bins, k = smooth_bins_for(mean count per bin of THIS run's
                   scored day) (segment_info), scaled so that the mean over the SCORED day [WARMUP_S, HORIZON_S) equals
                   level x LAMBDA_MISS[pool] (the warm-up hour uses the same scale);
    arm 'hourly':  the same with a 3,610-s boxcar (the trace's slow shape only);
    arm 'global':  the primary intensity (same k) scaled so that the WHOLE trace's mean count equals the level (day-to-day
                   level kept)."""
    if arm not in ("primary", "hourly", "global"):
        raise ValueError(f"arm {arm!r} has no pieces")
    t = trace(name)
    o = t["offset_bins"][offset_idx]
    nb = int(round(HORIZON_S / BIN_S))
    nw = int(round(WARMUP_S / BIN_S))
    seg = segment_info(name, offset_idx)
    if arm == "hourly":
        k = HOURLY_BINS
        x = t["x_hourly"][o:o + nb]
    else:
        k = seg["smooth_bins"]
        x = boxcar_segment(t["counts"], o, nb, k)
    target = level_rate(pool, level)
    if arm in ("primary", "hourly"):
        m = float(x[nw:].mean()) / BIN_S
    else:
        m = float(t["counts"].mean()) / BIN_S
    if m <= 0:
        raise ValueError(f"{name} offset {offset_idx}: zero mean")
    scale = target / m
    rates = scale * x / BIN_S
    pieces = [(i * BIN_S, float(rates[i])) for i in range(nb)]
    info = {"offset_s": o * BIN_S, "scale": scale, "trace_mean_scored_per_s": float(x[nw:].mean()) / BIN_S,
            "sched_mean_scored": float(rates[nw:].mean()), "sched_max": float(rates.max()), "sched_min": float(rates.min()),
            "smooth_bins": k, "day_arrivals": seg["day_arrivals"],
            "rel_noise_at_day_mean": 1.0 / math.sqrt(k * seg["day_mean_per_bin"])}
    return pieces, info


def thinned_arrivals(name: str, offset_idx: int, pool: int, level: float, seed: int) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Arm 'thinned': each 10-s bin's RAW count is thinned binomially with p = level x LAMBDA_MISS x DAY_S / (raw arrivals in
    the scored day) and the kept arrivals are placed uniformly in their bin. Keeps the trace's own clustering at 10 s and
    above (diluted by p) instead of smoothing it. Uniforms from child 5 of SeedSequence(seed) (children 0 to 4 belong to the
    simulator and the driver). Returns (None, info) when p > 1 (the trace has too few arrivals for that level): such a run is
    recorded as infeasible, not run."""
    t = trace(name)
    o = t["offset_bins"][offset_idx]
    nb = int(round(HORIZON_S / BIN_S))
    nw = int(round(WARMUP_S / BIN_S))
    c = t["counts"][o:o + nb].astype(np.int64)
    n_day = int(c[nw:].sum())
    p = level_rate(pool, level) * DAY_S / n_day if n_day > 0 else float("inf")
    info = {"offset_s": o * BIN_S, "p_thin": p, "trace_mean_scored_per_s": n_day / DAY_S}
    if not (p <= 1.0):
        return None, info
    rng = np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(6)[5])
    kept = rng.binomial(c, p)
    pos = rng.random(int(kept.sum()))
    starts = np.repeat(np.arange(nb, dtype=float) * BIN_S, kept)
    times = np.sort(starts + pos * BIN_S)
    times = times[times < HORIZON_S]
    info["n_kept"] = int(times.size)
    return times, info


# ------------------------------------------------------------------ per-run metrics (from the driver's window rows)
def compact_series(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What is stored per run: enough to recompute every metric and the trailing-span sensitivity."""
    def r(v, nd):
        return None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), nd)
    return {
        "state": "".join({"trapped": "T", "good": "G", "between": "B"}[w["state"]] for w in rows),
        "arrivals": [int(w["arrivals"]) for w in rows],
        "admitted": [int(w["admitted"]) for w in rows],
        "followups": [int(w["followups"]) for w in rows],
        "hits": [int(w["hits"]) for w in rows],
        "backlog_mean": [r(w["backlog_mean"], 2) for w in rows],
        "gate_mean": [r(w["gate_mean"], 2) for w in rows],
        "in_system_end": [int(w["in_system_end"]) for w in rows],
        "first_wait_mean_s": [r(w["first_wait_mean_s"], 2) for w in rows],
        "sessions_done": [int(w["sessions_done"]) for w in rows],
        "fu_hit_3000": [r(w["fu_hit_3000"], 4) for w in rows],
    }


def states_from_series(s: Dict[str, Any], stuck_span_s: float, min_followups: int = 20) -> str:
    """Recompute the state string from stored counts with another trailing stuck span (the good rule is unchanged)."""
    hits = np.array(s["hits"], float)
    fus = np.array(s["followups"], float)
    adm = np.array(s["admitted"], float)
    blog = np.array([np.nan if v is None else v for v in s["backlog_mean"]], float)
    n_st = max(1, int(round(stuck_span_s / WINDOW_S)))
    n_gd = max(1, int(round(300.0 / WINDOW_S)))
    out = []
    for k in range(hits.size):
        a = max(0, k - n_st + 1)
        f3 = fus[a:k + 1].sum()
        fu3 = hits[a:k + 1].sum() / f3 if f3 >= min_followups else float("nan")
        b = max(0, k - n_gd + 1)
        ad = adm[b:k + 1].sum()
        h3 = hits[b:k + 1].sum() / ad if ad > 0 else float("nan")
        bl = float(np.nanmean(blog[b:k + 1])) if np.any(~np.isnan(blog[b:k + 1])) else float("nan")
        if fu3 < STUCK_HIT_BELOW:
            out.append("T")
        elif h3 > GOOD_HIT_ABOVE and bl < GOOD_BACKLOG_BELOW:
            out.append("G")
        else:
            out.append("B")
    return "".join(out)


def run_metrics(s: Dict[str, Any], pool: int, state: Optional[str] = None) -> Dict[str, Any]:
    """The reported per-run quantities (PLAN_REGIME.md Sec. 5) over the scored day (windows N_WARM_WIN .. end).
    Times are measured from the start of the scored day."""
    st = state if state is not None else s["state"]
    lam = LAMBDA_MISS[int(pool)]
    n = len(st)
    if n != N_WARM_WIN + N_DAY_WIN:
        raise ValueError(f"expected {N_WARM_WIN + N_DAY_WIN} windows, got {n}")
    day = st[N_WARM_WIN:]
    trapped = np.array([c == "T" for c in day])
    arr = np.array(s["arrivals"], float)
    k0 = N_WARM_WIN
    # episodes: maximal runs of trapped windows within the scored day
    eps = []
    k = 0
    while k < N_DAY_WIN:
        if trapped[k]:
            j = k
            while j + 1 < N_DAY_WIN and trapped[j + 1]:
                j += 1
            inherited = (k == 0 and st[k0 - 1] == "T")
            exited = j < N_DAY_WIN - 1
            ab = k0 + k                                  # absolute window index of the entry
            ae = k0 + j + 1                              # absolute index of the first window after the episode
            pre_in = arr[max(0, ab - 30):ab]             # 3,000 s before the entry window
            pre_out = arr[max(0, ae - 30):ae]            # 3,000 s before the first non-trapped window
            eps.append({"start_s": k * WINDOW_S, "end_s": (j + 1) * WINDOW_S, "dur_s": (j - k + 1) * WINDOW_S,
                        "inherited": bool(inherited), "exited": bool(exited),
                        "rate_before_entry_x": (float(pre_in.sum()) / (pre_in.size * WINDOW_S) / lam) if pre_in.size else None,
                        "rate_before_exit_x": (float(pre_out.sum()) / (pre_out.size * WINDOW_S) / lam) if exited else None})
            k = j + 1
        else:
            k += 1
    entries = [e for e in eps if not e["inherited"]]
    first = next((e for e in eps), None)
    fu = np.array(s["followups"][k0:], float)
    hi = np.array(s["hits"][k0:], float)
    adm = np.array(s["admitted"][k0:], float)
    first_adm = adm - fu
    fw = np.array([np.nan if v is None else v for v in s["first_wait_mean_s"][k0:]], float)
    okw = (first_adm > 0) & ~np.isnan(fw)
    wait_mean = float((fw[okw] * first_adm[okw]).sum() / first_adm[okw].sum()) if okw.any() else float("nan")
    wait_p95_win = float(np.percentile(fw[okw], 95)) if okw.any() else float("nan")
    done = np.array(s["sessions_done"][k0:], float)
    ins = np.array(s["in_system_end"], float)
    return {
        "frac_trapped": float(trapped.mean()),
        "frac_good": float(np.mean([c == "G" for c in day])),
        "any_trap": bool(len(eps) > 0),
        "trapped_at_start": bool(len(eps) > 0 and eps[0]["inherited"]),
        "t_first_trap_s": (first["start_s"] + WINDOW_S) if first is not None else None,   # end of the first trapped window
        "n_entries": len(entries),
        "n_episodes": len(eps),
        "n_exited": int(sum(e["exited"] for e in eps)),
        "episodes": eps,
        "fu_hit_day": float(hi.sum() / fu.sum()) if fu.sum() > 0 else float("nan"),
        "wait_first_mean_s": wait_mean,
        "wait_first_p95win_s": wait_p95_win,
        "done_per_h": float(done.sum() / (DAY_S / 3600.0)),
        "arrivals_per_h": float(arr[k0:].sum() / (DAY_S / 3600.0)),
        "in_system_end": float(ins[-1]),
        "in_system_max": float(ins[k0:].max()),
        "mean_rate_x": float(arr[k0:].sum() / DAY_S / lam),
        # the largest arrival rate over any 3,600 s (36 consecutive windows) of the scored day, as a multiple of the
        # all-miss rate: the figure an operator who sizes for the peak hour would use (realised arrivals)
        "peak_hour_x": float(np.convolve(arr[k0:], np.ones(36), mode="valid").max() / 3600.0 / lam),
    }


def write_json_gz(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    tmp.replace(path)


def read_json_gz(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
