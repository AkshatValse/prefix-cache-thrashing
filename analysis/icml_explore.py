"""Summaries of the EXPLORATORY runs (X1 synchronous rollout batch, X2 weight-update resets) of the ICML follow-up.

  python -m analysis.icml_explore run-table --run-dirs RUN [RUN ...] --out DIR [--bin-s 60] [--pre-s 300]
         [--recovery-frac 0.8] [--min-followups 5] [--baseline-floor 0.5] [--warmup-s 0] [--window-end-s T] [--params FILE]
         [--refuse-mixed-hardware]

Writes into ``DIR`` (created if missing):

* ``runs.csv``                 one row per run (columns below);
* ``bins/<cell>__<run>.csv``   per run, the follow-up hit fraction and the rates in ``--bin-s`` second bins (the last bin may be
                               partial: ``width_s`` says how long it is);
* ``resets/<cell>__<run>.csv`` per run with ``workload.context_reset``, one row per reset: the BASELINE follow-up hit fraction
                               (below), in each ``--bin-s`` bin after it (up to the next reset or the run end; only bins that lie
                               fully inside) the hit fraction of the turns SENT at or after the reset, and ``recovery_s``;
* ``meta.json``                the arguments and the run dirs.

Definitions (all reuse :mod:`analysis.load` and :func:`analysis.windows._prepare_requests`, i.e. the repo's own parsing):

* a request belongs to the bin / window of its COMPLETION time; only ``status == ok`` requests count;
* a *follow-up* is a turn >= 2; it is a *hit* when cached_tokens / prompt_tokens > ``windows.cached_frac_threshold`` (0.5) of
  ``configs/agentload_analysis.yaml``; ``followup_hit_frac`` = hits / follow-ups (NaN when the engine reports no cached counts);
* ``followup_token_hit`` = sum(cached) / sum(prompt) over follow-ups;
* the window of the whole-run figures is ``[warmup_s, window_end]`` with window_end = ``drained_at_s`` for a drained run, else
  ``--window-end-s`` if given, else the run's ``t_end_s``;
* ``completion_rate_per_s`` = sessions with status completed and t_end in the window / window length;
* ``prompt_tok_per_s`` / ``uncached_prompt_tok_per_s`` = sum of prompt (resp. prompt - cached) tokens of the window's requests /
  window length;
* ``gate_wait_mean_s`` = mean ``gate_wait_s`` over sessions that were admitted (0 without a gate);
* ``makespan_s`` = ``drained_at_s`` of a run with ``run.end_when_drained`` that drained AND finished its whole plan (no abort
  reason, ``sessions_completed`` = planned sessions, no request error); NaN otherwise. ``makespan_status``: ``ok`` | ``censored``
  (not drained: cut by ``duration_s`` at ``run_end_s``) | ``incomplete`` (drained, but sessions failed, requests errored or the
  run aborted: ``drained_at_s`` is then NOT a makespan);
* ``config_digest`` = first 12 hex of the sha256 of the canonical effective config WITHOUT the volatile keys server.base_url,
  workload.content_salt, meta.* and output.* (so two runs that differ only in port, salt, label or output name agree);
* ``hardware``, ``kv_pool_tokens`` (the engine's max_total_num_tokens, recorded by the job in meta.notes; NaN when unknown) and
  ``hw_pool_mixed`` (true on every row when the table mixes GPU strings or pool sizes; a warning is printed and
  ``--refuse-mixed-hardware`` makes the command exit 3 after writing the files);
* reset runs. BASELINE: the follow-up hit fraction in ``[max(warmup_s, t_0 - pre_s), t_0)`` before the FIRST reset t_0, the same
  for every reset (columns ``pre_hit`` / ``n_pre`` / ``pre_window_s``; ``baseline_hit`` in runs.csv), so a reset is never measured
  against a window that contains an earlier reset and a trapped engine cannot lower its own yardstick. The window just before
  each reset, started no earlier than one bin after the previous reset's pause, is ``pre_hit_local`` / ``n_pre_local`` (for
  information only). ``recovery_s`` of each reset: the end offset (from t_r) of the FIRST bin whose follow-up hit fraction (turns
  sent at or after t_r, completed in the bin) is >= ``recovery_frac`` x baseline (bins with fewer than ``min_followups``
  follow-ups are skipped), or ``never`` if no bin before the next reset / the run end qualifies, ``censored`` when not even one
  full bin fits before the run ends, ``undefined`` when the baseline has fewer than ``min_followups`` follow-ups or no cached
  counts, ``trapped_before`` when the baseline hit fraction is below ``--baseline-floor`` (0.5: there was no high-hit state to
  recover to). Only a number is a recovery time. ``recovery_s_list`` lists them in reset order, ``recovery_s_mean`` is the mean
  over the numeric ones, ``n_never`` / ``n_censored`` / ``n_undefined`` / ``n_trapped_before`` count the others.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agentload.runmeta import build_meta, default_hardware, git_info, json_default, write_meta

from .load import Run, load_run
from .params import AnalysisParams, load_params
from .windows import _prepare_requests

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PARAMS = REPO / "configs" / "agentload_analysis.yaml"
VOLATILE = (("server", "base_url"), ("workload", "content_salt"), ("meta", None), ("output", None))
NEVER = "never"
CENSORED = "censored"      # no full post-reset bin before the run ended: recovery unobservable (not the same as never)
UNDEFINED = "undefined"    # the baseline has too few follow-ups (or no cached counts): there is nothing to recover to
TRAPPED_BEFORE = "trapped_before"   # the baseline hit fraction is below the floor: the engine was not in a high-hit state
NOT_A_TIME = (NEVER, CENSORED, UNDEFINED, TRAPPED_BEFORE)
POOL_RE = re.compile(r"kv_pool_tokens=(\d+)")


def config_digest(cfg: Dict[str, Any]) -> str:
    """12-hex digest of the effective config without the volatile keys (see the module docstring)."""
    d = json.loads(json.dumps(cfg, sort_keys=True, default=str))
    d.pop("research_question", None)
    d.pop("assumptions_note", None)
    for sec, key in VOLATILE:
        if key is None:
            d.pop(sec, None)
        elif isinstance(d.get(sec), dict):
            d[sec].pop(key, None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- hit fractions
def followup_hits(r: pd.DataFrame, a: float, b: float, sent_from: Optional[float] = None) -> Tuple[int, int, float, float]:
    """(n_followup, n_hit, hit_frac, token_hit) of the follow-up turns completed in [a, b) (and, with ``sent_from``, sent at or
    after it). NaN fractions when none (or when the engine reports no cached counts). ``r`` is
    :func:`analysis.windows._prepare_requests` output."""
    sel = r[(r["t_attr"] >= a) & (r["t_attr"] < b) & (r["turn"] >= 2)]
    if sent_from is not None and "t_send" in sel.columns:
        sel = sel[sel["t_send"] >= sent_from]
    n = len(sel)
    if n == 0 or not bool(sel["cached_reported"].any()):
        return n, 0, float("nan"), float("nan")
    hit = int(sel["cached_gt"].sum())
    ptok = float(sel["prompt_eff"].sum())
    return n, hit, hit / n, (float(sel["cached_eff"].sum()) / ptok if ptok > 0 else float("nan"))


def reset_events(run: Run) -> pd.DataFrame:
    p = run.dir / "context_resets.csv"
    if not p.exists():
        return pd.DataFrame(columns=["k", "t_r", "t_actual_s", "pause_s", "sessions_reset", "context_tokens_invalidated"])
    return pd.read_csv(p)


def bin_table(run: Run, r: pd.DataFrame, bin_s: float, t_stop: float) -> pd.DataFrame:
    """Bins [j*bin_s, (j+1)*bin_s) up to ``t_stop``; the last one may be partial (``width_s``)."""
    nb = int(np.ceil(t_stop / bin_s - 1e-9)) if t_stop > 0 else 0
    ses = run.sessions
    done = ses[ses["status"] == "completed"] if len(ses) and "status" in ses.columns else ses
    rows = []
    for j in range(nb):
        a, b = j * bin_s, min((j + 1) * bin_s, t_stop)
        w = b - a
        bx = b + 1e-9 if j == nb - 1 else b            # the last bin includes the right edge (a drain ends exactly there)
        sel = r[(r["t_attr"] >= a) & (r["t_attr"] < bx)]
        nf, nh, frac, tok = followup_hits(r, a, bx)
        nc = int(((done["t_end"] >= a) & (done["t_end"] < bx)).sum()) if len(done) else 0
        ptok = float(sel["prompt_eff"].sum())
        rows.append({"t_start": a, "t_end": b, "width_s": w, "n_turns_ok": len(sel), "n_followup": nf, "n_followup_hit": nh,
                     "followup_hit_frac": frac, "followup_token_hit": tok, "sessions_completed": nc,
                     "completion_rate_per_s": nc / w if w > 0 else float("nan"),
                     "prompt_tok_per_s": ptok / w if w > 0 else float("nan"),
                     "uncached_prompt_tok_per_s": (ptok - float(sel["cached_eff"].sum())) / w if w > 0 else float("nan")})
    return pd.DataFrame(rows)


def reset_table(run: Run, r: pd.DataFrame, t_stop: float, bin_s: float, pre_s: float, frac: float,
                min_followups: int, baseline_floor: float = 0.5, warmup_s: float = 0.0) -> pd.DataFrame:
    """One row per reset: baseline hit fraction (the window before the FIRST reset, the same for all resets), post-reset bins of
    the turns sent after the reset, recovery (module docstring)."""
    ev = reset_events(run)
    t_rs = [float(x) for x in ev["t_r"]] if len(ev) else []
    pauses = [float(x) for x in ev["pause_s"]] if len(ev) else []
    rows = []
    base_status, base_hit, n_base, b0 = "", float("nan"), 0, 0.0
    if len(ev):
        b0 = min(max(float(warmup_s), 0.0, t_rs[0] - pre_s), t_rs[0])
        n_base, _, base_hit, _ = followup_hits(r, b0, t_rs[0])
        if n_base < min_followups or base_hit != base_hit:
            base_status = UNDEFINED
        elif base_hit < baseline_floor:
            base_status = TRAPPED_BEFORE
    for i, ev_row in enumerate(ev.to_dict("records")):
        t_r = float(ev_row["t_r"])
        a_loc = max(0.0, t_r - pre_s)
        if i > 0:
            a_loc = max(a_loc, t_rs[i - 1] + pauses[i - 1] + bin_s)       # after the previous reset's pause and one settling bin
        a_loc = min(a_loc, t_r)
        n_loc, _, loc_hit, _ = followup_hits(r, a_loc, t_r)
        bound = min(t_rs[i + 1] if i + 1 < len(t_rs) else t_stop, t_stop)
        nbins = int(np.floor((bound - t_r) / bin_s + 1e-9))
        row: Dict[str, Any] = {"k": int(ev_row["k"]), "t_r": t_r, "pause_s": float(ev_row["pause_s"]),
                               "sessions_reset": int(ev_row["sessions_reset"]),
                               "context_tokens_invalidated": int(ev_row["context_tokens_invalidated"]),
                               "pre_window_s": t_rs[0] - b0, "n_pre": n_base, "pre_hit": base_hit,
                               "threshold": frac * base_hit if base_hit == base_hit else float("nan"),
                               "baseline_status": base_status or "ok",
                               "pre_hit_local": loc_hit, "n_pre_local": n_loc}
        if "drain_s" in ev.columns:
            row["drain_s"] = float(ev_row["drain_s"])
        recovery: Any = CENSORED if nbins < 1 else (base_status or NEVER)
        for j in range(nbins):
            n, _, h, _ = followup_hits(r, t_r + j * bin_s, t_r + (j + 1) * bin_s, sent_from=t_r)
            row[f"post_n_{j:02d}"], row[f"post_hit_{j:02d}"] = n, h
            if recovery == NEVER and n >= min_followups and h == h and h >= frac * base_hit:
                recovery = (j + 1) * bin_s
        row["recovery_s"] = recovery
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_run(run_dir: str | Path, p: AnalysisParams, bin_s: float = 60.0, pre_s: float = 300.0,
                  recovery_frac: float = 0.8, min_followups: int = 5, warmup_s: float = 0.0,
                  window_end_s: Optional[float] = None, baseline_floor: float = 0.5) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """(row of runs.csv, bins table, resets table) of one run dir."""
    run = load_run(run_dir)
    meta, cfg, out = run.meta, run.cfg, run.meta.get("outcome") or {}
    a_cfg, run_cfg = cfg.get("arrivals") or {}, cfg.get("run") or {}
    r = _prepare_requests(run, p)
    ewd = bool(run_cfg.get("end_when_drained"))
    drained = meta.get("drained_at_s") if ewd else None
    t_end = float(run.t_end_s)
    w1 = float(drained) if drained is not None else (float(window_end_s) if window_end_s is not None else t_end)
    w0 = float(warmup_s)
    wlen = max(w1 - w0, 1e-9)
    kind = a_cfg.get("kind")
    if kind == "batch":
        size = int((a_cfg.get("batch") or {}).get("n"))
    elif kind == "closed":
        size = int(a_cfg.get("closed_n"))
    else:
        size = out.get("sessions_planned", meta.get("n_sessions_planned"))
    ses = run.sessions
    completed = ses[ses["status"] == "completed"] if len(ses) else ses
    n_done_all = int(len(completed))
    n_done_win = int(((completed["t_end"] >= w0) & (completed["t_end"] <= w1 + 1e-6)).sum()) if len(completed) else 0
    win = r[(r["t_attr"] >= w0) & (r["t_attr"] <= w1 + 1e-6)]
    ptok = float(win["prompt_eff"].sum())
    nf, nh, hit, tokhit = followup_hits(r, w0, w1 + 1e-9)
    admitted = ses[ses["t_admit"].notna()] if len(ses) and "t_admit" in ses.columns else ses
    gate_wait = float(admitted["gate_wait_s"].mean()) if len(admitted) else float("nan")
    n_err = int(out.get("requests_error") or 0)
    planned = size if kind in ("batch", "closed") else out.get("sessions_planned")
    if drained is None:
        mk_status = "censored"
    elif run.abort_reason or n_err > 0 or planned is None or n_done_all != int(planned):
        mk_status = "incomplete"
    else:
        mk_status = "ok"
    m_pool = POOL_RE.search(str(meta.get("notes") or ""))
    row: Dict[str, Any] = {
        "cell": run.label, "run_dir": str(run.dir), "config_digest": config_digest(cfg), "seed": run.seed, "kind": kind,
        "gate_cap": run.gate_n_cap, "B_or_n": size, "end_when_drained": ewd,
        "drained_at_s": drained if ewd else float("nan"), "makespan_s": float(drained) if mk_status == "ok" else float("nan"), "makespan_status": mk_status,
        "hardware": run.hardware, "kv_pool_tokens": int(m_pool.group(1)) if m_pool else float("nan"),
        "run_end_s": t_end, "abort_reason": run.abort_reason,
        "sessions_planned": out.get("sessions_planned"), "sessions_completed": n_done_all,
        "window_start_s": w0, "window_end_s": w1, "completion_rate_per_s": n_done_win / wlen,
        "followup_hit_frac": hit, "followup_token_hit": tokhit, "n_followup": nf,
        "prompt_tok_per_s": ptok / wlen, "uncached_prompt_tok_per_s": (ptok - float(win["cached_eff"].sum())) / wlen,
        "gate_wait_mean_s": gate_wait, "requests_ok": int((run.requests["status"] == "ok").sum()),
        "requests_error": n_err}
    t_stop = w1 if drained is not None else t_end
    bins = bin_table(run, r, bin_s, t_stop)
    resets = reset_table(run, r, t_stop, bin_s, pre_s, recovery_frac, min_followups, baseline_floor, warmup_s)
    row["n_resets"] = int(len(resets))
    if len(resets):
        rec = list(resets["recovery_s"])
        ok = [float(x) for x in rec if x not in NOT_A_TIME]
        loc = resets["pre_hit_local"]
        row.update(baseline_hit=float(resets["pre_hit"].iloc[0]), baseline_status=str(resets["baseline_status"].iloc[0]),
                   pre_hit_mean=float(np.nanmean(loc)) if loc.notna().any() else float("nan"),
                   recovery_s_list=";".join(str(x) for x in rec), n_never=int(sum(x == NEVER for x in rec)),
                   n_censored=int(sum(x == CENSORED for x in rec)), n_undefined=int(sum(x == UNDEFINED for x in rec)),
                   n_trapped_before=int(sum(x == TRAPPED_BEFORE for x in rec)),
                   recovery_s_mean=float(np.mean(ok)) if ok else float("nan"),
                   sessions_reset_total=int(resets["sessions_reset"].sum()),
                   context_tokens_invalidated_total=int(resets["context_tokens_invalidated"].sum()))
    return row, bins, resets


def mixed_hardware(df: pd.DataFrame) -> str:
    """"" when every run has the same hardware string and KV pool size, else a description of the distinct combinations."""
    if not len(df):
        return ""
    combos = sorted({(str(h), "unknown" if p != p else int(p)) for h, p in zip(df["hardware"], df["kv_pool_tokens"])}, key=str)
    return "" if len(combos) <= 1 else "; ".join(f"{h} / pool {p}" for h, p in combos)


def _stem(row: Dict[str, Any]) -> str:
    return f"{row['cell']}__{Path(row['run_dir']).name}".replace("/", "_").replace(" ", "_")


def cmd_run_table(args: argparse.Namespace) -> int:
    p = load_params(args.params, args.set)
    out = Path(args.out)
    (out / "bins").mkdir(parents=True, exist_ok=True)
    (out / "resets").mkdir(parents=True, exist_ok=True)
    t0 = datetime.now()
    rows = []
    for d in args.run_dirs:
        row, bins, resets = summarize_run(d, p, args.bin_s, args.pre_s, args.recovery_frac, args.min_followups,
                                          args.warmup_s, args.window_end_s, args.baseline_floor)
        stem = _stem(row)
        bins.to_csv(out / "bins" / f"{stem}.csv", index=False)
        row["bins_csv"] = f"bins/{stem}.csv"
        if len(resets):
            resets.to_csv(out / "resets" / f"{stem}.csv", index=False)
            row["resets_csv"] = f"resets/{stem}.csv"
        rows.append(row)
    df = pd.DataFrame(rows)
    mixed = mixed_hardware(df)
    df["hw_pool_mixed"] = bool(mixed)
    df.to_csv(out / "runs.csv", index=False)
    write_meta(out, build_meta(experiment="icml_explore_run_table", argv=[sys.executable, "-m", "analysis.icml_explore",
               *sys.argv[1:]], seeds=[], hardware=default_hardware(), git=git_info(REPO), t_start=t0, t_end=datetime.now(),
               extra={"run_dirs": [str(x) for x in args.run_dirs], "bin_s": args.bin_s, "pre_s": args.pre_s,
                      "recovery_frac": args.recovery_frac, "min_followups": args.min_followups, "baseline_floor": args.baseline_floor, "warmup_s": args.warmup_s,
                      "window_end_s": args.window_end_s, "params": str(args.params)}, status="finished"))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[["cell", "gate_cap", "B_or_n", "makespan_s", "sessions_completed", "followup_hit_frac"]
                 + (["n_resets", "recovery_s_list"] if "n_resets" in df and df["n_resets"].max() > 0 else [])].to_string(index=False))
    print("wrote", out / "runs.csv")
    if mixed:
        print(f"WARNING: the runs do not share one hardware string and KV pool: {mixed}; do not read differences between them "
              "as effects of the cell settings (hw_pool_mixed=true in runs.csv)", file=sys.stderr)
        if args.refuse_mixed_hardware:
            return 3
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.icml_explore")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("run-table", help="one CSV row per run, plus per-run 60 s bins and per-reset tables")
    t.add_argument("--run-dirs", nargs="+", required=True)
    t.add_argument("--out", required=True, help="output directory (created)")
    t.add_argument("--params", default=str(DEFAULT_PARAMS))
    t.add_argument("--set", action="append", default=[], metavar="a.b=v", help="override an analysis parameter")
    t.add_argument("--bin-s", type=float, default=60.0)
    t.add_argument("--pre-s", type=float, default=300.0, help="pre-reset window length")
    t.add_argument("--recovery-frac", type=float, default=0.8)
    t.add_argument("--min-followups", type=int, default=5, help="bins with fewer follow-ups are skipped by the recovery rule")
    t.add_argument("--baseline-floor", type=float, default=0.5,
                   help="a baseline hit fraction below this is 'trapped_before': no recovery time is reported")
    t.add_argument("--refuse-mixed-hardware", action="store_true",
                   help="exit 3 (after writing the files) when the runs differ in hardware string or KV pool size")
    t.add_argument("--warmup-s", type=float, default=0.0, help="start of the whole-run window")
    t.add_argument("--window-end-s", type=float, default=None, help="end of the whole-run window (default: drained_at_s or t_end)")
    t.set_defaults(fn=cmd_run_table)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
