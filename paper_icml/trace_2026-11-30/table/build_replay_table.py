"""TRACE: build the replay table from the normalised mini-SWE-agent rounds (REALISM_PLAN.md Sec. 1.3, PLAN_TRACE.md).

    cd Nova-Research-wt/trace-reg
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src;." <venv>/Scripts/python.exe paper_icml/trace_2026-11-30/table/build_replay_table.py

Input: TR/results/traces_norm/mini_swe_v2/rounds.csv (on the PC only; sha256 checked against SRC_SHA256 below). Columns used:
session, round, input_total, output_tokens, z_round_s, delta_ctx. Never used: gap_next_s, llm_s (the engine supplies its own
latency), and every other column.

Output (numbers only, no text), next to this script:
  mswe_v2_replay.csv      one row per kept turn: traj_id, turn (0-based), prompt_tokens, decode_tokens, append_after, tool_after_s
                          (append_after and tool_after_s are empty on the last kept turn of a trajectory); LF line ends
  mswe_v2_replay.sha256   "<sha256>  mswe_v2_replay.csv"
  build_summary.json      the counts the plan copies (also printed)

The rule (fixed in the plan, explicit 0-based rows). The 500 sessions are sorted by their `session` string; traj_id j is the rank.
Within a session the rows are sorted by `round`; row i is turn i.
  prompt_0 = input_total[row 0]
  decode_i = min(output_tokens[row i], DECODE_CAP)                                   (DECODE_CAP = 4,874, the p99.9)
  append after turn i = max(delta_ctx[row i], 0)   (i < n-1; the negative rows are compactions, clipped to 0)
  prompt_{i+1} = prompt_i + decode_i + append after turn i                          (recomputed from the clipped, capped values)
  tool sleep after turn i = z_round_s[row i] as recorded (i < n-1; the rows at about 60 s are the harness's 60 s limit, kept as
                            recorded: a lower bound)
  truncation: keep turn i while i < MAX_TURNS (60) and prompt_i + decode_i <= CONTEXT (49,152); drop the rest of the session.
Checked here (the builder stops otherwise): delta_ctx[row i] = input_total[row i+1] - input_total[row i] - output_tokens[row i] on
every row that has a next row; the last row of every session has no delta_ctx and no z_round_s; every z_round_s used is a
positive finite number; every decode_i >= 1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC_DEFAULT = REPO.parent / "traces" / "results" / "traces_norm" / "mini_swe_v2" / "rounds.csv"
SRC_SHA256 = "80e637df79be8f34eea7f727e69bc33e4418a84cee03e8e2cfdf492315fbbba4"
DECODE_CAP = 4874
MAX_TURNS = 60
CONTEXT = 49152
TABLE_NAME = "mswe_v2_replay.csv"
FIELDS = ["traj_id", "turn", "prompt_tokens", "decode_tokens", "append_after", "tool_after_s"]
CENSOR_S = 60.0


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _int(s: str, what: str) -> int:
    v = float(s)
    if not math.isfinite(v) or v != int(v):
        raise ValueError(f"{what}: {s!r} is not an integer")
    return int(v)


def read_sessions(src: Path) -> Dict[str, List[dict]]:
    """session -> rows (as parsed dicts) sorted by round."""
    by: Dict[str, List[dict]] = defaultdict(list)
    with open(src, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by[r["session"]].append({
                "round": _int(r["round"], "round"),
                "input_total": _int(r["input_total"], "input_total"),
                "output_tokens": _int(r["output_tokens"], "output_tokens"),
                "z_txt": r["z_round_s"].strip(),
                "delta_txt": r["delta_ctx"].strip(),
            })
    for rows in by.values():
        rows.sort(key=lambda x: x["round"])
    return dict(by)


def build(sessions: Dict[str, List[dict]]) -> dict:
    """Apply the rule. Returns {"rows": [table rows], "per_traj": [...], "counts": {...}}."""
    names = sorted(sessions)
    rows_out: List[dict] = []
    per_traj: List[dict] = []
    c = dict(n_sessions=len(names), n_rows=0, n_rows_with_next=0, identity_exceptions=0, negative_delta_rows=0,
             negative_delta_rows_kept=0, decode_capped_rows=0, decode_capped_rows_kept=0, censored_tool_rows=0,
             censored_tool_rows_kept=0, sessions_shortened=0, rows_kept=0, rows_dropped=0, recorded_prompt_tokens=0,
             recorded_prompt_tokens_dropped=0, largest_kept_prompt=0, largest_kept_prompt_plus_decode=0, cut_by_turn_limit=0,
             cut_by_context=0)
    for j, name in enumerate(names):
        rs = sessions[name]
        n = len(rs)
        if [r["round"] for r in rs] != list(range(n)):
            raise ValueError(f"trajectory {j}: rounds are not 0..{n - 1}")
        c["n_rows"] += n
        # source checks
        for i, r in enumerate(rs):
            c["recorded_prompt_tokens"] += r["input_total"]
            if r["output_tokens"] > DECODE_CAP:
                c["decode_capped_rows"] += 1
            if i < n - 1:
                c["n_rows_with_next"] += 1
                if not r["delta_txt"] or not r["z_txt"]:
                    raise ValueError(f"trajectory {j} row {i}: missing delta_ctx or z_round_s on a row with a next row")
                d = _int(r["delta_txt"], "delta_ctx")
                if d != rs[i + 1]["input_total"] - r["input_total"] - r["output_tokens"]:
                    c["identity_exceptions"] += 1
                if d < 0:
                    c["negative_delta_rows"] += 1
                z = float(r["z_txt"])
                if not (math.isfinite(z) and z > 0):
                    raise ValueError(f"trajectory {j} row {i}: tool time {r['z_txt']!r} is not a positive number")
                if z >= CENSOR_S:
                    c["censored_tool_rows"] += 1
            elif r["delta_txt"] or r["z_txt"]:
                raise ValueError(f"trajectory {j}: the last row carries delta_ctx or z_round_s")
        if c["identity_exceptions"]:
            raise ValueError(f"delta_ctx identity fails on {c['identity_exceptions']} rows")
        # the rule
        prompt = rs[0]["input_total"]
        kept = []                 # (i, prompt_i, decode_i, append_after or None, tool_text or None, clipped, capped)
        cut = None
        for i in range(n):
            dec = min(rs[i]["output_tokens"], DECODE_CAP)
            if dec < 1:
                raise ValueError(f"trajectory {j} row {i}: decode {dec} < 1")
            if i >= MAX_TURNS:
                cut = "turns"
                break
            if prompt + dec > CONTEXT:
                cut = "context"
                break
            app = tool = None
            clipped = False
            if i < n - 1:
                d = _int(rs[i]["delta_txt"], "delta_ctx")
                clipped = d < 0
                app = max(d, 0)
                tool = rs[i]["z_txt"]
            kept.append([i, prompt, dec, app, tool, clipped, rs[i]["output_tokens"] > DECODE_CAP])
            if i < n - 1:
                prompt = prompt + dec + app
        if cut is not None:
            c["sessions_shortened"] += 1
            c["cut_by_turn_limit" if cut == "turns" else "cut_by_context"] += 1
        k = len(kept)
        if k < 1:
            raise ValueError(f"trajectory {j}: no turn kept")
        kept[-1][3] = None                      # nothing follows the last kept turn
        kept[-1][4] = None
        c["rows_kept"] += k
        c["rows_dropped"] += n - k
        c["recorded_prompt_tokens_dropped"] += sum(r["input_total"] for r in rs[k:])
        for (i, p, dec, app, tool, clipped, capped) in kept:
            c["negative_delta_rows_kept"] += int(clipped and app is not None)
            c["decode_capped_rows_kept"] += int(capped)
            if tool is not None and float(tool) >= CENSOR_S:
                c["censored_tool_rows_kept"] += 1
            c["largest_kept_prompt"] = max(c["largest_kept_prompt"], p)
            c["largest_kept_prompt_plus_decode"] = max(c["largest_kept_prompt_plus_decode"], p + dec)
            rows_out.append({"traj_id": j, "turn": i, "prompt_tokens": p, "decode_tokens": dec,
                             "append_after": "" if app is None else app, "tool_after_s": "" if tool is None else tool})
        per_traj.append({"traj_id": j, "n_turns": k, "n_rows_source": n,
                         "planned_prompt_tokens": int(sum(x[1] for x in kept)),
                         "planned_decode_tokens": int(sum(x[2] for x in kept)),
                         "tool_time_total_s": float(sum(float(x[4]) for x in kept if x[4] is not None))})
    nt = [t["n_turns"] for t in per_traj]
    c["mean_turns"] = sum(nt) / len(nt)
    c["max_turns_kept"] = max(nt)
    c["share_sessions_shortened"] = c["sessions_shortened"] / c["n_sessions"]
    c["share_turns_removed"] = c["rows_dropped"] / c["n_rows"]
    c["share_recorded_prompt_tokens_removed"] = c["recorded_prompt_tokens_dropped"] / c["recorded_prompt_tokens"]
    c["mean_planned_prompt_tokens_per_session"] = sum(t["planned_prompt_tokens"] for t in per_traj) / len(per_traj)
    # the plan's "17.5% of recorded prompt tokens removed": planned (kept, recomputed after clip and cap) against recorded, all rows
    c["share_prompt_tokens_planned_below_recorded"] = 1.0 - sum(t["planned_prompt_tokens"] for t in per_traj) / c["recorded_prompt_tokens"]
    c["mean_planned_decode_tokens_per_session"] = sum(t["planned_decode_tokens"] for t in per_traj) / len(per_traj)
    c["mean_tool_time_total_s_per_session"] = sum(t["tool_time_total_s"] for t in per_traj) / len(per_traj)
    return {"rows": rows_out, "per_traj": per_traj, "counts": c}


def table_bytes(rows: List[dict]) -> bytes:
    lines = [",".join(FIELDS)]
    for r in rows:
        lines.append(",".join(str(r[k]) for k in FIELDS))
    return ("\n".join(lines) + "\n").encode("ascii")


def identity_check(sessions: Dict[str, List[dict]], rows: List[dict]) -> dict:
    """The plan's builder test: for every trajectory and every kept turn k such that no row before k was clipped or capped, the
    recomputed prompt_k equals input_total[row k] exactly. Returns the counts (exceptions must be 0)."""
    names = sorted(sessions)
    by_traj: Dict[int, List[dict]] = defaultdict(list)
    for r in rows:
        by_traj[int(r["traj_id"])].append(r)
    checked = exceptions = 0
    for j, name in enumerate(names):
        rs = sessions[name]
        dirty = False
        for r in sorted(by_traj[j], key=lambda x: int(x["turn"])):
            k = int(r["turn"])
            if not dirty:
                checked += 1
                if int(r["prompt_tokens"]) != rs[k]["input_total"]:
                    exceptions += 1
            src = rs[k]
            if src["output_tokens"] > DECODE_CAP or (src["delta_txt"] and _int(src["delta_txt"], "delta_ctx") < 0):
                dirty = True
    return {"checked": checked, "exceptions": exceptions}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ns = ap.parse_args(argv)
    src = Path(ns.src)
    got = sha256_file(src)
    if got != SRC_SHA256:
        print(f"REFUSED: {src} sha256 {got} is not the plan's {SRC_SHA256}", file=sys.stderr)
        return 2
    sessions = read_sessions(src)
    res = build(sessions)
    data = table_bytes(res["rows"])
    out = Path(ns.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / TABLE_NAME).write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    (out / "mswe_v2_replay.sha256").write_bytes(f"{sha}  {TABLE_NAME}\n".encode("ascii"))
    ident = identity_check(sessions, res["rows"])
    if ident["exceptions"]:
        print(f"FAILED: the identity check has {ident['exceptions']} exceptions", file=sys.stderr)
        return 1
    summary = {"source": "TR/results/traces_norm/mini_swe_v2/rounds.csv", "source_sha256": got,
               "table": f"paper_icml/trace_2026-11-30/table/{TABLE_NAME}", "table_sha256": sha, "table_bytes": len(data),
               "rule": {"decode_cap": DECODE_CAP, "max_turns": MAX_TURNS, "context": CONTEXT, "censor_s": CENSOR_S},
               "counts": res["counts"], "identity_check": ident}
    (out / "build_summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("ascii"))
    c = res["counts"]
    print(f"table {TABLE_NAME}: {len(res['rows'])} rows, {len(data)} bytes, sha256 {sha}")
    print(f"source rows {c['n_rows']} in {c['n_sessions']} sessions; rows with a next row {c['n_rows_with_next']}; delta_ctx identity "
          f"exceptions {c['identity_exceptions']}")
    print(f"negative delta_ctx rows clipped to 0: {c['negative_delta_rows']} in the source, {c['negative_delta_rows_kept']} among kept turns")
    print(f"decode capped at {DECODE_CAP}: {c['decode_capped_rows']} rows in the source, {c['decode_capped_rows_kept']} among kept turns")
    print(f"tool times >= {CENSOR_S:g} s (censored, kept as recorded): {c['censored_tool_rows']} in the source, "
          f"{c['censored_tool_rows_kept']} among kept turns")
    print(f"E[T] {c['mean_turns']:.4f}; sessions shortened {c['sessions_shortened']} of {c['n_sessions']} "
          f"({100 * c['share_sessions_shortened']:.1f}%; {c['cut_by_context']} by the context, {c['cut_by_turn_limit']} by the turn limit); "
          f"largest kept prompt {c['largest_kept_prompt']} (prompt + decode {c['largest_kept_prompt_plus_decode']})")
    print(f"turns removed {c['rows_dropped']} of {c['n_rows']} ({100 * c['share_turns_removed']:.1f}%); recorded prompt tokens of the "
          f"dropped rows {100 * c['share_recorded_prompt_tokens_removed']:.1f}%; planned prompt tokens (kept turns, after clip and cap) "
          f"{100 * c['share_prompt_tokens_planned_below_recorded']:.1f}% below the recorded total")
    print(f"mean planned all-miss prompt tokens per session {c['mean_planned_prompt_tokens_per_session']:.1f}; mean decode tokens "
          f"{c['mean_planned_decode_tokens_per_session']:.1f}; mean tool time {c['mean_tool_time_total_s_per_session']:.1f} s")
    print(f"identity check: {ident['checked']} kept turns checked, {ident['exceptions']} exceptions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
