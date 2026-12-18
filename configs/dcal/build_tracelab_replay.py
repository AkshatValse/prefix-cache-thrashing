"""Build deterministic 500-trajectory replay table from SyFI TraceLab v0.0.2 (250 Claude Code + 250 Codex CLI).

Source: Nova-Research-wt/traces/results/traces_norm/tracelab/rounds.csv (CC BY 4.0, Zhu et al., arXiv:2606.30560).
Rule (matching build_replay_table.py for mini-SWE-agent and agentload.workload.parse_replay_table):
  - Take autonomous initial episode (episode == 0) of each session (all inter-turn intervals are genuine tool-execution
    latencies z_round_s without inter-prompt human idle gaps).
  - Keep turns i = 0, 1, ... while i < MAX_TURNS (60) and prompt_i + decode_i <= CONTEXT (49,152):
      prompt_0 = input_total[0]
      decode_i = min(max(output_tokens[i], 1), DECODE_CAP)  (DECODE_CAP = 4,874)
      append_i = max(delta_ctx[i], 0)                       (clips negative compaction deltas to 0)
      tool_i   = min(z_round_s[i], TOOL_CAP_S)              (TOOL_CAP_S = 600.0 s, Claude Code Bash timeout ceiling; must be > 0)
      prompt_{i+1} = prompt_i + decode_i + append_i
  - Filter to sessions with >= MIN_KEPT_TURNS (4) valid kept turns so every replayed trajectory exercises multi-turn
    prefix reuse across at least 3 follow-up turns.
  - Stratified seeded sample (SEED = 20261217): 250 Claude Code sessions + 250 Codex CLI sessions, sorted deterministically
    by (provider, session) and assigned traj_id 0..499.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO.parent / "traces" / "results" / "traces_norm" / "tracelab" / "rounds.csv"

DECODE_CAP = 4874
MAX_TURNS = 60
CONTEXT = 49152
TOOL_CAP_S = 600.0
MIN_KEPT_TURNS = 4
N_PER_PROVIDER = 250
SEED = 20261217

OUT_CSV = HERE / "tracelab_v002_replay.csv"
OUT_SHA = HERE / "tracelab_v002_replay.sha256"
OUT_JSON = HERE / "tracelab_v002_summary.json"
FIELDS = ["traj_id", "turn", "prompt_tokens", "decode_tokens", "append_after", "tool_after_s"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def extract_episode0(rows: list[dict]) -> list[tuple[int, int, int | None, float | None]]:
    rows = sorted(rows, key=lambda x: int(x["round"]))
    if not rows:
        return []
    p0 = int(float(rows[0]["input_total"]))
    if p0 < 1:
        return []
    prompt = p0
    chain: list[tuple[int, int, int, float]] = []
    for i, r in enumerate(rows):
        if i >= MAX_TURNS:
            break
        raw_out = int(float(r["output_tokens"]))
        dec = min(max(raw_out, 1), DECODE_CAP)
        if prompt + dec > CONTEXT:
            break
        # Check if a valid next turn exists
        app = 0
        tool_s = 0.0
        has_next = False
        if i < len(rows) - 1:
            zt = r["z_round_s"].strip()
            dt = r["delta_ctx"].strip()
            if zt and dt:
                z = float(zt)
                if math.isfinite(z) and z > 0.0:
                    d = int(float(dt))
                    app = max(d, 0)
                    tool_s = min(z, TOOL_CAP_S)
                    next_dec = min(max(int(float(rows[i + 1]["output_tokens"])), 1), DECODE_CAP)
                    if (i + 1) < MAX_TURNS and (prompt + dec + app + next_dec) <= CONTEXT:
                        has_next = True
        chain.append((prompt, dec, app if has_next else None, tool_s if has_next else None))
        if not has_next:
            break
        prompt = prompt + dec + app
    return chain


def main():
    assert SRC.is_file(), f"Missing {SRC}"
    src_sha = sha256_file(SRC)

    by_ep0: dict[str, list[dict]] = defaultdict(list)
    prov_of: dict[str, str] = {}
    model_of: dict[str, str] = {}
    with open(SRC, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["episode"]) == 0:
                s = r["session"]
                prov_of[s] = r["provider"].strip().lower()
                model_of[s] = r["model"].strip()
                by_ep0[s].append(r)

    eligible: dict[str, list[tuple[str, list]]] = defaultdict(list)
    for s in sorted(by_ep0):
        chain = extract_episode0(by_ep0[s])
        if len(chain) >= MIN_KEPT_TURNS:
            eligible[prov_of[s]].append((s, chain))

    print("Eligible sessions (episode==0, kept_turns>=4, prompt+decode<=49152):")
    for p, lst in sorted(eligible.items()):
        print(f"  {p}: {len(lst)} eligible")

    rng = random.Random(SEED)
    chosen: list[tuple[str, str, list]] = []
    for prov in ("claude", "codex"):
        pool = eligible[prov]
        assert len(pool) >= N_PER_PROVIDER, f"{prov}: only {len(pool)} eligible"
        picked = sorted(rng.sample(pool, N_PER_PROVIDER), key=lambda x: x[0])
        for s, ch in picked:
            chosen.append((prov, s, ch))

    rows_out = []
    tot_turns = 0
    tot_prompt = 0
    tot_decode = 0
    tot_append = 0
    all_tools = []
    max_ctx_seen = 0

    for tid, (prov, s, ch) in enumerate(chosen):
        tot_turns += len(ch)
        for t_idx, (pr, dec, app, tl) in enumerate(ch):
            is_last = (t_idx == len(ch) - 1)
            assert (app is None) == is_last and (tl is None) == is_last
            max_ctx_seen = max(max_ctx_seen, pr + dec)
            tot_prompt += pr
            tot_decode += dec
            if not is_last:
                tot_append += app
                all_tools.append(tl)
            rows_out.append({
                "traj_id": tid,
                "turn": t_idx,
                "prompt_tokens": pr,
                "decode_tokens": dec,
                "append_after": "" if is_last else app,
                "tool_after_s": "" if is_last else f"{tl:.6g}",
            })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows_out)

    out_sha = sha256_file(OUT_CSV)
    OUT_SHA.write_text(f"{out_sha}  {OUT_CSV.name}\n", encoding="utf-8", newline="\n")

    # Validate directly with agentload.workload.load_replay_table
    sys.path.insert(0, str(REPO / "src"))
    from agentload.config import ReplayCfg
    from agentload.workload import load_replay_table
    tab = load_replay_table(ReplayCfg(table=str(OUT_CSV), sha256=out_sha))

    n_traj = len(chosen)
    mean_tool = sum(all_tools) / len(all_tools)
    var_tool = sum((x - mean_tool) ** 2 for x in all_tools) / len(all_tools)
    cv_tool = math.sqrt(var_tool) / mean_tool

    summary = {
        "source_csv": str(SRC.name),
        "source_sha256": src_sha,
        "output_csv": OUT_CSV.name,
        "output_sha256": out_sha,
        "output_bytes": OUT_CSV.stat().st_size,
        "seed": SEED,
        "context_limit": CONTEXT,
        "decode_cap": DECODE_CAP,
        "tool_cap_s": TOOL_CAP_S,
        "min_kept_turns": MIN_KEPT_TURNS,
        "n_trajectories": n_traj,
        "n_claude_code": N_PER_PROVIDER,
        "n_codex_cli": N_PER_PROVIDER,
        "n_turn_rows": len(rows_out),
        "mean_turns_per_session": tab.mean_turns,
        "mean_prompt0_tokens": sum(ch[0][0] for _, _, ch in chosen) / n_traj,
        "mean_prompt_per_turn": tot_prompt / len(rows_out),
        "mean_decode_per_turn": tot_decode / len(rows_out),
        "mean_append_per_followup": tot_append / len(all_tools),
        "mean_tool_time_per_followup_s": mean_tool,
        "mean_total_tool_time_per_session_s": sum(all_tools) / n_traj,
        "tool_time_cv": cv_tool,
        "max_prompt_plus_decode": max_ctx_seen,
        "eligible_claude": len(eligible["claude"]),
        "eligible_codex": len(eligible["codex"]),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    print("VERIFIED load_replay_table OK!")


if __name__ == "__main__":
    main()
