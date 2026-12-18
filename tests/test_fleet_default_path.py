"""The default path (no fleet, no workload.classes, workload.kind law) is byte-identical to 8fff7e2b (paper_icml/fleet_2026-12-03/
SPEC.md Sec. 0): plans of constant + burst, constant, ramp + burst, batch, treatment, context_reset configs (seeds 0, 1, 42, 301)
and a closed population, content token ids, the raw bytes of every request body sent to the mock server (server-ids and synthetic
feedback), output file headers, file lists and meta.json key sets of plain, static-cap and rescue runs, and the `agentload plan`
output. The golden file was written by tests/fleet_capture_default_path.py with PYTHONPATH set to a scratch export of 8fff7e2b
(`git archive 8fff7e2b src`); here the same script runs against this tree's src/."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests" / "data" / "fleet_default_path_8fff7e2b.json"


def test_default_path_matches_8fff7e2b(tmp_path):
    out = tmp_path / "now.json"
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, str(REPO / "tests" / "fleet_capture_default_path.py"), "--out", str(out)], env=env,
                       cwd=str(REPO), capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    now, gold = json.loads(out.read_text()), json.loads(GOLDEN.read_text())
    for part in gold:                                   # one assert per part, so a failure names what differs
        assert now[part] == gold[part], part
    assert out.read_bytes() == GOLDEN.read_bytes()


def test_golden_covers_the_promised_parts():
    gold = json.loads(GOLDEN.read_text())
    assert set(gold) == {"plans", "content", "bodies", "gates", "cli_plan"}
    for name in ("constant_burst", "ramp_burst", "batch", "treatment", "context_reset"):
        assert {f"{name}_s{s}" for s in (0, 1, 42, 301)} <= set(gold["plans"])
    assert "closed_s3" in gold["plans"]
    assert set(gold["gates"]) == {"static_cap", "rescue"}
    assert "gate_events.csv" in gold["gates"]["rescue"]["files"]
    for v in gold["bodies"].values():
        assert v["n_bodies"] > 20
        assert "session_class" not in v["headers"]["plan.csv"] and "traj_id" not in v["headers"]["plan.csv"]
        assert "classes" not in v["meta_keys"] and "replay" not in v["meta_keys"]
