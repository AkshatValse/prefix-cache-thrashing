"""End-to-end test for single-engine count-based session shedding (gate.mode=shed)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from agentload.client import run_experiment
from agentload.config import load_config
from agentload.mock_server import MockConfig, MockServer


def test_single_engine_gate_shed_rejects_excess_without_queueing(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    cfg_path = repo / "configs" / "agentload_mock.yaml"

    async def _run() -> Path:
        async with MockServer(MockConfig(port=0)) as srv:
            cfg, raw = load_config(
                cfg_path,
                [
                    f"server.base_url={srv.url}",
                    f"output.root={tmp_path}",
                    "output.name=run_shed",
                    "run.duration_s=2.0",
                    "run.seed=42",
                    "arrivals.kind=constant",
                    "arrivals.rate=2.0",
                    "arrivals.burst.n=12",
                    "arrivals.burst.t_s=0.1",
                    "arrivals.burst.width_s=0.1",
                    "workload.mean_turns=3",
                    "workload.tool_time_mean_s=0.25",
                    "gate.n_cap=2",
                    "gate.mode=shed",
                ],
            )
            outcome = await asyncio.to_thread(run_experiment, cfg, raw, str(cfg_path), ["test_gate_shed"], repo)
            return outcome.out_dir

    out = asyncio.run(_run())
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    ses = pd.read_csv(out / "sessions.csv")
    oc = meta["outcome"]
    assert oc["sessions_rejected"] > 0
    assert oc["gate"]["max_active_seen"] <= 2
    assert oc["gate"]["n_waited"] == 0
    rej = ses[ses["status"] == "rejected"]
    assert len(rej) == oc["sessions_rejected"]
    assert (rej["gate_wait_s"] == 0.0).all()
    assert (rej["gate_censored"] == 0).all()


def test_gate_shed_validation_errors(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="requires gate.n_cap"):
        load_config(repo / "configs" / "agentload_mock.yaml", ["gate.mode=shed", "gate.n_cap=null"])
