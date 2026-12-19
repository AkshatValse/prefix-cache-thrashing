"""Reconstruct all 18 measured fleet arrival plans without starting an engine."""
import csv
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentload.client import write_plan_csv  # noqa: E402
from agentload.config import apply_overrides, config_from_dict, resolve_rate  # noqa: E402
from agentload.workload import build_open_plan  # noqa: E402


def main():
    configs = ROOT / "configs/fleet"
    checks = json.loads((configs / "plan_checksums.json").read_text(encoding="utf-8"))
    example = yaml.safe_load((configs / "ec4_example.yaml").read_text(encoding="utf-8"))
    observed = {}
    with tempfile.TemporaryDirectory() as temp:
        plan_path = Path(temp) / "plan.csv"
        for path in sorted((ROOT / "runlists").glob("fleet_F[1-6]_*.tsv")):
            rows = (x for x in path.read_text(encoding="utf-8").splitlines() if x and not x.startswith("#"))
            for name, template, seed, arm, duration, overrides in csv.reader(rows, delimiter="\t"):
                if name in observed or name not in checks or template != "configs/fleet/fleet_mix_run.yaml":
                    raise ValueError(f"Unexpected or duplicate run {name} in {path}")
                raw = yaml.safe_load((ROOT / template).read_text(encoding="utf-8"))
                raw["fleet"] = copy.deepcopy(example["fleet"])
                raw["workload"].update(content_salt=1, output_feedback="server")
                raw["server"]["request_token_ids"] = True
                raw["meta"]["arm"] = arm
                raw["run"].update(seed=int(seed), duration_s=int(duration))
                raw["output"]["name"] = name
                # Job F5 used a cap on each replica. Other jobs used a common
                # sticky default before applying arm-specific router overrides.
                if not name.startswith("F-EC4-"):
                    raw["fleet"]["router"]["policy"] = "sticky_weighted"
                    raw["fleet"]["gate"] = "none"
                    for server in raw["fleet"]["servers"]:
                        server.pop("n_cap", None)
                cfg = apply_overrides(raw, overrides.split())
                settings = config_from_dict(cfg)
                workload = build_open_plan(settings.run.seed, settings.workload, settings.arrivals,
                                           settings.run.duration_s, resolve_rate(settings.arrivals, ROOT), [])
                write_plan_csv(plan_path, workload)
                data = plan_path.read_bytes().replace(b"\r\n", b"\n")
                observed[name] = {"sessions": len(workload), "sha256": hashlib.sha256(data).hexdigest()}
                if observed[name] != checks[name]:
                    raise ValueError(f"Plan differs for {name}")
    total = sum(x["sessions"] for x in observed.values())
    if len(observed) != 18 or total != 184493 or observed != checks:
        raise ValueError("Incomplete fleet plans")
    print(f"Confirmed {len(observed)} plans and {total:,} sessions after newline normalization.")


if __name__ == "__main__":
    main()
