"""Check the current seven paper figures, original inputs and simulation tables."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, default=HERE.parents[2])
    args = parser.parse_args()
    inputs = HERE / "data"
    with (inputs / "SOURCES.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    if {r["file"] for r in records} | {"SOURCES.csv"} != {p.name for p in inputs.iterdir() if p.is_file()}:
        raise ValueError("Unlisted or missing figure input")
    copied = [r for r in records if r["made"] == "byte copy"]
    for row in copied:
        source = (args.tree / row["source"]).resolve()
        if not source.is_relative_to(args.tree.resolve()):
            raise ValueError(row["source"])
        data = source.read_bytes()
        if data != (inputs / row["file"]).read_bytes() or hashlib.sha256(data).hexdigest() != row["sha256_source"]:
            raise ValueError(f"Original copy mismatch in {source}")
    print(f"Compared {len(copied)} byte copies against original sources.")
    # The release uses the same numerical and PDF checks on anonymized inputs.
    spec = importlib.util.spec_from_file_location("review_checks", HERE.parent / "plan/anon_release/check_figs.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    checker.HERE, checker.DATA = HERE, inputs
    checker.PRODUCTION = HERE.parent / "analysis_2026-11-30/regime/results/production"
    checker.main()


if __name__ == "__main__":
    main()
