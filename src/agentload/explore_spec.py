"""Parser of the RUNS list of the exploratory job (slurm/explore_job.sbatch, MODE=explore).

    RUNS="cfg1.yaml[;cell=NAME][;--set k=v][;--seed N]...|cfg2.yaml[;...]"

``|`` separates runs, ``;`` separates the fields of one run. The first field is the config path (relative to the repo root). Every
later field is either ``cell=NAME`` (the cell name; default: the config's file name plus its ``--set`` values, sanitised) or one
agentload option written as ``--option value``; the value is everything after the first blank, so it may contain blanks
(``--set meta.notes=a b`` is one argument). Values cannot contain ``;`` or ``|``.

``python -m agentload.explore_spec --runs "$RUNS" [--repo DIR] [--native]`` validates every run (the config must load and pass
``config.validate`` with its overrides) and prints one line per run for the bash glue, fields separated by TAB:
``INDEX  CELL  CONFIG  DURATION_S  ARGS`` where ARGS are joined by the ASCII unit separator (0x1f). It exits non-zero with a message
on any problem, before any GPU time is spent.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .config import load_config, resolve_n_cap, resolve_rate, resolve_ramp, resolve_uncached_tokens_ref
from .workload import replay_table_of, resolve_classes

US = "\x1f"


@dataclass(frozen=True)
class RunSpec:
    index: int
    cell: str
    config: str
    args: Sequence[str]
    duration_s: float


def _sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._]+", "-", s).strip("-")


def default_cell(config: str, args: Sequence[str]) -> str:
    """Config file stem, plus the ``--set`` assignments (``gate.n_cap=32`` -> ``gate.n_cap-32``), sanitised."""
    parts = [Path(config).stem]
    for i, a in enumerate(args):
        if a == "--set" and i + 1 < len(args):
            parts.append(_sanitize(args[i + 1].replace("=", "-")))
        elif a == "--seed" and i + 1 < len(args):
            parts.append("seed" + _sanitize(args[i + 1]))
    return "-".join(p for p in parts if p)


def parse_runs(spec: str, repo: Optional[Path] = None, native: bool = False) -> List[RunSpec]:
    """Parse and validate ``spec``; ``native`` appends ``-native`` to a cell name that lacks it (KV_TOKENS=native pools are
    never mixed under one label)."""
    if not spec or not spec.strip():
        raise ValueError("RUNS is empty")
    repo = Path(repo) if repo is not None else Path.cwd()
    out: List[RunSpec] = []
    seen = set()
    for i, run in enumerate(spec.split("|"), start=1):
        fields = [f.strip() for f in run.split(";")]
        if not fields[0]:
            raise ValueError(f"run {i}: empty config path in {run!r}")
        config, cell, args = fields[0], None, []
        for f in fields[1:]:
            if not f:
                continue
            if f.startswith("cell="):
                cell = f[len("cell="):].strip()
                continue
            if not f.startswith("--"):
                raise ValueError(f"run {i}: field {f!r} is neither cell=NAME nor an option starting with '--'")
            name, _, value = f.partition(" ")
            value = value.strip()
            if not value:
                raise ValueError(f"run {i}: option {name} has no value")
            args += [name, value]
        for banned in ("--config", "--name", "--out-root"):
            if banned in args:
                raise ValueError(f"run {i}: {banned} is set by the job script")
        cfg_path = Path(config) if Path(config).is_absolute() else repo / config
        if not cfg_path.is_file():
            raise ValueError(f"run {i}: config not found: {cfg_path}")
        sets = [args[j + 1] for j, a in enumerate(args) if a == "--set"]
        seed = [args[j + 1] for j, a in enumerate(args) if a == "--seed"]
        overrides = list(sets) + ([f"run.seed={seed[-1]}"] if seed else [])
        cfg, _ = load_config(cfg_path, overrides)          # raises on any invalid value / unknown key
        # the repo-relative "path:key" references (gate.n_cap, arrivals.lambda_ref / rate_mult, ramp, uncached_tokens_ref) are
        # resolved exactly as the client will, against the repo root, so a bad reference fails here and not after the engine start
        if cfg.arrivals.kind == "constant":
            resolve_rate(cfg.arrivals, repo)
        if cfg.arrivals.kind == "ramp":
            resolve_ramp(cfg.arrivals, repo)
        resolve_n_cap(cfg.gate, repo)
        resolve_uncached_tokens_ref(cfg.arrivals, repo)
        replay_table_of(cfg.workload)                      # a replay table must exist and hash to its sha256 (None: the law)
        resolve_classes(cfg.workload)                      # so must every replay class's table (None: no classes)
        if cell is None:
            cell = default_cell(config, args)
        cell = _sanitize(cell)
        if not cell:
            raise ValueError(f"run {i}: empty cell name")
        if native and "native" not in cell:
            cell += "-native"
        if cell in seen:
            raise ValueError(f"run {i}: cell name {cell!r} is used twice; give the runs distinct names with cell=NAME")
        seen.add(cell)
        out.append(RunSpec(index=i, cell=cell, config=config, args=tuple(args), duration_s=float(cfg.run.duration_s)))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentload.explore_spec")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--native", action="store_true")
    ns = ap.parse_args(argv)
    try:
        runs = parse_runs(ns.runs, Path(ns.repo) if ns.repo else None, ns.native)
    except Exception as e:                                 # config errors surface with their own message
        print(f"RUNS invalid: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    for r in runs:
        print("\t".join([str(r.index), r.cell, r.config, f"{r.duration_s:g}", US.join(r.args)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
