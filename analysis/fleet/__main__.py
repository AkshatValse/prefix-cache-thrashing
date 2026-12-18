"""python -m analysis.fleet score --run-dir D [--run-dir D2 ...] [--params P.yaml] [--analysis A.yaml] [--set k=v] [--out OUT]

Prints one JSON line per run (NaN written as null) and writes nothing else; with several run dirs (the arms of one seed) one
more line, ``"kind": "seed"``, gives the pairing check and, if the params file has rules, the verdict of the arms.
With ``--out`` it also writes OUT/{per_engine.csv, per_class.csv, hit_bins.csv, fleet_measures.json, fleet_rule.json}.

Params file (YAML), REQUIRED: the scorer refuses to score (exit 2, nothing on stdout) unless it states both thresholds
explicitly under ``measures`` (no_hit_below, hit_above act as criteria, so their defaults are never used silently); both
are printed in every output line under ``criteria``. Every other key is optional:
  measures: {no_hit_below, hit_above (both required), bin_s, pre_from_s, loss_min_followups, lambda_def}   # FleetParams
  rules:    {<arm>: {target_state, others_state, max_without_hits, min_without_hits}, "*": {...}}   # rule.fleet_rule
The engine states and counts the rules read are those without moved first turns; the ``*_with_moved`` measures are
printed and written beside them.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from analysis.params import load_params

from .measures import ScoredRun, pairing, score_run
from .params import FleetParams
from .rule import arms_rule, fleet_rule

DEFAULT_ANALYSIS = Path(__file__).resolve().parents[2] / "configs" / "agentload_analysis.yaml"
_TRAP_KEYS = ("trap_v2", "trap_v2_with_moved")          # full trap_v2 records: kept in Python, not printed


def clean(x: Any) -> Any:
    """JSON-safe copy: NaN / inf -> None, numpy scalars -> python, Paths -> str."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if (math.isnan(x) or math.isinf(x)) else float(x)
    if isinstance(x, Path):
        return str(x)
    return x


def _rule_for(rules: Dict[str, Any], arm: str) -> Optional[Dict[str, Any]]:
    r = rules.get(arm, rules.get("*"))
    return dict(r) if r is not None else None


def _engine_rows(sr: ScoredRun) -> List[Dict[str, Any]]:
    rows = []
    for n, r in sr.engines.items():
        row = {"run_dir": str(sr.fr.dir), "arm": sr.fm["arm"], "seed": sr.fm["seed"]}
        for k, v in r.items():
            if k in _TRAP_KEYS:
                continue
            if k == "gate_wait":
                row.update({f"gate_wait_{kk}": vv for kk, vv in v.items()})
            elif isinstance(v, (list, dict)):
                row[k] = json.dumps(clean(v))
            else:
                row[k] = v
        rows.append(row)
    return rows


def _class_rows(sr: ScoredRun) -> List[Dict[str, Any]]:
    rows = []
    for n, c in sr.classes.items():
        row = {"run_dir": str(sr.fr.dir), "arm": sr.fm["arm"], "seed": sr.fm["seed"], "session_class": n}
        row.update({k: v for k, v in c.items() if k != "gate_wait"})
        row.update({f"gate_wait_{kk}": vv for kk, vv in c["gate_wait"].items()})
        rows.append(row)
    return rows


REQUIRED_MEASURES = ("no_hit_below", "hit_above")      # criteria in effect: the params file must state them


def cmd_score(a: argparse.Namespace) -> int:
    spec = yaml.safe_load(Path(a.params).read_text()) if a.params else {}
    measures = (spec or {}).get("measures") if isinstance(spec, dict) else None
    if isinstance(measures, dict):                        # unknown keys are refused first
        bad = sorted(set(measures) - {f.name for f in dataclasses.fields(FleetParams)})
        if bad:
            FleetParams.from_dict(measures)               # raises with the list of known keys
    missing = [k for k in REQUIRED_MEASURES if not (isinstance(measures, dict) and measures.get(k) is not None)]
    if missing:
        print(f"refusing to score: the params file must state measures.{' and measures.'.join(missing)} explicitly "
              f"({'no --params given' if not a.params else a.params}); both thresholds act as criteria and are never "
              f"taken from the defaults", file=sys.stderr)
        return 2
    try:
        fp = FleetParams.from_dict(measures)
    except ValueError as e:                               # NaN, out of [0, 1], or no_hit_below >= hit_above
        print(f"refusing to score: {e} ({a.params})", file=sys.stderr)
        return 2
    ap = load_params(a.analysis or DEFAULT_ANALYSIS, a.set or [])
    rules = (spec or {}).get("rules") or {}
    criteria = {k: getattr(fp, k) for k in REQUIRED_MEASURES}
    scored: List[ScoredRun] = [score_run(d, ap, fp) for d in a.run_dir]
    verdicts: List[Optional[Dict[str, Any]]] = []
    for sr in scored:
        kw = _rule_for(rules, sr.fm["arm"]) if rules else None
        verdicts.append(fleet_rule(sr.fm, **kw) if kw is not None else None)
        line = {"kind": "run", "run_dir": str(sr.fr.dir), "arm": sr.fm["arm"], "seed": sr.fm["seed"], "criteria": criteria,
                "fleet": sr.fm,
                "engines": {n: {k: v for k, v in r.items() if k not in _TRAP_KEYS} for n, r in sr.engines.items()},
                "rule": verdicts[-1]}
        print(json.dumps(clean(line), sort_keys=False))
    if len(scored) > 1:
        pr = pairing([s.fr for s in scored])
        by_arm: Dict[str, Any] = {}
        dup = []
        for s in scored:
            if s.fm["arm"] in by_arm:
                dup.append(s.fm["arm"])
            by_arm[s.fm["arm"]] = s.fm
        line = {"kind": "seed", "arms": [s.fm["arm"] for s in scored], "duplicate_arms": dup, "criteria": criteria, **pr,
                "rule": arms_rule(by_arm, {k: v for k, v in rules.items() if k != "*"}) if rules else None}
        print(json.dumps(clean(line)))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([r for s in scored for r in _engine_rows(s)]).to_csv(out / "per_engine.csv", index=False)
        pd.DataFrame([r for s in scored for r in _class_rows(s)]).to_csv(out / "per_class.csv", index=False)
        bins = []
        for s in scored:
            b = s.bins.copy()
            b.insert(0, "arm", s.fm["arm"])
            b.insert(0, "run_dir", str(s.fr.dir))
            bins.append(b)
        pd.concat(bins, ignore_index=True).to_csv(out / "hit_bins.csv", index=False)
        (out / "fleet_measures.json").write_text(json.dumps(clean([s.fm for s in scored]), indent=1))
        if rules:
            (out / "fleet_rule.json").write_text(json.dumps(clean(verdicts), indent=1))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.fleet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score", help="score fleet run directories")
    sc.add_argument("--run-dir", action="append", required=True, help="a fleet run directory (repeat for the arms of a seed)")
    sc.add_argument("--out", default=None, help="also write the tables and JSON files here")
    sc.add_argument("--params", default=None, help="YAML with measures: (no_hit_below and hit_above required) and rules:")
    sc.add_argument("--analysis", default=None, help="analysis parameters (default configs/agentload_analysis.yaml)")
    sc.add_argument("--set", action="append", help="override an analysis parameter, key=value")
    sc.set_defaults(fn=cmd_score)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
