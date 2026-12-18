"""Parameters of the fleet scorer. Every number the measures use sits here or in analysis.params.AnalysisParams (the
existing trap_v2 / windows blocks); none is hidden in the code. The pass/fail thresholds of a test are NOT here: they are
arguments of ``rule.fleet_rule`` and are fixed in the test's plan. no_hit_below and hit_above act as criteria all the
same: the defaults below serve the Python API and the tests only; the command line refuses a params file that does not
state both."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional

LAMBDA_DEFS = ("admit", "inflow")


@dataclass
class FleetParams:
    bin_s: float = 100.0                 # width of the hit-fraction bins (hit_bins)
    no_hit_below: float = 0.2            # an engine "has no hits" at the end if its end hit value is <= this
    hit_above: float = 0.8               # an engine "had hits before the burst" if its pre-burst hit value is > this
    pre_from_s: Optional[float] = None   # start of the pre-burst window; None = half of the burst time
    loss_min_followups: int = 5          # a bin counts for the time of loss only with at least this many follow-ups
    lambda_def: str = "admit"            # lambda_e: "admit" = admissions homed at e / run length; "inflow" = + moves in

    def __post_init__(self) -> None:
        if self.bin_s <= 0:
            raise ValueError("bin_s must be > 0")
        if self.lambda_def not in LAMBDA_DEFS:
            raise ValueError(f"lambda_def must be {'|'.join(LAMBDA_DEFS)}, got {self.lambda_def!r}")
        lo, hi = self.no_hit_below, self.hit_above
        ok = True
        try:
            lo, hi = float(lo), float(hi)
            ok = math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo < hi <= 1.0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"need finite 0 <= no_hit_below < hit_above <= 1, got no_hit_below={self.no_hit_below!r}, "
                             f"hit_above={self.hit_above!r}")

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "FleetParams":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = sorted(set(d) - known)
        if bad:
            raise ValueError(f"unknown fleet measure parameter(s) {bad}; known: {sorted(known)}")
        return cls(**d)
