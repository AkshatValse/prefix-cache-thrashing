#!/usr/bin/env python3
"""The selection rules of cell B as one pure module (standard library only, Python 3.9 and later).

Fill 2 turns the three measured records (E0a calibration, Stage C curve, E0b stability flags) into the registered rate multiples
and the sizes of the follow-up runs. Every choice that follows the measurements is made HERE, by a function that takes plain numbers
and returns plain data, so that the job can prove (``fill_reproduces``) and the PC can audit that the lists are this module's output
and nothing else. The module's own sha256 goes into the list's header (``fill.rules_sha256``).

Sources of the rules (each function names its own):
  * notes/ICML_TRACE_E2_RULES_2026-11-08.md Sec. 4 (points, monotone edge, drain contingency) and
    notes/ICML_TRACE_E2_RULES_AMENDMENT_2026-11-08.md A1-4 (outcomes (a) to (c)) and A1-11 (rounding, ties up);
  * analysis/prereg.py ``capped_drain`` (lines 323 to 339) and the n_cap rule ``smallest_within_margin`` (lines 374 to 383), re-implemented
    here because the job has no prereg (a parity test compares both on random inputs);
  * COORD/icml-2027/R2_DESIGN_2026-11-16.md A.3 (Stage C layout, E2 arm rotation), E.4 (outcome codes), E.6 (dose sizes).

Exactness. Decisions that depend on a comparison with a tie (the rounding of m1 and m2 to the nearest 0.05, ties up; the margin rule
"strictly inside (1.1, 0.9 hi)") are made on exact fractions of the DECIMAL TEXT of each float (``Fraction(repr(x))``), never on a
binary float product: 0.9 * 1.5 is the float 1.35 and also the float of the text "1.35", and a float evaluation of
floor(20 x + 0.5) / 20 loses a tie that the decimal text keeps (hi = 1.225 gives m1 = 1.075, which must round UP to 1.1). For inputs
that are not within 1e-9 of a tie the two evaluations agree (a test checks that on random inputs). The drain limit and the n_cap rule
use the float arithmetic of analysis/prereg.py, operation by operation, so that they agree with it to the last bit.

Command line (one entry):  python3 cellb_rules.py selection INPUTS.json [--out SELECTION.json]
reads the inputs file (format ``cellb_selection_inputs/1``, see ``SELECTION_HELP``) and writes the selection (``cellb_selection/1``);
the bytes written depend only on the bytes read. Exit 0 written, 1 inputs wrong.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

RULES_VERSION = "cellb_rules/1"
INPUTS_FORMAT = "cellb_selection_inputs/1"
SELECTION_FORMAT = "cellb_selection/1"
STEP = Fraction(1, 20)                       # points are rounded to the nearest 0.05 (A1-11)
OUTCOME_E2 = "e2"
OUTCOME_A, OUTCOME_B, OUTCOME_C, OUTCOME_D = "a", "b", "c", "d"
OUTCOME_ORDER = (OUTCOME_C, OUTCOME_D, OUTCOME_A, OUTCOME_B)       # the first that applies names the outcome (see select(): (a) by the smallest
#                                                                    multiple measured unstable comes before (d), the others follow this order)
OUTCOME_TEXT = {
    OUTCOME_E2: "E2 runs at the registered points",
    OUTCOME_A: "kill condition 4: no point survives the margin rule at hi = min(mu_max/lambda_ref, m*)",
    OUTCOME_B: "no E2: the CAPPED drain does not fit at any registered point",
    OUTCOME_C: "no E2: E0b could not measure 1.25",
    OUTCOME_D: "no E2: Stage C could not measure the curve",
}
E2_ARMS = ("burst", "noburst", "capped")


# ------------------------------------------------------------------------------------------------ exact helpers
class RulesError(ValueError):
    pass


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _dec(x: Any) -> Fraction:
    """The exact value of the decimal text of x (the shortest text that reads back as the same float). Integers are exact."""
    if isinstance(x, bool) or not isinstance(x, (int, float, Fraction)):
        raise RulesError("not a number: %r" % (x,))
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if not math.isfinite(x):
        raise RulesError("not a finite number: %r" % (x,))
    return Fraction(repr(float(x)))


def round_to_step(x: Any, step: Fraction = STEP) -> float:
    """Round to the nearest multiple of ``step`` (0.05), ties up: floor(x / step + 1/2) * step, on exact fractions (A1-11)."""
    return float(Fraction(math.floor(_dec(x) / step + Fraction(1, 2))) * step)


def floor_to_step(x: Any, step: Fraction = STEP) -> float:
    """The largest multiple of ``step`` that is at most x (exact)."""
    return float(Fraction(math.floor(_dec(x) / step)) * step)


# ------------------------------------------------------------------------------------------------ the monotone edge and hi
def monotone_edge(grid: Sequence[Any], stable: Dict[Any, Optional[bool]]) -> Optional[float]:
    """m*: the largest grid multiple such that EVERY grid multiple up to it is stable (E2R Sec. 4, the "monotone edge").

    ``grid`` is the E0b grid; ``stable`` maps a grid multiple (a number or its text) to True (every seed stable), False (not stable) or
    None (not measured after its rerun: counts as not stable, A1-7 rule 5). A multiple of the grid that ``stable`` does not name is
    not measured. None when the smallest grid multiple is not stable (there is then no monotone edge: outcome (a) or (c))."""
    flags: Dict[float, Optional[bool]] = {}
    for k, v in stable.items():
        if v is not None and not isinstance(v, bool):
            raise RulesError("stable flag of %r must be true, false or null, got %r" % (k, v))
        flags[float(k)] = v
    mults = sorted(float(g) for g in grid)
    if len(set(mults)) != len(mults):
        raise RulesError("the E0b grid repeats a multiple: %r" % (list(grid),))
    edge: Optional[float] = None
    for m in mults:
        if flags.get(m) is True:
            edge = m
        else:
            break
    return edge


def hi_of(mu_max: Optional[float], lambda_ref: float, mstar: Optional[float]) -> Tuple[Optional[float], Optional[str]]:
    """hi = min(mu_max / lambda_ref, m*), and which of the two it is ("mu_max" on a tie). (None, None) when either is unknown."""
    if mu_max is None or mstar is None:
        return None, None
    peak = mu_max / lambda_ref
    return (peak, "mu_max") if peak <= mstar else (float(mstar), "m_star")


def thirds(hi: Any, step: Fraction = STEP) -> Tuple[float, float]:
    """m1 = 1 + (hi - 1)/3 and m2 = 1 + 2 (hi - 1)/3, each rounded to the nearest 0.05, ties up (E2R Sec. 4, A1-11)."""
    h = _dec(hi)
    return round_to_step(1 + (h - 1) / 3, step), round_to_step(1 + 2 * (h - 1) / 3, step)


def inside_margin(m: Any, hi: Any, lo: Any = 1.1, hi_frac: Any = 0.9) -> bool:
    """The margin rule: lo < m < hi_frac * hi, strictly, on exact fractions of the decimal texts (lo 1.1, hi_frac 0.9)."""
    return _dec(lo) < _dec(m) < _dec(hi_frac) * _dec(hi)


def margin_points(hi: Optional[float], lo: Any = 1.1, hi_frac: Any = 0.9, step: Fraction = STEP) -> Dict[str, Any]:
    """m1 and m2 of hi and the ones the margin rule keeps: {m1, m2, kept: [{name, mult}]}; all null/empty when hi is None."""
    if hi is None:
        return {"m1": None, "m2": None, "kept": []}
    m1, m2 = thirds(hi, step)
    kept = [{"name": n, "mult": m} for n, m in (("m1", m1), ("m2", m2)) if inside_margin(m, hi, lo, hi_frac)]
    return {"m1": m1, "m2": m2, "kept": kept}


# ------------------------------------------------------------------------------------------------ Stage C: n_cap and the drain limit
def smallest_within_margin(mu_by_n: Dict[Any, Optional[float]], mu_max: Optional[float], margin: float,
                           argmax_n: Optional[int] = None) -> Optional[int]:
    """The CAPPED arm's cap: the smallest n whose mu(n) >= (1 - margin) * mu_max (analysis/prereg.py lines 374 to 383, the same float
    operations); ``argmax_n`` when no n qualifies (the code's fallback)."""
    m = {int(k): v for k, v in mu_by_n.items()}
    ok = sorted(n for n, v in m.items() if v is not None and mu_max is not None and float(v) >= (1.0 - margin) * float(mu_max))
    return ok[0] if ok else argmax_n


def capped_drain_limit(mu_n_cap: float, lambda_ref: float, burst_n: float, duration_s: float, t_burst_s: float, end_window_s: float,
                       fit_frac: float) -> Dict[str, Any]:
    """The CAPPED arm's drain limit L (analysis/prereg.py ``capped_drain``, lines 323 to 339, the same float operations):
    avail = duration - t_burst - end_window; budget = fit_frac * avail; max_lambda = mu_n_cap - burst_n / budget (-inf when the budget
    is not positive); L = max_lambda / lambda_ref. Returns {post_burst_available_s, max_drain_s, max_lambda, max_lambda_mult}."""
    avail = duration_s - t_burst_s - end_window_s
    budget = fit_frac * avail
    max_lam = mu_n_cap - burst_n / budget if budget > 0 else float("-inf")
    return {"post_burst_available_s": avail, "max_drain_s": budget, "max_lambda": max_lam, "max_lambda_mult": max_lam / lambda_ref}


# ------------------------------------------------------------------------------------------------ the drain contingency
def apply_contingency(kept: Sequence[Dict[str, Any]], m1_nominal: Optional[float], limit: float, hi: float,
                      lo: Any = 1.1, hi_frac: Any = 0.9, step: Fraction = STEP) -> Dict[str, Any]:
    """E2R Sec. 4 "Complete drain contingency" with the rounding of A1-11. ``kept`` are the points the margin rule kept (dicts with
    name "m1" or "m2" and mult), ``limit`` is L (the capped drain's max_lambda_mult; -inf when the budget is not positive).
      * m1 above L (nominal m1, even if the margin rule dropped it): m1 is dropped and m2 with it;
      * m2 above L: m2 is replaced by the largest multiple of 0.05 that is <= L, > nominal m1 and strictly inside the margin; none: m2 dropped;
      * nothing above L: the contingency does not fire.
    Returns {points: [{name, mult}], action, old, new}; action is one of did_not_fire, m1_and_m2_dropped, m2_replaced, m2_dropped,
    nothing_to_apply (no point had survived the margin rule)."""
    pts = [dict(p) for p in kept]
    if not pts:
        return {"points": [], "action": "nothing_to_apply", "old": None, "new": None}
    if m1_nominal is not None and m1_nominal > limit:
        return {"points": [], "action": "m1_and_m2_dropped", "old": [p["mult"] for p in pts], "new": None}
    out: List[Dict[str, Any]] = []
    action, old, new = "did_not_fire", None, None
    for p in pts:
        if p["name"] == "m2" and p["mult"] > limit:
            old = p["mult"]
            cand = floor_to_step(limit, step) if math.isfinite(limit) else None
            if cand is not None and m1_nominal is not None and cand > m1_nominal and cand <= limit and inside_margin(cand, hi, lo, hi_frac):
                out.append({"name": "m2", "mult": cand})
                action, new = "m2_replaced", cand
            else:
                action = "m2_dropped"
        else:
            out.append(p)
    return {"points": out, "action": action, "old": old, "new": new}


# ------------------------------------------------------------------------------------------------ layouts
def e2_arm_order(seed: int, rate_index: int) -> List[str]:
    """The order of the three E2 arms in the job of (rate, seed): rotate([burst, noburst, capped], (seed + rate_index) mod 3) to the
    left, rate_index 0 for m1 and 1 for m2 (design A.3)."""
    k = (int(seed) + int(rate_index)) % 3
    return list(E2_ARMS[k:]) + list(E2_ARMS[:k])


def stagec_layout(grid: Sequence[int], jobs: int = 4) -> List[List[int]]:
    """Stage C: sort the grid ascending; job j holds the values at indices j, j + jobs, j + 2 jobs, ..., in order rotated LEFT by j
    (design A.3). A node offset then shifts one point in four, not one end of the curve."""
    g = sorted(int(x) for x in grid)
    if jobs < 1 or len(g) % jobs != 0:
        raise RulesError("the grid of %d values does not divide into %d jobs" % (len(g), jobs))
    out = []
    for j in range(jobs):
        vals = g[j::jobs]
        k = j % len(vals)
        out.append(vals[k:] + vals[:k])
    return out


def stagec_extra_layout(populations: Sequence[int], seeds: Sequence[int]) -> List[Tuple[int, List[int]]]:
    """The extra jobs of Stage C's peak window (round-3 point 2b): one per seed, in the order of ``seeds``. Job k (k = 1 for the first seed, 2
    for the second) holds one run at every population, ascending and rotated LEFT by k places (k mod the number of populations), with that
    seed. Returns [(seed, [populations in run order]), ...]; job k is named sc_x<k> and its runs sc_n<n>_s<seed> by the list generator."""
    ps = [int(x) for x in populations]
    if not ps or len(set(ps)) != len(ps):
        raise RulesError("the populations of the peak window must be a non-empty list of distinct values, got %r" % (list(populations),))
    ps.sort()
    out = []
    for k, s in enumerate(seeds, 1):
        r = k % len(ps)
        out.append((int(s), ps[r:] + ps[:r]))
    return out


def dose_sizes(burst_n: int, series: Sequence[int], count: int = 4) -> List[int]:
    """The dose probe's sizes (design E.6): the two series members below and the two above the E2 burst size, filled from the other
    side when one side has fewer than two (the next nearest member of the other side). Returned ascending. burst_n itself is the fifth
    point (the E2 BURST run) and is never a dose size. Fewer than ``count`` other members is an error."""
    if count < 2 or count % 2:
        raise RulesError("count must be an even number of at least 2, got %r" % (count,))
    s = sorted(set(int(x) for x in series))
    below = [x for x in s if x < burst_n]
    above = [x for x in s if x > burst_n]
    if len(below) + len(above) < count:
        raise RulesError("the series %r has only %d members other than the burst size %d, need %d" % (s, len(below) + len(above), burst_n, count))
    half = count // 2
    nb, na = min(half, len(below)), min(half, len(above))
    if nb < half:
        na = min(len(above), count - nb)
    if na < half:
        nb = min(len(below), count - na)
    take_below = below[len(below) - nb:] if nb else []
    return take_below + above[:na]


# ------------------------------------------------------------------------------------------------ the selection
_PARAMS_OPTIONAL = ("stagec_jobs", "dose_count")   # jobs that hold the Stage C grid (default 4, the registered layout) and the number of dose
#                                                    sizes (default 4); the rehearsal profile has 1 and 2
_PARAMS = ("round", "lo", "hi_frac", "fit_frac", "end_window_s", "n_cap_margin", "min_valid_grid_points", "duration_s", "t_burst_s",
           "burst_n", "dose_series", "seeds_e2")
SELECTION_HELP = """\
inputs (cellb_selection_inputs/1), every key required:
  lambda_ref   the E0a reference rate (lambda_miss_turns_based), a positive number
  stagec       {grid: [the 16 registered n], mu_by_n: {"<n>": mu or null} (null: no valid run at that n),
                mu_max: number or null (the curve's maximum; the maximum of mu_by_n when null), argmax_n: int or null}
  e0b          {grid: [the registered multiples], stable: {"<mult>": true | false | null}} (null: not measured after its rerun)
  params       {round: 0.05, lo: 1.1, hi_frac: 0.9, fit_frac, end_window_s, n_cap_margin, min_valid_grid_points,
                duration_s, t_burst_s, burst_n, dose_series: [ints], seeds_e2: [ints], stagec_jobs and dose_count (optional, default 4 each)}
                (the numbers of freeze_inputs.json)
output (cellb_selection/1): rules (rules_version), inputs_sha256, lambda_ref, stagec {...}, e0b {...}, hi, hi_source, m1_nominal,
  m2_nominal, points_after_margin, drain {...}, contingency {...}, points [floats], points_named [{name, mult}], outcome {code, text,
  applicable}, and for outcome "e2" only: dose_sizes, e2_arm_orders {"<seed>": {"m1": [...], "m2": [...]}}, stagec_layout (else null).
"""


def _req(d: Dict[str, Any], keys: Sequence[str], where: str, optional: Sequence[str] = ()) -> None:
    for k in keys:
        if k not in d:
            raise RulesError("%s: missing key %r" % (where, k))
    for k in d:
        if k not in keys and k not in optional:
            raise RulesError("%s: unknown key %r" % (where, k))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def select(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The selection of fill 2 from the inputs of ``SELECTION_HELP``. Pure and deterministic: the same inputs, the same output."""
    _req(inputs, ("format", "lambda_ref", "stagec", "e0b", "params"), "inputs")
    if inputs["format"] != INPUTS_FORMAT:
        raise RulesError("inputs.format must be %r, got %r" % (INPUTS_FORMAT, inputs["format"]))
    lam = inputs["lambda_ref"]
    if not (_is_num(lam) and lam > 0):
        raise RulesError("lambda_ref must be a positive number, got %r" % (lam,))
    sc, eb, p = inputs["stagec"], inputs["e0b"], inputs["params"]
    _req(sc, ("grid", "mu_by_n", "mu_max", "argmax_n"), "stagec")
    _req(eb, ("grid", "stable"), "e0b")
    _req(p, _PARAMS, "params", _PARAMS_OPTIONAL)
    if _dec(p["round"]) != STEP:
        raise RulesError("params.round must be 0.05, got %r" % (p["round"],))
    for k in ("lo", "hi_frac", "fit_frac", "end_window_s", "n_cap_margin", "duration_s", "t_burst_s", "burst_n"):
        if not _is_num(p[k]):
            raise RulesError("params.%s must be a number, got %r" % (k, p[k]))
    if not sc["grid"] or not eb["grid"] or not isinstance(sc["grid"], list) or not isinstance(eb["grid"], list):
        raise RulesError("stagec.grid and e0b.grid must be non-empty lists")
    grid = sorted(int(n) for n in sc["grid"])
    mu_by_n: Dict[int, Optional[float]] = {}
    for k, v in sc["mu_by_n"].items():
        if v is not None and not _is_num(v):
            raise RulesError("stagec.mu_by_n[%r] must be a number or null, got %r" % (k, v))
        if int(k) not in grid:
            raise RulesError("stagec.mu_by_n names n=%s, which is not in the grid" % k)
        mu_by_n[int(k)] = v
    valid = sorted(n for n in grid if mu_by_n.get(n) is not None)
    mu_max = sc["mu_max"]
    if mu_max is None and valid:
        mu_max = max(float(mu_by_n[n]) for n in valid)
    n_cap = smallest_within_margin(mu_by_n, mu_max, float(p["n_cap_margin"]), sc["argmax_n"]) if valid else None
    mu_n_cap = mu_by_n.get(n_cap) if n_cap is not None else None
    mstar = monotone_edge(eb["grid"], eb["stable"])
    first_mult = min(float(g) for g in eb["grid"])
    first_flag = {float(k): v for k, v in eb["stable"].items()}.get(first_mult)
    hi, hi_src = hi_of(mu_max, lam, mstar)
    mp = margin_points(hi, p["lo"], p["hi_frac"])
    drain: Dict[str, Any] = {"n_cap": n_cap, "mu_n_cap": mu_n_cap, "L": None, "L_note": "no n_cap" if mu_n_cap is None else None}
    cont: Dict[str, Any] = {"points": [], "action": "nothing_to_apply", "old": None, "new": None}
    if mu_n_cap is not None:
        d = capped_drain_limit(float(mu_n_cap), float(lam), float(p["burst_n"]), float(p["duration_s"]), float(p["t_burst_s"]),
                               float(p["end_window_s"]), float(p["fit_frac"]))
        limit = d["max_lambda_mult"]
        drain.update(post_burst_available_s=d["post_burst_available_s"], max_drain_s=d["max_drain_s"],
                     max_lambda=d["max_lambda"] if math.isfinite(d["max_lambda"]) else None,
                     L=limit if math.isfinite(limit) else None, L_note=None if math.isfinite(limit) else "the post-burst budget is not positive")
        if hi is not None:
            cont = apply_contingency(mp["kept"], mp["m1"], limit, hi, p["lo"], p["hi_frac"])
    # the outcome (E.4): every code that applies is listed; (c) names the outcome, then (a) by the smallest multiple, then the first of (d), (a), (b)
    applicable: List[str] = []
    if first_flag is None:
        applicable.append(OUTCOME_C)
    if len(valid) < int(p["min_valid_grid_points"]):
        applicable.append(OUTCOME_D)
    # (a) by the smallest multiple: A1-4 (a) "includes 1.25 measured unstable in E0b. m* then does not exist": that is decidable WITHOUT the curve, so it
    # names the outcome even when (d) applies too (E.4 gives (d) no precedence over a registered kill condition). With the smallest multiple NOT measured
    # (null) it is (c) that applies and (a) cannot be read.
    a_by_smallest = first_flag is False
    if a_by_smallest:
        applicable.append(OUTCOME_A)
    elif hi is not None:                                      # (a) or (b) from the curve: hi exists (the curve and a monotone edge)
        if not mp["kept"]:
            applicable.append(OUTCOME_A)
        elif mu_n_cap is None:
            raise RulesError("points survive the margin rule but the drain limit cannot be computed (no valid n_cap)")
        elif not cont["points"]:
            applicable.append(OUTCOME_B)
    # (hi None with m* present means there is no curve: (d) names it, and (a) and (b) cannot be read)
    if OUTCOME_C in applicable:
        code = OUTCOME_C
    elif a_by_smallest:
        code = OUTCOME_A
    else:
        code = next((c for c in OUTCOME_ORDER if c in applicable), OUTCOME_E2)
    points = cont["points"] if code == OUTCOME_E2 else []
    out: Dict[str, Any] = {
        "format": SELECTION_FORMAT, "rules": RULES_VERSION,
        "inputs_sha256": hashlib.sha256(canonical_json(inputs).encode("utf-8")).hexdigest(),
        "lambda_ref": lam,
        "stagec": {"grid": grid, "valid_grid_points": len(valid), "valid_n": valid, "mu_max": mu_max,
                   "peak_ratio": None if mu_max is None else mu_max / lam, "n_cap": n_cap, "mu_n_cap": mu_n_cap,
                   "n_cap_rule": "smallest_within_margin", "n_cap_margin": p["n_cap_margin"]},
        "e0b": {"m_star": mstar, "smallest_mult_flag": first_flag},
        "hi": hi, "hi_source": hi_src, "m1_nominal": mp["m1"], "m2_nominal": mp["m2"], "points_after_margin": mp["kept"],
        "drain": drain, "contingency": cont,
        "points": [x["mult"] for x in points], "points_named": points,
        "outcome": {"code": code, "text": OUTCOME_TEXT[code], "applicable": applicable},
        "dose_sizes": None, "e2_arm_orders": None, "stagec_layout": stagec_layout(grid, int(p.get("stagec_jobs", 4))) if code == OUTCOME_E2 else None}
    if code == OUTCOME_E2:
        out["dose_sizes"] = dose_sizes(int(p["burst_n"]), p["dose_series"], int(p.get("dose_count", 4)))
        out["e2_arm_orders"] = {str(int(s)): {x["name"]: e2_arm_order(int(s), 0 if x["name"] == "m1" else 1) for x in points}
                                for s in p["seeds_e2"]}
    return out


# ------------------------------------------------------------------------------------------------ command line
def cmd_selection(a: argparse.Namespace) -> int:
    try:
        with open(a.inputs, "r", encoding="utf-8") as fh:
            inputs = json.load(fh)
    except (OSError, ValueError) as e:
        print("cannot read the inputs %s: %s" % (a.inputs, e), file=sys.stderr)
        return 1
    try:
        sel = select(inputs)
    except RulesError as e:
        print("inputs refused: %s" % e, file=sys.stderr)
        return 1
    text = canonical_json(sel)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    print("selection outcome=%s points=%s" % (sel["outcome"]["code"], ",".join("%g" % x for x in sel["points"]) or "-"),
          file=sys.stderr if not a.out else sys.stdout)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="cellb_rules.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selection", help="the selection of fill 2", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="selection INPUTS.json [--out SELECTION.json]\n\n" + SELECTION_HELP)
    p.add_argument("inputs", metavar="INPUTS.json")
    p.add_argument("--out", default=None, help="write the selection here (default: standard output)")
    p.set_defaults(fn=cmd_selection)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
