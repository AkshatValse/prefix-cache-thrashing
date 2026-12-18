"""The one parameterised rule of the fleet scorer. No threshold, arm name or plan number is inside: every criterion is an
argument, an argument that is None is not checked, and the thresholds themselves (no_hit_below, hit_above) are measure
parameters set in FleetParams when the measures are taken (the command line refuses to score unless the params file
states both).

The rule reads the measures WITHOUT the moved first turns: ``fm["engines"]`` and ``fm["n_without_hits_end"]``, never the
``*_with_moved`` keys (a moved first turn misses by construction; see measures.engine_measures).

States are the trap_v2 labels (trapped | recovered | draining | indeterminate), or "hit" (the engine ends in the good state:
trap_v2's ``good`` = recovered), or "not_trapped". An argument may be one state or a list of acceptable states.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Union

States = Union[str, Sequence[str], None]


def _wanted(w: States) -> list:
    return [w] if isinstance(w, str) else list(w or [])


def state_matches(state: str, good: bool, wanted: States) -> bool:
    for w in _wanted(wanted):
        if w == "hit" and (good or state == "recovered"):
            return True
        if w == "not_trapped" and state != "trapped":
            return True
        if w not in ("hit", "not_trapped") and state == w:
            return True
    return False


def fleet_rule(fm: Dict[str, Any], *, target_state: States = None, others_state: States = None,
               max_without_hits: Optional[int] = None, min_without_hits: Optional[int] = None) -> Dict[str, Any]:
    """Verdict record for one run's fleet measures ``fm`` (``measures.fleet_measures``).

    target_state       the aimed burst's target engine must be in one of these states (fails if the run has no target);
    others_state       every engine other than the target (every engine if the run has no target) must be in one of these;
    max_without_hits   at most this many engines end without hits (``n_without_hits_end``);
    min_without_hits   at least this many do.
    Returns {"pass": bool | None, "checks": [...]}; ``pass`` is None when no criterion was given."""
    checks = []
    engines: Mapping[str, Mapping[str, Any]] = fm.get("engines") or {}
    tg = fm.get("target")
    if target_state is not None:
        e = engines.get(tg) if tg else None
        ok = bool(e is not None and state_matches(e["state"], bool(e["good"]), target_state))
        checks.append({"check": "target_state", "engine": tg, "wanted": _wanted(target_state),
                       "value": e["state"] if e else None, "ok": ok,
                       **({} if e else {"reason": "no target engine in this run"})})
    if others_state is not None:
        for n in (fm.get("others") if tg else list(engines)) or []:
            e = engines[n]
            checks.append({"check": "others_state", "engine": n, "wanted": _wanted(others_state), "value": e["state"],
                           "ok": state_matches(e["state"], bool(e["good"]), others_state)})
    n_without = fm.get("n_without_hits_end")
    if max_without_hits is not None:
        checks.append({"check": "max_without_hits", "wanted": int(max_without_hits), "value": n_without,
                       "ok": bool(n_without is not None and n_without <= max_without_hits)})
    if min_without_hits is not None:
        checks.append({"check": "min_without_hits", "wanted": int(min_without_hits), "value": n_without,
                       "ok": bool(n_without is not None and n_without >= min_without_hits)})
    return {"pass": (all(c["ok"] for c in checks) if checks else None), "checks": checks}


def arms_rule(fms: Mapping[str, Dict[str, Any]], rules: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Verdict for the arms of one seed: ``fms`` maps an arm name to its fleet measures, ``rules`` an arm name to the keyword
    arguments of ``fleet_rule`` for that arm. The seed passes if every ruled arm is present and passes; a ruled arm that is
    absent is listed under ``missing`` and fails the seed. Arms without a rule are not judged."""
    arms: Dict[str, Any] = {}
    missing = []
    for arm, kw in rules.items():
        if arm not in fms:
            missing.append(arm)
            continue
        arms[arm] = fleet_rule(fms[arm], **dict(kw))
    judged = [a["pass"] for a in arms.values() if a["pass"] is not None]
    ok = bool(not missing and judged and all(judged)) if (judged or missing) else None
    return {"pass": ok, "arms": arms, "missing": missing}
