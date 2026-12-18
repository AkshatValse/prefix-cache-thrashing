"""slurm/delta/cellb_rules.py: the selection rules of cell B as pure functions (design R2_DESIGN_2026-11-16.md A.3, A.6 step 2, E.4, E.6).

Nothing here needs a cluster or an engine. analysis/prereg.py is imported by this test ONLY (the module under test cannot import it: the job
has no prereg), to prove that the re-implemented drain limit and n_cap rule agree with it to the last bit on random inputs.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import itertools
import json
import math
import random
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("t_cellb_rules", str(REPO / "slurm" / "delta" / "cellb_rules.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["t_cellb_rules"] = mod
    spec.loader.exec_module(mod)
    return mod


cr = _load()
GRID_E0B = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


# ------------------------------------------------------------------------------------------------ the table of Sec. 4
TABLE = [   # hi, nominal m1, nominal m2, the points the margin rule keeps (E2R Sec. 4 table; 3.0 is before the contingency)
    (1.25, 1.1, 1.15, []),
    (1.5, 1.15, 1.35, [("m1", 1.15)]),
    (1.75, 1.25, 1.5, [("m1", 1.25), ("m2", 1.5)]),
    (2.0, 1.35, 1.65, [("m1", 1.35), ("m2", 1.65)]),
    (2.5, 1.5, 2.0, [("m1", 1.5), ("m2", 2.0)]),
    (3.0, 1.65, 2.35, [("m1", 1.65), ("m2", 2.35)]),
]


@pytest.mark.parametrize("hi,m1,m2,kept", TABLE, ids=["hi%g" % t[0] for t in TABLE])
def test_every_row_of_the_rule_notes_table(hi, m1, m2, kept):
    assert cr.thirds(hi) == (m1, m2)
    mp = cr.margin_points(hi)
    assert (mp["m1"], mp["m2"]) == (m1, m2)
    assert [(p["name"], p["mult"]) for p in mp["kept"]] == kept


def test_the_row_of_hi_1_5_drops_1_35_because_it_is_not_below_0_9_hi_and_the_row_of_1_25_keeps_nothing():
    assert cr.inside_margin(1.35, 1.5) is False and cr.inside_margin(1.34, 1.5) is True
    assert cr.margin_points(1.25)["kept"] == []
    assert cr.margin_points(None) == {"m1": None, "m2": None, "kept": []}


def test_the_contingency_row_of_hi_3_0_in_the_notes_expected_values():
    # E2R Sec. 4: at hi 3.0 the points are 1.65 and 2.35 before the contingency; with L 2.27 m2 becomes 2.25 (B2f, n_cap 12)
    mp = cr.margin_points(3.0)
    c = cr.apply_contingency(mp["kept"], mp["m1"], 2.27, 3.0)
    assert c["action"] == "m2_replaced" and c["old"] == 2.35 and c["new"] == 2.25
    assert [p["mult"] for p in c["points"]] == [1.65, 2.25]


# ------------------------------------------------------------------------------------------------ rounding (A1-11: nearest 0.05, ties up)
def test_rounding_ties_go_up_and_are_exact():
    for k in range(20, 61):
        tie = round(k / 20 + 0.025, 3)             # a float whose decimal text is a tie, e.g. 1.075
        assert cr.round_to_step(tie) == (k + 1) / 20, tie
        assert cr.round_to_step(tie - 1e-9) == k / 20, tie
        assert cr.round_to_step(tie + 1e-9) == (k + 1) / 20, tie
        assert cr.round_to_step(k / 20) == k / 20
    assert cr.round_to_step(Fraction(43, 40)) == 1.1          # 1.075 as a fraction
    assert cr.thirds(1.225) == (1.1, 1.15)                    # m1 = 1.075 is a tie: up to 1.1, which the margin rule then drops
    assert cr.thirds(1.675) == (1.25, 1.45)                   # m1 = 1.225 is a tie: up to 1.25
    assert cr.margin_points(1.225)["kept"] == []


def test_the_exact_rounding_agrees_with_the_float_formula_away_from_ties():
    rnd = random.Random(7)
    for _ in range(600):
        hi = rnd.uniform(1.0, 4.0)
        x1, x2 = 1 + (hi - 1) / 3, 1 + 2 * (hi - 1) / 3
        near_tie = any(abs(20 * x - 0.5 - round(20 * x - 0.5)) < 1e-9 for x in (x1, x2))
        if near_tie:
            continue
        assert cr.thirds(hi) == (math.floor(20 * x1 + 0.5) / 20, math.floor(20 * x2 + 0.5) / 20), hi


def test_floor_to_step_is_exact():
    assert cr.floor_to_step(2.3) == 2.3 and cr.floor_to_step(2.27) == 2.25 and cr.floor_to_step(2.2999999) == 2.25
    assert cr.floor_to_step(1.35) == 1.35


# ------------------------------------------------------------------------------------------------ the margin rule
def test_the_margin_rule_is_strict_at_both_ends():
    assert cr.inside_margin(1.1, 2.0) is False and cr.inside_margin(1.15, 2.0) is True
    assert cr.inside_margin(1.8, 2.0) is False and cr.inside_margin(1.75, 2.0) is True
    assert cr.inside_margin(2.25, 2.5) is False and cr.inside_margin(2.2, 2.5) is True
    assert cr.inside_margin(1.1000000001, 2.0) is True and cr.inside_margin(1.0999999999, 2.0) is False
    # the product 0.9 * 1.5 and the text 1.35 are the same number: the exact reading keeps the strict bound where a float product could not
    assert cr.inside_margin(1.35, 1.5) is False


# ------------------------------------------------------------------------------------------------ the monotone edge and hi
def test_monotone_edge():
    allst = {str(m): True for m in GRID_E0B}
    assert cr.monotone_edge(GRID_E0B, allst) == 3.0
    assert cr.monotone_edge(GRID_E0B, dict(allst, **{"2.0": False})) == 1.75              # every multiple up to the edge is stable
    assert cr.monotone_edge(GRID_E0B, dict(allst, **{"2.0": False, "2.5": True})) == 1.75   # a stable rate above an unstable one does not count
    assert cr.monotone_edge(GRID_E0B, dict(allst, **{"1.25": False})) is None              # no edge when the smallest multiple is unstable
    assert cr.monotone_edge(GRID_E0B, dict(allst, **{"1.25": None})) is None               # not measured counts as not stable
    assert cr.monotone_edge(GRID_E0B, dict(allst, **{"1.75": None})) == 1.5
    flags = dict(allst)
    del flags["1.75"]
    assert cr.monotone_edge(GRID_E0B, flags) == 1.5                                         # a rate that is not named is not measured
    assert cr.monotone_edge([], {}) is None
    assert cr.monotone_edge([3.0, 1.25, 1.5], {"1.25": True, "1.5": True, "3.0": True}) == 3.0      # the grid is sorted
    with pytest.raises(cr.RulesError):
        cr.monotone_edge(GRID_E0B, {"1.25": 1})
    with pytest.raises(cr.RulesError):
        cr.monotone_edge([1.25, 1.25], {"1.25": True})


def test_hi_is_the_smaller_of_the_peak_ratio_and_the_edge():
    assert cr.hi_of(0.10, 0.05, 3.0) == (2.0, "mu_max")
    assert cr.hi_of(0.20, 0.05, 2.5) == (2.5, "m_star")
    assert cr.hi_of(0.125, 0.05, 2.5) == (2.5, "mu_max")             # a tie names mu_max
    assert cr.hi_of(None, 0.05, 2.5) == (None, None) and cr.hi_of(0.1, 0.05, None) == (None, None)


# ------------------------------------------------------------------------------------------------ the drain contingency
def test_contingency_does_not_fire_when_both_points_fit():
    mp = cr.margin_points(2.5)
    c = cr.apply_contingency(mp["kept"], mp["m1"], 2.27, 2.5)
    assert c["action"] == "did_not_fire" and [p["mult"] for p in c["points"]] == [1.5, 2.0]
    c = cr.apply_contingency(mp["kept"], mp["m1"], 2.0, 2.5)           # m2 = L is not above L
    assert c["action"] == "did_not_fire"


@pytest.mark.parametrize("limit,new", [(1.99, 1.95), (1.95, 1.95), (1.9, 1.9), (1.6, 1.6), (1.5499, 1.5)])
def test_m2_above_L_is_replaced_by_the_largest_multiple_of_0_05_that_is_at_most_L_and_above_m1(limit, new):
    mp = cr.margin_points(2.5)                                         # 1.5 and 2.0
    c = cr.apply_contingency(mp["kept"], mp["m1"], limit, 2.5)
    if new > 1.5:
        assert c["action"] == "m2_replaced" and c["old"] == 2.0 and c["new"] == new
        assert [p["mult"] for p in c["points"]] == [1.5, new]
    else:                                                              # 1.5 is not above m1 = 1.5: m2 is dropped, m1 stays
        assert c["action"] == "m2_dropped" and [p["mult"] for p in c["points"]] == [1.5]


def test_m2_with_nothing_above_m1_is_dropped_and_m1_stays():
    mp = cr.margin_points(2.5)
    c = cr.apply_contingency(mp["kept"], mp["m1"], 1.5, 2.5)           # L = m1: the largest multiple <= L is 1.5, not above m1
    assert c["action"] == "m2_dropped" and c["old"] == 2.0 and c["new"] is None and [p["mult"] for p in c["points"]] == [1.5]


def test_m1_above_L_drops_m1_and_m2_with_it_and_nothing_is_left():
    mp = cr.margin_points(2.5)
    for limit in (1.49, 0.0, -3.0, float("-inf")):
        c = cr.apply_contingency(mp["kept"], mp["m1"], limit, 2.5)
        assert c["action"] == "m1_and_m2_dropped" and c["points"] == [], limit


def test_the_contingency_with_only_m1_kept_and_with_nothing_kept():
    mp = cr.margin_points(1.5)                                          # only 1.15
    assert cr.apply_contingency(mp["kept"], mp["m1"], 1.2, 1.5)["action"] == "did_not_fire"
    assert cr.apply_contingency(mp["kept"], mp["m1"], 1.1, 1.5)["points"] == []
    assert cr.apply_contingency([], None, 1.0, 1.25)["action"] == "nothing_to_apply"


def test_m2_alone_kept_uses_the_nominal_m1_for_the_replacement_and_for_the_drop():
    kept = [{"name": "m2", "mult": 2.0}]                                # m1 was dropped by the margin rule
    c = cr.apply_contingency(kept, 1.05, 1.7, 2.6)
    assert c["action"] == "m2_replaced" and c["new"] == 1.7
    c = cr.apply_contingency(kept, 1.05, 1.0, 2.6)                      # nominal m1 1.05 > L 1.0: m2 goes too
    assert c["points"] == [] and c["action"] == "m1_and_m2_dropped"
    c = cr.apply_contingency(kept, 1.05, 1.05, 2.6)                     # the largest multiple <= L is 1.05, not inside the margin (1.1, ..)
    assert c["points"] == [] and c["action"] == "m2_dropped"


# ------------------------------------------------------------------------------------------------ the drain limit and n_cap: parity with prereg
def test_capped_drain_limit_parity_with_prereg_on_random_inputs():
    from analysis import prereg as pr_mod
    rnd = random.Random(11)
    for i in range(500):
        mu = rnd.uniform(0.001, 0.4)
        lam = rnd.uniform(0.005, 0.2)
        burst = rnd.choice([25, 40, 50, 60, 100, 200, rnd.uniform(1, 500)])
        dur = rnd.choice([8700.0, 3000.0, rnd.uniform(1000, 12000)])
        tb = rnd.choice([1200.0, 60.0, rnd.uniform(0, 3000)])
        ew = rnd.choice([300.0, rnd.uniform(0, 900)])
        fit = rnd.choice([0.8, rnd.uniform(0.1, 1.0)])
        want = pr_mod.capped_drain(mu, lam, burst, dur, tb, ew, fit, [1.5])
        got = cr.capped_drain_limit(mu, lam, burst, dur, tb, ew, fit)
        assert got["max_lambda_mult"] == want["max_lambda_mult"], i
        assert got["max_lambda"] == want["max_lambda"] and got["max_drain_s"] == want["max_drain_s"], i
        assert got["post_burst_available_s"] == want["post_burst_available_s"], i
    # a budget that is not positive
    g = cr.capped_drain_limit(0.1, 0.05, 100, 1000.0, 800.0, 300.0, 0.8)
    assert g["max_lambda"] == float("-inf") and g["max_lambda_mult"] == float("-inf")


def _prereg_fixture():
    from analysis import prereg as pr_mod
    from analysis.closed import mu_curve
    from helpers_analysis import params
    label = "sglang-fcfs-r1"
    cp = dict(n_grid=[16, 20, 24, 32, 48, 96, 300], lpm_n=[48, 300], n_inf=300, mu_estimator="sessions", argmax_margin_warn=0.05)
    cal = {"lambda_miss": 0.0415, "lambda_miss_turns_based": 0.0415, "all_miss_uncached_tokens_per_s": 1000.0, "hardware": "synthetic"}
    e0b = {"by_label": {label: {"largest_all_stable_mult": 2.5, "first_unstable_mult_above": 3.0, "monotone": True, "hardware": ["synthetic"]}}}
    e2 = {"run": {"duration_s": 8700}, "arrivals": {"analysis_t_burst_s": 1200, "burst": {"n": 200, "t_s": 1200, "width_s": 60}}}
    tmpl = pr_mod.load_prereg(REPO / "configs" / "agentload_prereg_template.yaml")
    p = params()

    def curve(mus):
        pts = pd.DataFrame([dict(label=label, seed=0, n=n, mu_sessions=m, mu_turns_based=m, turns_per_s=1.0, hit_frac_turns=0.9,
                                 hit_frac_followup=0.9, cached_frac_tokens=0.9, queue_mean=0.0, aborted=False, hardware="synthetic")
                            for n, m in zip(cp["n_grid"], mus)])
        return json.loads(json.dumps(mu_curve(pts, cp)))

    def fill(mus):
        return pr_mod.fill(copy.deepcopy(tmpl), curve(mus), cal, e0b=e0b, e2_cfg=e2, lambda_mults=[1.3], rule="r", p=p,
                           n_cap_rule="smallest_within_margin"), p

    return fill, cal, label


def test_n_cap_rule_and_drain_limit_parity_with_prereg_fill_on_random_curves():
    fill, cal, label = _prereg_fixture()
    rnd = random.Random(5)
    n_grid = [16, 20, 24, 32, 48, 96, 300]
    for i in range(120):
        peak = rnd.uniform(0.05, 0.4)
        mus = []
        for _ in n_grid:                      # many values close to the peak, so that the 5 % margin decides
            mus.append(peak * rnd.choice([1.0, 0.99, 0.96, 0.951, 0.9501, 0.949, 0.9, rnd.uniform(0.2, 1.0)]))
        f, p = fill(mus)
        m = f["measured"]
        mu_by_n = {n: v for n, v in m["mu_by_n"].items()}
        n_cap = cr.smallest_within_margin(mu_by_n, m["mu_max"], float(p.raw["closed"]["argmax_margin_warn"]), m["n_cap_argmax"])
        assert n_cap == m["n_cap"], (i, mus)
        d = f["predicted_boundaries"]["capped_drain"]
        got = cr.capped_drain_limit(float(m["mu_n_cap"]), float(cal["lambda_miss_turns_based"]), 200.0, 8700.0, 1200.0,
                                    float(p.trap_v2["end_window_s"]), 0.8)
        assert got["max_lambda_mult"] == d["max_lambda_mult"] and got["max_lambda"] == d["max_lambda"], i


def test_smallest_within_margin_edges():
    mu = {16: 0.10, 20: 0.095, 24: 0.0949, 32: 0.2}
    assert cr.smallest_within_margin(mu, 0.2, 0.05, 32) == 32
    assert cr.smallest_within_margin({16: 0.19, 20: 0.1, 24: 0.2}, 0.2, 0.05, 24) == 16        # 0.19 >= 0.95 * 0.2 (float, as prereg)
    assert cr.smallest_within_margin({16: None, 20: 0.2}, 0.2, 0.05, 20) == 20
    assert cr.smallest_within_margin({16: None}, None, 0.05, 7) == 7                           # nothing qualifies: the argmax
    assert cr.smallest_within_margin({"16": 0.2}, 0.2, 0.05, None) == 16                       # keys from JSON are texts


# ------------------------------------------------------------------------------------------------ layouts
def test_e2_arm_order_rotation_gives_counts_of_3_3_2_per_order():
    assert cr.e2_arm_order(0, 0) == ["burst", "noburst", "capped"]
    assert cr.e2_arm_order(1, 0) == ["noburst", "capped", "burst"]
    assert cr.e2_arm_order(2, 0) == ["capped", "burst", "noburst"]
    assert cr.e2_arm_order(3, 0) == cr.e2_arm_order(0, 0) and cr.e2_arm_order(0, 1) == cr.e2_arm_order(1, 0)
    orders = Counter(tuple(cr.e2_arm_order(s, r)) for s in range(4) for r in range(2))
    assert sorted(orders.values()) == [2, 3, 3] and len(orders) == 3
    assert all(sorted(o) == ["burst", "capped", "noburst"] for o in orders)


def test_stage_c_layout_is_four_jobs_of_four_points_rotated_left_by_the_job_number():
    grid = [96, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88]
    lay = cr.stagec_layout(grid)
    g = sorted(grid)
    assert lay[0] == [g[0], g[4], g[8], g[12]]
    assert lay[1] == [g[5], g[9], g[13], g[1]]
    assert lay[2] == [g[10], g[14], g[2], g[6]]
    assert lay[3] == [g[15], g[3], g[7], g[11]]
    assert sorted(x for job in lay for x in job) == g                  # every point once
    with pytest.raises(cr.RulesError):
        cr.stagec_layout(grid[:15])


def test_stage_c_extra_layout_is_one_job_per_seed_of_the_ascending_populations_rotated_left_by_the_job_number():
    ps = [16, 20, 24, 32, 40]
    assert cr.stagec_extra_layout(ps, [1, 2]) == [(1, [20, 24, 32, 40, 16]), (2, [24, 32, 40, 16, 20])]
    assert cr.stagec_extra_layout([40, 16, 32, 20, 24], (1, 2)) == cr.stagec_extra_layout(ps, [1, 2])      # sorted first, whatever the order given
    assert cr.stagec_extra_layout([8], [1, 2]) == [(1, [8]), (2, [8])]                                       # one population: the rotation is k mod 1
    assert cr.stagec_extra_layout([8, 16], [1, 2]) == [(1, [16, 8]), (2, [8, 16])]                          # two: k = 2 is no rotation
    assert cr.stagec_extra_layout(ps, [5]) == [(5, [20, 24, 32, 40, 16])]
    assert cr.stagec_extra_layout(ps, []) == []
    with pytest.raises(cr.RulesError):
        cr.stagec_extra_layout([], [1, 2])
    with pytest.raises(cr.RulesError):
        cr.stagec_extra_layout([16, 16, 20], [1, 2])
    src = ast.parse((REPO / "slurm" / "delta" / "cellb_rules.py").read_text(encoding="utf-8"), feature_version=(3, 9))
    assert "stagec_extra_layout" in {n.name for n in ast.walk(src) if isinstance(n, ast.FunctionDef)}


SERIES = [25, 40, 50, 60, 100, 200]


@pytest.mark.parametrize("burst,expect", [(100, [40, 50, 60, 200]), (60, [40, 50, 100, 200]), (50, [25, 40, 60, 100]),
                                          (25, [40, 50, 60, 100]), (200, [40, 50, 60, 100]), (40, [25, 50, 60, 100])])
def test_dose_sizes_two_below_and_two_above_filled_from_the_other_side(burst, expect):
    assert cr.dose_sizes(burst, SERIES) == expect
    assert burst not in cr.dose_sizes(burst, SERIES)


def test_dose_sizes_refuses_a_series_that_is_too_short():
    with pytest.raises(cr.RulesError):
        cr.dose_sizes(100, [25, 40, 100, 200])
    assert cr.dose_sizes(100, [25, 40, 100, 200, 300]) == [25, 40, 200, 300]
    with pytest.raises(cr.RulesError):
        cr.dose_sizes(100, SERIES, count=3)


# ------------------------------------------------------------------------------------------------ the selection and its outcome codes
def make_inputs(*, peak: float = 2.0, stable: Optional[Dict[str, Any]] = None, valid_n: int = 16, burst_n: float = 100,
                lam: float = 0.05) -> Dict[str, Any]:
    grid = [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96]
    mu_by_n = {str(n): (peak * lam * (1.0 - 0.002 * i) if i < valid_n else None) for i, n in enumerate(grid)}
    st = {str(m): True for m in GRID_E0B}
    st.update(stable or {})
    return {"format": cr.INPUTS_FORMAT, "lambda_ref": lam,
            "stagec": {"grid": grid, "mu_by_n": mu_by_n, "mu_max": None, "argmax_n": None},
            "e0b": {"grid": GRID_E0B, "stable": st},
            "params": {"round": 0.05, "lo": 1.1, "hi_frac": 0.9, "fit_frac": 0.8, "end_window_s": 300, "n_cap_margin": 0.05,
                       "min_valid_grid_points": 8, "duration_s": 8700, "t_burst_s": 1200, "burst_n": burst_n,
                       "dose_series": SERIES, "seeds_e2": [0, 1, 2, 3]}}


def test_a_full_selection_with_points_and_layouts():
    sel = cr.select(make_inputs(peak=2.0))
    assert sel["outcome"] == {"code": "e2", "text": cr.OUTCOME_TEXT["e2"], "applicable": []}
    assert sel["hi"] == pytest.approx(2.0) and sel["hi_source"] in ("mu_max", "m_star") and sel["e0b"]["m_star"] == 3.0
    assert sel["points"] == [1.35, 1.65] and [p["name"] for p in sel["points_named"]] == ["m1", "m2"]
    assert sel["contingency"]["action"] == "did_not_fire"
    assert sel["stagec"]["valid_grid_points"] == 16 and sel["stagec"]["n_cap_rule"] == "smallest_within_margin"
    assert sel["dose_sizes"] == [40, 50, 60, 200]
    assert sel["e2_arm_orders"]["0"] == {"m1": ["burst", "noburst", "capped"], "m2": ["noburst", "capped", "burst"]}
    assert sel["e2_arm_orders"]["3"] == {"m1": ["burst", "noburst", "capped"], "m2": ["noburst", "capped", "burst"]}
    assert len(sel["stagec_layout"]) == 4 and sel["drain"]["L"] is not None


def test_the_optional_params_stagec_jobs_and_dose_count_change_the_layout_and_the_sizes():
    inp = make_inputs()
    base = cr.select(inp)
    assert len(base["stagec_layout"]) == 4 and len(base["dose_sizes"]) == 4
    inp["params"]["stagec_jobs"] = 2
    inp["params"]["dose_count"] = 2
    s = cr.select(inp)
    assert len(s["stagec_layout"]) == 2 and len(s["dose_sizes"]) == 2
    inp["params"]["stagec_jobs"] = 3                              # 16 values do not divide into 3 jobs
    with pytest.raises(cr.RulesError):
        cr.select(inp)
    inp["params"]["stagec_jobs"] = 4
    inp["params"]["other"] = 1
    with pytest.raises(cr.RulesError, match="unknown key"):
        cr.select(inp)


def test_outcome_a_kill_condition_4_in_each_way_it_arises():
    # hi <= 1.25 because the curve peaks low
    s = cr.select(make_inputs(peak=1.2))
    assert s["outcome"]["code"] == "a" and s["points"] == [] and s["outcome"]["applicable"] == ["a"] and s["dose_sizes"] is None
    # the peak ratio below 1: the window is empty
    assert cr.select(make_inputs(peak=0.9))["outcome"]["code"] == "a"
    # E0b: 1.25 measured unstable, so m* does not exist
    s = cr.select(make_inputs(stable={"1.25": False}))
    assert s["outcome"]["code"] == "a" and s["e0b"]["m_star"] is None and s["hi"] is None
    # E0b: no stable rate at all
    s = cr.select(make_inputs(stable={m: False for m in map(str, GRID_E0B)}))
    assert s["outcome"]["code"] == "a"
    # m* at 1.5 gives hi 1.5 and one point (1.15): not a kill
    s = cr.select(make_inputs(stable={"1.75": False, "2.0": False, "2.5": False, "3.0": False}))
    assert s["outcome"]["code"] == "e2" and s["points"] == [1.15]


def test_outcome_b_the_drain_does_not_fit_at_any_point():
    s = cr.select(make_inputs(peak=3.0, burst_n=1000))          # L is negative: m1 is above it, m2 goes with it
    assert s["outcome"]["code"] == "b" and s["points"] == [] and s["contingency"]["action"] == "m1_and_m2_dropped"
    assert s["points_after_margin"] and s["drain"]["L"] < 0
    # a post-burst budget that is not positive: L is minus infinity, written as null with a note
    inp = make_inputs(peak=3.0)
    inp["params"]["t_burst_s"] = 8500
    s = cr.select(inp)
    assert s["outcome"]["code"] == "b" and s["drain"]["L"] is None and "budget" in s["drain"]["L_note"]
    json.dumps(s)                                                # no infinity in the output


def test_outcome_c_e0b_could_not_measure_1_25():
    s = cr.select(make_inputs(stable={"1.25": None}))
    assert s["outcome"]["code"] == "c" and s["outcome"]["applicable"] == ["c"] and s["points"] == []     # (a) needs the smallest multiple MEASURED unstable: null is (c) alone
    # a rate other than 1.25 that was not measured only lowers m*
    s = cr.select(make_inputs(stable={"2.0": None}))
    assert s["outcome"]["code"] == "e2" and s["e0b"]["m_star"] == 1.75
    # 1.25 absent from the flags is not measured
    inp = make_inputs()
    del inp["e0b"]["stable"]["1.25"]
    assert cr.select(inp)["outcome"]["code"] == "c"


def test_outcome_d_stage_c_could_not_measure_the_curve():
    assert cr.select(make_inputs(valid_n=7))["outcome"]["code"] == "d"
    assert cr.select(make_inputs(valid_n=8))["outcome"]["code"] == "e2"
    s = cr.select(make_inputs(valid_n=0))
    assert s["outcome"]["code"] == "d" and s["stagec"]["mu_max"] is None and s["points"] == [] and s["hi"] is None
    # (d) and (c) together: both are listed, (c) names the outcome
    s = cr.select(make_inputs(valid_n=3, stable={"1.25": None}))
    assert s["outcome"]["code"] == "c" and "d" in s["outcome"]["applicable"]
    # (a) by the smallest multiple measured unstable is decidable without the curve: it names the outcome even where (d) applies too (A1-4 (a), E.4)
    s = cr.select(make_inputs(valid_n=7, stable={"1.25": False}))
    assert s["outcome"]["code"] == "a" and s["outcome"]["applicable"] == ["d", "a"] and s["points"] == [] and s["hi"] is None
    s = cr.select(make_inputs(valid_n=0, stable={"1.25": False}))
    assert s["outcome"]["code"] == "a" and s["outcome"]["applicable"] == ["d", "a"]
    s = cr.select(make_inputs(stable={"1.25": False}))                       # a good curve: (a) as before
    assert s["outcome"]["code"] == "a" and s["outcome"]["applicable"] == ["a"]
    # (c) still comes first: the smallest multiple not measured is not (a)
    s = cr.select(make_inputs(valid_n=7, stable={"1.25": None}))
    assert s["outcome"]["code"] == "c" and s["outcome"]["applicable"] == ["c", "d"]
    # (d) with a plausible curve of seven points does not become a kill or a drain outcome
    s = cr.select(make_inputs(valid_n=7, peak=1.1))
    assert s["outcome"]["code"] == "d" and "a" in s["outcome"]["applicable"]


def test_the_contingency_through_select_at_hi_2_5():
    s = cr.select(make_inputs(peak=2.5, burst_n=150))        # mu(n_cap) = 0.125: L = (0.125 - 150 / 5760) / 0.05 = 1.979, below m2 = 2.0
    assert s["hi"] == pytest.approx(2.5) and [p["mult"] for p in s["points_after_margin"]] == [1.5, 2.0]
    assert s["drain"]["L"] == pytest.approx(1.9792, abs=1e-4) and s["stagec"]["n_cap"] == 4
    assert s["contingency"]["action"] == "m2_replaced" and s["contingency"]["old"] == 2.0 and s["contingency"]["new"] == 1.95
    assert s["points"] == [1.5, 1.95] and s["outcome"]["code"] == "e2"
    assert s["e2_arm_orders"]["1"]["m2"] == cr.e2_arm_order(1, 1)


def test_inputs_are_refused_when_wrong():
    base = make_inputs()
    for fn in (lambda d: d.pop("e0b"), lambda d: d.update(extra=1), lambda d: d["params"].pop("fit_frac"), lambda d: d["params"].update(round=0.1),
               lambda d: d.update(lambda_ref=0), lambda d: d.update(format="x"), lambda d: d["stagec"]["mu_by_n"].update({"5": 0.1}),
               lambda d: d["e0b"]["stable"].update({"2.0": 1}), lambda d: d["stagec"]["mu_by_n"].update({"4": "x"}),
               lambda d: d["e0b"].update(grid=[]), lambda d: d["stagec"].update(grid=[])):
        d = copy.deepcopy(base)
        fn(d)
        with pytest.raises(cr.RulesError):
            cr.select(d)


# ------------------------------------------------------------------------------------------------ determinism and the command line
def test_select_is_deterministic_and_does_not_depend_on_key_order():
    a = make_inputs()
    b = json.loads(json.dumps(a, sort_keys=True))
    b["stagec"]["mu_by_n"] = dict(reversed(list(b["stagec"]["mu_by_n"].items())))
    assert cr.select(a) == cr.select(copy.deepcopy(a)) == cr.select(b)
    assert cr.canonical_json(cr.select(a)) == cr.canonical_json(cr.select(b))
    assert cr.select(a)["inputs_sha256"] == cr.select(b)["inputs_sha256"]
    other = make_inputs(peak=2.5)
    assert cr.select(other)["inputs_sha256"] != cr.select(a)["inputs_sha256"]


def run_cli(args: List[str]) -> "subprocess.CompletedProcess[str]":
    return subprocess.run([sys.executable, "-I", str(REPO / "slurm" / "delta" / "cellb_rules.py")] + args, capture_output=True, text=True)


def test_selection_command_writes_the_same_bytes_every_time(tmp_path):
    inp = tmp_path / "in.json"
    inp.write_text(json.dumps(make_inputs()), encoding="utf-8")
    outs = []
    for i in range(2):
        out = tmp_path / ("sel%d.json" % i)
        r = run_cli(["selection", str(inp), "--out", str(out)])
        assert r.returncode == 0, r.stderr
        assert "outcome=e2" in r.stdout and "1.35,1.65" in r.stdout
        outs.append(out.read_bytes())
    assert outs[0] == outs[1] and b"\r" not in outs[0] and outs[0].endswith(b"\n")
    assert json.loads(outs[0].decode())["format"] == cr.SELECTION_FORMAT
    assert json.loads(outs[0].decode()) == cr.select(make_inputs())
    r = run_cli(["selection", str(inp)])                       # standard output
    assert r.returncode == 0 and r.stdout.encode().startswith(b"{") and json.loads(r.stdout)["points"] == [1.35, 1.65]


def test_selection_command_refuses_bad_input(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert run_cli(["selection", str(bad)]).returncode == 1
    d = make_inputs()
    d["params"].pop("burst_n")
    bad.write_text(json.dumps(d), encoding="utf-8")
    r = run_cli(["selection", str(bad)])
    assert r.returncode == 1 and "burst_n" in r.stderr
    assert run_cli(["selection", str(tmp_path / "missing.json")]).returncode == 1
    assert "selection" in run_cli(["--help"]).stdout and "cellb_selection_inputs/1" in run_cli(["selection", "--help"]).stdout


def test_the_module_imports_only_the_standard_library_and_uses_no_python_3_10_syntax():
    src = (REPO / "slurm" / "delta" / "cellb_rules.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert mods <= {"__future__", "argparse", "hashlib", "json", "math", "sys", "fractions", "typing"}, mods
    assert "import prereg" not in src and "from analysis" not in src
    assert b"\r" not in (REPO / "slurm" / "delta" / "cellb_rules.py").read_bytes()
