"""analysis/delta/speedcheck_verdict.py, the cell B part (design R2_DESIGN_2026-11-16.md D.1 to D.4, D.7, G item 5; R2_SPEC_2026-11-17.md Sec. 1
item 8): the reference in two G classes and a pooled P class, the tolerance rule R-TOL, the four metrics, the job as the unit of the verdict,
the start gate, and the promise that the script opens nothing but speed-check files and run-list files.

The readings are made-up documents of the shape the burn and the probe write (speedcheck_G/1 and speedcheck_P/1); no real C0R file exists yet,
so these tests check the code, not the instrument. The old behaviour for the files of the bring-up job C0 is tested in tests/test_delta_job.py.
Also here: the pattern of the --when option of slurm/delta/probe_prefill.py (a trailing line break is refused).
"""
from __future__ import annotations

import argparse
import builtins
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from analysis.delta import speedcheck_verdict as V  # noqa: E402

SCRIPT = REPO / "analysis" / "delta" / "speedcheck_verdict.py"
BURN = {"op": "bf16 mm", "size": 8192, "warmup_s": 5, "duration_s": 20, "sync_every": 10}
PROBE = {"n": 8, "tokens": 8192, "seed": 7, "max_tokens": 1, "warmup_n": 1}
NAME = "NVIDIA A100-SXM4-40GB"
BASE = {"iters": 100.0, "power": 450.0, "clock": 1410.0, "p": 2.0}


def gdoc(when: str, host: str = "gpua001.delta.ncsa.illinois.edu", *, iters: Sequence[float] = (100.0,) * 4, power: Sequence[float] = (450.0,) * 4,
         clock: Sequence[float] = (1410.0,) * 4, errors: Optional[List[str]] = None, params: Optional[Dict[str, Any]] = None,
         name: str = NAME, job: str = "7001") -> Dict[str, Any]:
    gpus = []
    for i, (it, pw, ck) in enumerate(zip(iters, power, clock)):
        gpus.append({"smi_id": str(i), "name": name, "iters_per_s": it,
                     "smi": {"power.draw": {"n": 20, "min": pw - 1, "mean": pw, "max": pw + 1},
                             "clocks.current.sm": {"n": 20, "min": ck, "mean": ck, "max": ck}}})
    return {"format": "speedcheck_G/1", "when": when, "host": host, "job": job, "params": dict(BURN, **(params or {})), "gpus": gpus,
            "errors": errors or []}


def pdoc(run_id: str, median: float = 2.0, host: str = "gpua001.delta.ncsa.illinois.edu", errors: Optional[List[str]] = None,
         params: Optional[Dict[str, Any]] = None, run: str = "arc") -> Dict[str, Any]:
    return {"format": "speedcheck_P/1", "run": run, "when": run_id, "host": host, "job": "7001", "params": dict(PROBE, **(params or {})),
            "median_s": median, "errors": errors or []}


def put(folder: Path, name: str, doc: Dict[str, Any]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def make_reference_files(tmp: Path, *, start_iters: Optional[List[float]] = None, after_iters: Optional[List[float]] = None,
                         start_clock: Optional[List[float]] = None, p_medians: Optional[List[float]] = None, nodes: int = 8) -> List[str]:
    """C0R-like files: ``nodes`` jobs, each with a G start file, and two runs (one after saturation, one after idle) with a G after file and a
    P arc file. Every GPU reads the BASE value unless a list (one value per node, applied to GPU 0) says otherwise."""
    files: List[str] = []
    for n in range(nodes):
        host = "gpua%03d.delta.ncsa.illinois.edu" % (n + 1)
        d = tmp / ("ref_node%d" % n)

        def vec(base: float, lst: Optional[List[float]]) -> List[float]:
            v = [base] * 4
            if lst is not None:
                v[0] = lst[n]
            return v
        files.append(str(put(d, "speedcheck_G_start.json", gdoc("start", host, iters=vec(BASE["iters"], start_iters),
                                                                clock=vec(BASE["clock"], start_clock)))))
        for k, rid in enumerate(("sat", "idle")):
            files.append(str(put(d, "speedcheck_G_after_%s.json" % rid, gdoc("after_" + rid, host, iters=vec(BASE["iters"], after_iters)))))
            files.append(str(put(d, "speedcheck_P_arc_%s.json" % rid, pdoc(rid, (p_medians or [BASE["p"]] * nodes)[n] if k == 0 else BASE["p"], host))))
    return files


def build_ref(tmp: Path, **kw: Any):
    files = make_reference_files(tmp, **kw)
    refp, tolp = tmp / "speedcheck_reference_t.json", tmp / "speedcheck_tolerance_t.json"
    r = run_cli(["make-reference-cellb", "--out", str(refp), "--tolerance-out", str(tolp)] + files)
    assert r.returncode == 0, r.stderr
    return refp, tolp, json.loads(refp.read_text()), json.loads(tolp.read_text())


def run_cli(args: List[str]) -> "subprocess.CompletedProcess[str]":
    return subprocess.run([sys.executable, "-I", str(SCRIPT)] + args, capture_output=True, text=True)


# ------------------------------------------------------------------------------------------------ the reference
def test_the_reference_has_two_g_classes_per_gpu_name_and_one_pooled_p_class(tmp_path):
    refp, tolp, ref, tol = build_ref(tmp_path)
    assert ref["format"] == "speedcheck_reference/2" and ref["G_params"] == BURN and ref["P_params"] == PROBE and ref["G_n_gpus"] == 4
    m = ref["metrics"]
    assert set(m) == set(V.METRIC_KEYS) and len(V.METRIC_KEYS) == 7
    assert m["g_iters_per_s/start"]["by_name"][NAME]["median"] == 100.0 and m["g_iters_per_s/start"]["by_name"][NAME]["n"] == 32
    assert m["g_iters_per_s/after"]["by_name"][NAME]["n"] == 64                       # saturated and idle files pooled
    assert m["g_power_w/start"]["by_name"][NAME]["median"] == 450.0 and m["g_sm_clock_mhz/after"]["by_name"][NAME]["median"] == 1410.0
    assert m["p_median_s/arc"]["by_name"]["arc"]["n"] == 16 and m["p_median_s/arc"]["by_name"]["arc"]["median"] == 2.0
    assert all(not v["absent"] and v["max_rel_dev"] == 0 for v in m.values())
    assert tol["format"] == "speedcheck_tolerance/1" and tol["rule"] == "R-TOL" and set(tol["metrics"]) == set(V.METRIC_KEYS)
    assert all(t["usable"] and t["tol"] == 0.03 for t in tol["metrics"].values())      # the floor
    import hashlib
    assert tol["reference_sha256"] == hashlib.sha256(refp.read_bytes()).hexdigest()


def test_the_reference_pools_a_second_gpu_name_by_name_and_refuses_what_cannot_be_pooled(tmp_path):
    files = make_reference_files(tmp_path, nodes=2)
    d = tmp_path / "other"
    other = put(d, "speedcheck_G_start.json", gdoc("start", iters=(60.0,) * 4, name="NVIDIA A100-PCIE-40GB"))
    ref = V.build_reference_v2(files + [str(other)])
    by = ref["metrics"]["g_iters_per_s/start"]["by_name"]
    assert by[NAME]["median"] == 100.0 and by["NVIDIA A100-PCIE-40GB"]["median"] == 60.0 and ref["metrics"]["g_iters_per_s/start"]["max_rel_dev"] == 0
    out = tmp_path / "x"
    bad = [("the warm file", put(out, "speedcheck_G_warm.json", gdoc("warm"))), ("an end file", put(out, "speedcheck_G_end.json", gdoc("end"))),
           ("errors", put(out, "speedcheck_G_start.json", gdoc("start", errors=["boom"]))),
           ("other burn parameters", put(out / "a", "speedcheck_G_start.json", gdoc("start", params={"size": 4096}))),
           ("three GPUs", put(out / "b", "speedcheck_G_start.json", gdoc("start", iters=(100.0,) * 3, power=(450.0,) * 3, clock=(1410.0,) * 3))),
           ("another probe run", put(out / "c", "speedcheck_P_tp4_before.json", pdoc("before", run="tp4"))),
           ("other probe parameters", put(out / "d", "speedcheck_P_arc_x.json", pdoc("x", params={"tokens": 4096})))]
    for what, p in bad:
        with pytest.raises(V.Refused):
            V.build_reference_v2(files[:3] + [str(p)] + files[3:6])
        del what
    with pytest.raises(V.Refused):
        V.build_reference_v2([str(tmp_path / "ref_node0" / "meta.json")])


def test_a_metric_missing_from_some_observation_is_absent_and_unusable(tmp_path):
    files = make_reference_files(tmp_path, nodes=2)
    d = tmp_path / "noclock"
    doc = gdoc("start")
    for g in doc["gpus"]:
        del g["smi"]["clocks.current.sm"]
    files.append(str(put(d, "speedcheck_G_start.json", doc)))
    ref = V.build_reference_v2(files)
    assert ref["metrics"]["g_sm_clock_mhz/start"]["absent"] is True and ref["metrics"]["g_sm_clock_mhz/after"]["absent"] is False
    tol = V.build_tolerance(ref, "0" * 64)
    assert tol["metrics"]["g_sm_clock_mhz/start"]["usable"] is False and tol["metrics"]["g_iters_per_s/start"]["usable"] is True


# ------------------------------------------------------------------------------------------------ R-TOL
@pytest.mark.parametrize("outlier,tol,usable", [(101.45, 0.03, True),         # 2 x 1.45 % = 2.9 %: the floor of 3 % applies
                                                (101.55, 0.031, True),        # 2 x 1.55 % = 3.1 %
                                                (102.0, 0.04, True),          # 2 x 2.0 % = 4.0 % exactly: not above 0.04
                                                (102.05, 0.0410, False),      # 2 x 2.05 % = 4.1 %: dropped
                                                (98.55, 0.0290 + 0.0000, True)])
def test_r_tol_at_2_9_3_1_and_4_1_percent(tmp_path, outlier, tol, usable):
    files = make_reference_files(tmp_path, start_iters=[outlier] + [100.0] * 7)
    ref = V.build_reference_v2(files)
    t = V.build_tolerance(ref, "0" * 64)["metrics"]["g_iters_per_s/start"]
    dev = abs(outlier / 100.0 - 1)
    assert t["max_rel_dev"] == pytest.approx(dev, abs=1e-12)
    expect = max(0.03, 2 * dev)
    assert t["tol"] == pytest.approx(expect, abs=1e-12) and t["usable"] is (expect <= 0.04 + 1e-15)
    assert t["usable"] is usable
    other = V.build_tolerance(ref, "0" * 64)["metrics"]
    assert other["g_iters_per_s/after"]["tol"] == 0.03 and other["g_power_w/start"]["usable"]       # each metric and class has its own
    del tol


def test_r_tol_uses_every_observation_and_removes_none_by_hand(tmp_path):
    # one slow GPU among 32 start observations: it stays in the reference, and the metric is dropped by the arithmetic
    files = make_reference_files(tmp_path, start_iters=[80.0] + [100.0] * 7)
    t = V.build_tolerance(V.build_reference_v2(files), "0" * 64)["metrics"]
    assert t["g_iters_per_s/start"]["usable"] is False and t["g_iters_per_s/start"]["max_rel_dev"] == pytest.approx(0.2)
    assert t["g_iters_per_s/after"]["usable"] is True and "dropped" in t["g_iters_per_s/start"]["reason"]
    assert V.TOL_FLOOR == V.Fraction(3, 100) and V.TOL_UNUSABLE_ABOVE == V.Fraction(4, 100)


def test_the_median_is_exact_for_an_even_number_of_observations(tmp_path):
    files = make_reference_files(tmp_path, p_medians=[1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0])
    ref = V.build_reference_v2(files)
    assert ref["metrics"]["p_median_s/arc"]["by_name"]["arc"]["median"] == 2.0
    assert ref["metrics"]["p_median_s/arc"]["max_rel_dev"] == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------ one job: the readings and R-SPEED
def make_list(tmp: Path, jobs: Dict[str, List[str]], list_id: str = "cellb_t") -> Path:
    p = tmp / "runlists" / (list_id + ".jsonl")
    p.parent.mkdir(parents=True, exist_ok=True)
    head = {"format": "delta_run_list/2", "list_id": list_id, "jobs": {jn: {"runs": ids, "time_limit": "01:00:00"} for jn, ids in jobs.items()}}
    p.write_text(json.dumps(head, sort_keys=True) + "\n" + json.dumps({"run_id": "x"}) + "\n", encoding="utf-8")
    return p


def healthy_job(folder: Path, runs: List[str], host: str = "gpua101.delta.ncsa.illinois.edu", **over: Any) -> None:
    put(folder, "speedcheck_G_start.json", over.get("start") or gdoc("start", host))
    for rid in runs:
        put(folder, "speedcheck_P_arc_%s.json" % rid, over.get("p_" + rid) or pdoc(rid, 2.0, host))
        put(folder, "speedcheck_G_after_%s.json" % rid, over.get("g_" + rid) or gdoc("after_" + rid, host))


def verdict(tmp: Path, refp: Path, tolp: Path, jobs: List[Any], name: str = "w1") -> Dict[str, Any]:
    out, doc = V.run_jobs(str(refp), str(tolp), jobs, name, str(tmp / "results"), "20261201T100000Z")
    assert Path(out).name == "SPEEDCHECK_VERDICT_%s_20261201T100000Z.json" % name
    assert json.loads(Path(out).read_text()) == json.loads(json.dumps(doc))
    return doc


def test_a_healthy_job_is_not_flagged_and_every_reading_has_its_ratio_and_limit(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    lst = make_list(tmp_path, {"j1": ["r1", "r2", "r3"]})
    healthy_job(tmp_path / "j1", ["r1", "r2", "r3"])
    doc = verdict(tmp_path, refp, tolp, [(str(tmp_path / "j1"), str(lst), "j1", ["r1", "r2", "r3"])])
    j = doc["jobs"][0]
    assert doc["format"] == "cellb_speed_verdict/1" and doc["wave"] == "w1" and not doc["all_metrics_dropped"] and doc["blocklist_add"] == []
    assert j["flagged"] is False and j["judged"] is True and j["reasons"] == [] and j["flagged_runs"] == [] and j["node"] == "gpua101"
    assert j["list_id"] == "cellb_t" and j["slurm_job"] == "7001" and j["began"] == ["r1", "r2", "r3"]
    assert [r["file"] for r in j["readings"]] == ["speedcheck_G_start.json"] + sum([["speedcheck_P_arc_%s.json" % r, "speedcheck_G_after_%s.json" % r] for r in ("r1", "r2", "r3")], [])
    start = j["readings"][0]
    assert len(start["rows"]) == 12 and all(r["ratio"] == 1.0 and r["limit"] == pytest.approx(0.97) and r["flag"] is False for r in start["rows"])
    assert {r["metric"] for r in start["rows"]} == {"g_iters_per_s", "g_power_w", "g_sm_clock_mhz"}
    prow = j["readings"][1]["rows"][0]
    assert prow["metric"] == "p_median_s" and prow["limit"] == pytest.approx(1.03) and doc["metrics"]["p_median_s/arc"]["usable"] is True
    assert re.match(r"^[0-9a-f]{64}\Z", doc["reference_sha256"]) and re.match(r"^[0-9a-f]{64}\Z", doc["tolerance_sha256"])
    assert doc["jobs"][0]["list_sha256"] != doc["reference_sha256"]


@pytest.mark.parametrize("what,make,metric", [
    ("power x 0.78", lambda h: dict(start=gdoc("start", h, power=(450.0, 450.0, 351.0, 450.0))), "g_power_w"),
    ("iterations x 0.9", lambda h: dict(g_r2=gdoc("after_r2", h, iters=(100.0, 90.0, 100.0, 100.0))), "g_iters_per_s"),
    ("sm clock x 0.9", lambda h: dict(g_r1=gdoc("after_r1", h, clock=(1269.0, 1410.0, 1410.0, 1410.0))), "g_sm_clock_mhz"),
    ("P x 1.09", lambda h: dict(p_r3=pdoc("r3", 2.18, h)), "p_median_s")])
def test_injected_slow_readings_flag_the_whole_job_and_name_the_reading_and_the_metric(tmp_path, what, make, metric):
    refp, tolp, _, _ = build_ref(tmp_path)
    host = "gpua102.delta.ncsa.illinois.edu"
    lst = make_list(tmp_path, {"j1": ["r1", "r2", "r3"]})
    healthy_job(tmp_path / "j1", ["r1", "r2", "r3"], host, **make(host))
    doc = verdict(tmp_path, refp, tolp, [(str(tmp_path / "j1"), str(lst), "j1", ["r1", "r2", "r3"])])
    j = doc["jobs"][0]
    assert j["flagged"] is True, what
    assert j["flagged_runs"] == ["r1", "r2", "r3"]                      # every run of a flagged job that began is a flagged run
    flagged = [r for r in j["readings"] if r["status"] == "flagged"]
    assert len(flagged) == 1 and [x["metric"] for x in flagged[0]["rows"] if x["flag"]] == [metric]
    row = [x for x in flagged[0]["rows"] if x["flag"]][0]
    assert row["ratio"] < row["limit"] if metric != "p_median_s" else row["ratio"] > row["limit"]
    assert len(j["reasons"]) == 1 and metric in j["reasons"][0] and flagged[0]["file"] in j["reasons"][0]
    assert doc["blocklist_add"] == [{"node": "gpua102", "job": "j1", "list_id": "cellb_t", "reason": j["reasons"][0]}]


def test_a_reading_exactly_at_the_limit_is_not_flagged_and_one_step_below_is(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    lst = make_list(tmp_path, {"j1": ["r1"]})
    for it, flagged in ((97.0, False), (96.99, True), (103.0, False)):
        healthy_job(tmp_path / "j1", ["r1"], start=gdoc("start", iters=(it, 100.0, 100.0, 100.0)))
        doc = V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j1"), str(lst), "j1", ["r1"])], "w", str(tmp_path / ("o%s" % it)), "20261201T100000Z")[1]
        assert doc["jobs"][0]["flagged"] is flagged, it
    healthy_job(tmp_path / "j1", ["r1"], p_r1=pdoc("r1", 2.06, "gpua101.x"))          # P: 1.03 exactly is not above the limit
    assert V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j1"), str(lst), "j1", ["r1"])], "w", str(tmp_path / "p1"), "20261201T100000Z")[1]["jobs"][0]["flagged"] is False
    healthy_job(tmp_path / "j1", ["r1"], p_r1=pdoc("r1", 2.0601, "gpua101.x"))
    assert V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j1"), str(lst), "j1", ["r1"])], "w", str(tmp_path / "p2"), "20261201T100000Z")[1]["jobs"][0]["flagged"] is True


def test_a_missing_erroneous_or_incomparable_reading_flags_the_job(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    lst = make_list(tmp_path, {"j1": ["r1", "r2"]})
    cases = {
        "missing P": lambda d: (d / "speedcheck_P_arc_r2.json").unlink(),
        "missing G after": lambda d: (d / "speedcheck_G_after_r1.json").unlink(),
        "missing G start": lambda d: (d / "speedcheck_G_start.json").unlink(),
        "errors recorded": lambda d: put(d, "speedcheck_G_after_r1.json", gdoc("after_r1", errors=["no result"])),
        "burn parameters differ": lambda d: put(d, "speedcheck_G_after_r2.json", gdoc("after_r2", params={"size": 4096})),
        "probe parameters differ": lambda d: put(d, "speedcheck_P_arc_r1.json", pdoc("r1", params={"tokens": 4096})),
        "three GPUs": lambda d: put(d, "speedcheck_G_start.json", gdoc("start", iters=(100.0,) * 3, power=(450.0,) * 3, clock=(1410.0,) * 3)),
        "unknown GPU name": lambda d: put(d, "speedcheck_G_start.json", gdoc("start", name="NVIDIA H100")),
        "when does not match the file": lambda d: put(d, "speedcheck_G_after_r1.json", gdoc("after_r2")),
        "not JSON": lambda d: (d / "speedcheck_P_arc_r1.json").write_text("{nope"),
        "wrong format field": lambda d: put(d, "speedcheck_P_arc_r1.json", dict(pdoc("r1"), format="speedcheck_G/1")),
        "no power number": lambda d: put(d, "speedcheck_G_start.json", {**gdoc("start"), "gpus": [dict(g, smi={}) for g in gdoc("start")["gpus"]]}),
        "the probe of another run": lambda d: put(d, "speedcheck_P_arc_r1.json", pdoc("r1", run="tp4")),
    }
    for what, breakit in cases.items():
        d = tmp_path / ("job_" + re.sub(r"\W", "_", what))
        healthy_job(d, ["r1", "r2"])
        breakit(d)
        doc = V.run_jobs(str(refp), str(tolp), [(str(d), str(lst), "j1", ["r1", "r2"])], "w", str(tmp_path / ("out_" + re.sub(r"\W", "_", what))),
                         "20261201T100000Z")[1]
        j = doc["jobs"][0]
        assert j["flagged"] is True and j["flagged_runs"] == ["r1", "r2"] and len(j["reasons"]) >= 1, what


def test_the_verdict_is_per_job_one_slow_job_flags_no_other_job_and_a_job_with_no_run_is_judged_on_its_start_reading(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    lst = make_list(tmp_path, {"a": ["a1", "a2"], "b": ["b1", "b2"], "c": ["c1"], "d": ["d1"], "e": ["e1"]})
    healthy_job(tmp_path / "a", ["a1", "a2"], "gpua201.x", g_a2=gdoc("after_a2", "gpua201.x", power=(450.0, 450.0, 450.0, 340.0)))
    healthy_job(tmp_path / "b", ["b1", "b2"], "gpua202.x")
    # c: refused at the gate, no run began, a slow start reading: flagged, its node goes to the blocklist, no run is flagged
    put(tmp_path / "c", "speedcheck_G_start.json", gdoc("start", "gpua203.x", power=(330.0,) * 4))
    # d: refused before any reading: nothing was taken, nothing is judged
    (tmp_path / "d").mkdir()
    # e: one run began (the job was cut): its two after-run readings are missing
    put(tmp_path / "e", "speedcheck_G_start.json", gdoc("start", "gpua205.x"))
    doc = verdict(tmp_path, refp, tolp, [(str(tmp_path / "a"), str(lst), "a", ["a1", "a2"]), (str(tmp_path / "b"), str(lst), "b", ["b1", "b2"]),
                                          (str(tmp_path / "c"), str(lst), "c", []), (str(tmp_path / "d"), str(lst), "d", []),
                                          (str(tmp_path / "e"), str(lst), "e", ["e1"])])
    by = {j["job"]: j for j in doc["jobs"]}
    assert by["a"]["flagged"] and by["a"]["flagged_runs"] == ["a1", "a2"] and by["a"]["node"] == "gpua201"
    assert not by["b"]["flagged"] and by["b"]["flagged_runs"] == []
    assert by["c"]["flagged"] and by["c"]["flagged_runs"] == [] and by["c"]["began"] == []
    assert by["d"]["judged"] is False and by["d"]["flagged"] is False and by["d"]["node"] is None and "not judged" in by["d"]["note"]
    assert by["e"]["flagged"] and by["e"]["flagged_runs"] == ["e1"] and sum(1 for r in by["e"]["readings"] if r["status"] == "missing") == 2
    assert [b["node"] for b in doc["blocklist_add"]] == ["gpua201", "gpua203", "gpua205"]


def test_the_runs_that_began_must_be_runs_of_the_job_in_order(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    lst = make_list(tmp_path, {"j": ["r1", "r2"]})
    healthy_job(tmp_path / "j", ["r1", "r2"])
    for began in (["r2", "r1"], ["zz"]):
        with pytest.raises(V.Refused):
            V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j"), str(lst), "j", began)], "w", str(tmp_path / "o"), "20261201T100000Z")
    with pytest.raises(V.Refused):
        V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j"), str(lst), "nojob", [])], "w", str(tmp_path / "o"), "20261201T100000Z")
    with pytest.raises(V.Refused):
        V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j"), str(tmp_path / "x.json"), "j", [])], "w", str(tmp_path / "o"), "20261201T100000Z")
    with pytest.raises(V.Refused):
        V.run_jobs(str(refp), str(tolp), [], "bad/wave", str(tmp_path / "o"), "20261201T100000Z")


# ------------------------------------------------------------------------------------------------ an unusable metric is dropped
def test_an_unusable_metric_is_dropped_and_the_others_still_judge(tmp_path):
    # the SM clock varies by 2.05 % in the start class: its tol is 4.1 %, unusable; a slow clock then flags nothing, a slow power still does
    refp, tolp, _, tol = build_ref(tmp_path, start_clock=[1410.0 * 1.0205] + [1410.0] * 7)
    assert tol["metrics"]["g_sm_clock_mhz/start"]["usable"] is False and tol["metrics"]["g_sm_clock_mhz/after"]["usable"] is True
    lst = make_list(tmp_path, {"j": ["r1"]})
    healthy_job(tmp_path / "j", ["r1"], start=gdoc("start", clock=(1000.0,) * 4))
    doc = verdict(tmp_path, refp, tolp, [(str(tmp_path / "j"), str(lst), "j", ["r1"])])
    assert doc["jobs"][0]["flagged"] is False and doc["metrics"]["g_sm_clock_mhz/start"]["usable"] is False
    assert {r["metric"] for r in doc["jobs"][0]["readings"][0]["rows"]} == {"g_iters_per_s", "g_power_w"}
    healthy_job(tmp_path / "j2", ["r1"], start=gdoc("start", power=(300.0,) * 4))
    doc = V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j2"), str(lst), "j", ["r1"])], "w", str(tmp_path / "o2"), "20261201T100000Z")[1]
    assert doc["jobs"][0]["flagged"] is True


def test_when_every_metric_is_dropped_nothing_is_repeated_and_the_gate_is_off(tmp_path):
    wild = [BASE["iters"] * f for f in (1.0, 1.1, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0)]
    refp, tolp, ref, tol = build_ref(tmp_path)
    # a reference whose every metric deviates by more than 2 %: built by hand from wild files
    files = []
    for n in range(8):
        host = "gpua%03d.x" % (n + 1)
        d = tmp_path / ("w%d" % n)
        f = [1.0, 1.1, 0.9, 1.05, 0.95, 1.0, 1.0, 1.0][n]
        files.append(str(put(d, "speedcheck_G_start.json", gdoc("start", host, iters=[100.0 * f] * 4, power=[450.0 * f] * 4, clock=[1410.0 * f] * 4))))
        files.append(str(put(d, "speedcheck_G_after_a.json", gdoc("after_a", host, iters=[100.0 * f] * 4, power=[450.0 * f] * 4, clock=[1410.0 * f] * 4))))
        files.append(str(put(d, "speedcheck_P_arc_a.json", pdoc("a", 2.0 * f, host))))
    r2, t2 = tmp_path / "speedcheck_reference_w.json", tmp_path / "speedcheck_tolerance_w.json"
    assert run_cli(["make-reference-cellb", "--out", str(r2), "--tolerance-out", str(t2)] + files).returncode == 0
    assert not any(v["usable"] for v in json.loads(t2.read_text())["metrics"].values())
    lst = make_list(tmp_path, {"j": ["r1"]})
    healthy_job(tmp_path / "j", ["r1"], start=gdoc("start", power=(10.0,) * 4), p_r1=pdoc("r1", 99.0))
    doc = verdict(tmp_path, r2, t2, [(str(tmp_path / "j"), str(lst), "j", ["r1"])])
    assert doc["all_metrics_dropped"] is True and doc["jobs"][0]["flagged"] is False and doc["jobs"][0]["judged"] is False
    assert doc["blocklist_add"] == [] and "unusable" in doc["jobs"][0]["note"]
    r = run_cli(["gate", "--reference", str(r2), "--tolerance-file", str(t2), str(tmp_path / "j" / "speedcheck_G_start.json")])
    assert r.returncode == 0 and r.stdout.strip() == "gate_off"
    del wild, refp, tolp, ref, tol


# ------------------------------------------------------------------------------------------------ the start gate
def gate_cli(refp: Path, tolp: Path, f: Path) -> "subprocess.CompletedProcess[str]":
    return run_cli(["gate", "--reference", str(refp), "--tolerance-file", str(tolp), str(f)])


def test_the_gate_passes_a_good_start_reading_and_prints_one_word(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    f = put(tmp_path / "job", "speedcheck_G_start.json", gdoc("start"))
    r = gate_cli(refp, tolp, f)
    assert r.returncode == 0 and r.stdout == "ok\n" and r.stderr == ""
    assert V.gate(str(refp), str(tolp), str(f)) == ("ok", [])


@pytest.mark.parametrize("what,doc,word", [
    ("power x 0.78", gdoc("start", power=(450.0, 351.0, 450.0, 450.0)), "flagged"),
    ("iterations x 0.9", gdoc("start", iters=(90.0, 100.0, 100.0, 100.0)), "flagged"),
    ("clock x 0.9", gdoc("start", clock=(1269.0,) * 4), "flagged"),
    ("errors", gdoc("start", errors=["torch missing"]), "erroneous"),
    ("other burn parameters", gdoc("start", params={"duration_s": 5}), "erroneous"),
    ("three GPUs", gdoc("start", iters=(100.0,) * 3, power=(450.0,) * 3, clock=(1410.0,) * 3), "erroneous"),
    ("an unknown GPU", gdoc("start", name="NVIDIA L40S"), "erroneous"),
    ("the wrong when", gdoc("after_r1"), "erroneous")])
def test_the_gate_refuses_a_slow_or_doctored_start_reading_with_exit_2(tmp_path, what, doc, word):
    refp, tolp, _, _ = build_ref(tmp_path)
    f = put(tmp_path / "job", "speedcheck_G_start.json", doc)
    r = gate_cli(refp, tolp, f)
    assert r.returncode == 2 and r.stdout == word + "\n", (what, r.stdout, r.stderr)
    assert r.stderr.startswith("detail: ")


def test_the_gate_with_a_missing_file_a_bad_name_a_foreign_tolerance_or_no_reference(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    r = gate_cli(refp, tolp, tmp_path / "job" / "speedcheck_G_start.json")
    assert r.returncode == 2 and r.stdout == "missing\n"
    f = put(tmp_path / "job", "speedcheck_G_end.json", gdoc("end"))
    assert gate_cli(refp, tolp, f).stdout == "erroneous\n"
    (tmp_path / "job" / "speedcheck_G_start.json").write_text("{broken")
    assert gate_cli(refp, tolp, tmp_path / "job" / "speedcheck_G_start.json").stdout == "erroneous\n"
    put(tmp_path / "job", "speedcheck_G_start.json", gdoc("start"))
    other = json.loads(tolp.read_text())
    other["reference_sha256"] = "0" * 64
    t2 = tmp_path / "speedcheck_tolerance_other.json"
    t2.write_text(json.dumps(other))
    r = gate_cli(refp, t2, tmp_path / "job" / "speedcheck_G_start.json")
    assert r.returncode == 2 and r.stdout == "erroneous\n" and "was made for a reference" in r.stderr
    r = gate_cli(tmp_path / "speedcheck_reference_nope.json", tolp, tmp_path / "job" / "speedcheck_G_start.json")
    assert r.returncode == 2 and r.stdout == "erroneous\n"
    r = gate_cli(tmp_path / "job" / "speedcheck_G_start.json", tolp, tmp_path / "job" / "speedcheck_G_start.json")     # not a reference by its name
    assert r.returncode == 2 and r.stdout == "erroneous\n"


def test_the_gate_judges_only_the_start_class_so_a_slow_after_class_metric_does_not_refuse_the_start(tmp_path):
    # the SM clock of the start class is unusable (2.05 % spread), that of the after class is usable: the gate ignores the clock of a start file
    refp, tolp, _, tol = build_ref(tmp_path, start_clock=[1410.0 * 1.0205] + [1410.0] * 7)
    assert tol["metrics"]["g_sm_clock_mhz/start"]["usable"] is False
    f = put(tmp_path / "job", "speedcheck_G_start.json", gdoc("start", clock=(900.0,) * 4))
    assert gate_cli(refp, tolp, f).stdout == "ok\n"
    f = put(tmp_path / "job", "speedcheck_G_start.json", gdoc("start", clock=(900.0,) * 4, power=(300.0,) * 4))
    assert gate_cli(refp, tolp, f).stdout == "flagged\n"


# ------------------------------------------------------------------------------------------------ the tripwire and the command line
def test_the_verdict_opens_no_file_but_speed_check_files_and_run_lists(tmp_path, monkeypatch):
    refp, tolp, _, _ = build_ref(tmp_path)
    lst = make_list(tmp_path, {"j1": ["r1", "r2"], "j2": ["s1"]})
    for jn, ids in (("j1", ["r1", "r2"]), ("j2", ["s1"])):
        d = tmp_path / jn
        healthy_job(d, ids)
        (d / "server.log").write_text("throughput 123 tokens/s hit rate 0.9\n")               # the files of the outcome stay closed
        (d / "run_record.json").write_text("{\"poison\": true}")
        (d / "requests.csv").write_text("t,ok\n1,1\n")
        (d / "gpu_state.csv").write_text("x\n")
        (d / "arc_steps.tsv").write_text("R0\t1\t2\t0\tok\n")
        (d / "job_record.json").write_text("{}")
    opened: List[str] = []
    listed: List[str] = []
    real_open, real_io_open, real_listdir, real_scandir = builtins.open, io.open, os.listdir, os.scandir

    def spy_open(f, *a, **k):
        opened.append(os.fspath(f) if not isinstance(f, int) else str(f))
        return real_open(f, *a, **k)

    def spy_io(f, *a, **k):
        opened.append(os.fspath(f) if not isinstance(f, int) else str(f))
        return real_io_open(f, *a, **k)

    def spy_listdir(p=".", *a, **k):
        listed.append(os.fspath(p))
        return real_listdir(p, *a, **k)

    def spy_scandir(p=".", *a, **k):
        listed.append(os.fspath(p))
        return real_scandir(p, *a, **k)
    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_io)
    monkeypatch.setattr(os, "listdir", spy_listdir)
    monkeypatch.setattr(os, "scandir", spy_scandir)
    out, doc = V.run_jobs(str(refp), str(tolp), [(str(tmp_path / "j1"), str(lst), "j1", ["r1", "r2"]), (str(tmp_path / "j2"), str(lst), "j2", ["s1"])],
                          "w1", str(tmp_path / "results"), "20261201T100000Z")
    monkeypatch.undo()
    assert doc["jobs"][0]["flagged"] is False and doc["jobs"][1]["flagged"] is False
    allowed = re.compile(r"^(speedcheck_(G|P)_[A-Za-z0-9._-]+\.json|speedcheck_reference_[A-Za-z0-9._-]+\.json|speedcheck_tolerance_[A-Za-z0-9._-]+\.json|"
                         r"[A-Za-z0-9._-]+\.jsonl|SPEEDCHECK_VERDICT_[A-Za-z0-9._-]+\.json)\Z")
    names = [os.path.basename(p) for p in opened if str(tmp_path) in p]
    assert names and all(allowed.match(n) for n in names), [n for n in names if not allowed.match(n)]
    for bad in ("server.log", "run_record.json", "requests.csv", "gpu_state.csv", "arc_steps.tsv", "job_record.json"):
        assert bad not in names
    assert not [p for p in listed if str(tmp_path / "j1") in p or str(tmp_path / "j2") in p]                 # no job folder is ever listed
    assert Path(out).name.startswith("SPEEDCHECK_VERDICT_w1_")


def test_the_script_refuses_to_read_any_other_file_by_name(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    for name in ("server.log", "run_record.json", "requests.csv"):
        with pytest.raises(V.Refused):
            V._read_checked(str(tmp_path / name), "G")
        with pytest.raises(V.Refused):
            V._read_checked(str(tmp_path / name), "ref2")
    lst = make_list(tmp_path, {"j": ["r"]})
    with pytest.raises(V.Refused):
        V.run_jobs(str(tmp_path / "run_record.json"), str(tolp), [(str(tmp_path), str(lst), "j", [])], "w", str(tmp_path / "o"), "20261201T100000Z")
    assert not (tmp_path / "o").exists() or not list((tmp_path / "o").iterdir())
    r = gate_cli(refp, tolp, tmp_path / "run_record.json")
    assert r.returncode == 2 and r.stdout == "erroneous\n"


def test_the_jobs_command_writes_a_named_file_once_and_prints_it(tmp_path):
    refp, tolp, _, _ = build_ref(tmp_path)
    lst = make_list(tmp_path, {"j": ["r1"]})
    healthy_job(tmp_path / "j", ["r1"], start=gdoc("start", "gpua301.x", power=(300.0,) * 4))
    args = ["jobs", "--reference", str(refp), "--tolerance-file", str(tolp), "--wave", "w3", "--out-dir", str(tmp_path / "res"), "--utc", "20261202T030405Z",
            "--job", str(tmp_path / "j"), str(lst), "j", "r1"]
    r = run_cli(args)
    out = tmp_path / "res" / "SPEEDCHECK_VERDICT_w3_20261202T030405Z.json"
    assert r.returncode == 0 and str(out) in r.stdout and "flagged=1" in r.stdout and "blocklist_add=1" in r.stdout, r.stderr
    doc = json.loads(out.read_text())
    assert doc["blocklist_add"][0]["node"] == "gpua301" and out.read_bytes().endswith(b"\n")
    again = run_cli(args)
    assert again.returncode == 2 and "unreadable input" in again.stderr                                # never overwritten
    assert run_cli(args[:-1] + ["-"]).returncode == 2
    assert run_cli(["jobs", "--reference", str(refp), "--tolerance-file", str(tolp), "--wave", "w3", "--out-dir", str(tmp_path / "res"), "--utc", "bad",
                    "--job", str(tmp_path / "j"), str(lst), "j", "-"]).returncode == 2


def test_the_make_reference_command_writes_two_named_files_and_prints_each_metric(tmp_path):
    files = make_reference_files(tmp_path, start_iters=[102.05] + [100.0] * 7)
    r = run_cli(["make-reference-cellb", "--out", str(tmp_path / "speedcheck_reference_c.json"), "--tolerance-out", str(tmp_path / "speedcheck_tolerance_c.json"),
                 "--note", "fixture"] + files)
    assert r.returncode == 0 and "g_iters_per_s/start: DROPPED" in r.stdout and "g_power_w/after: usable" in r.stdout
    assert json.loads((tmp_path / "speedcheck_reference_c.json").read_text())["note"] == "fixture"
    bad = run_cli(["make-reference-cellb", "--out", str(tmp_path / "meta.json"), "--tolerance-out", str(tmp_path / "speedcheck_tolerance_c.json")] + files)
    assert bad.returncode == 2 and "reference name" in bad.stderr and not (tmp_path / "meta.json").exists()
    bad = run_cli(["make-reference-cellb", "--out", str(tmp_path / "speedcheck_reference_c.json"), "--tolerance-out", str(tmp_path / "tol.json")] + files)
    assert bad.returncode == 2 and "tolerance name" in bad.stderr


def test_the_gate_runs_with_the_standard_library_alone():
    import ast
    tree = ast.parse((SCRIPT).read_text(encoding="utf-8"), feature_version=(3, 9))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    assert mods <= {"__future__", "argparse", "datetime", "hashlib", "json", "os", "re", "statistics", "sys", "fractions", "typing"}, mods
    r = subprocess.run([sys.executable, "-I", "-S", str(SCRIPT), "gate", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--tolerance-file" in r.stdout


# ------------------------------------------------------------------------------------------------ probe_prefill.py, the --when pattern (m4)
def _probe():
    spec = importlib.util.spec_from_file_location("t_probe_prefill", str(REPO / "slurm" / "delta" / "probe_prefill.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_when_pattern_of_the_probe_ends_in_backslash_z_and_refuses_a_trailing_line_break():
    P = _probe()
    for ok in ("before", "after", "r1", "e2_m1p65_s0_burst", "e0a_s1.r1", "A", "a" * 64):
        assert P._when(ok) == ok
    for bad in ("after\n", "r1\n", "", "-x", ".x", "a b", "a" * 65, "x\ny", "x/"):
        with pytest.raises(argparse.ArgumentTypeError):
            P._when(bad)
    src = (REPO / "slurm" / "delta" / "probe_prefill.py").read_text(encoding="utf-8")
    assert r'{0,63}\Z"' in src and r'{0,63}$"' not in src


# ------------------------------------------------------------------------------------------------ the gate fails closed on a wrong tolerance file (fix round 1)
@pytest.mark.parametrize("what", ["empty", "renamed", "loosened", "unusable_all", "extra_metric", "usable_not_bool", "tolerance_of_another_rule"])
def test_a_tolerance_that_is_not_r_tol_of_this_reference_is_erroneous_in_the_gate_and_in_the_verdict(tmp_path, what):
    refp, tolp, ref, tol = build_ref(tmp_path)
    f = put(tmp_path / "job", "speedcheck_G_start.json", gdoc("start", power=(100.0,) * 4))               # a very slow reading: a gate that is off or loose lets it pass
    bad = json.loads(tolp.read_text())
    k0 = V.METRIC_KEYS[0]
    if what == "empty":
        bad["metrics"] = {}
    elif what == "renamed":
        bad["metrics"] = {("x_" + k): v for k, v in bad["metrics"].items()}
    elif what == "loosened":
        bad["metrics"]["g_power_w/start"]["tol"] = 0.9                                                      # R-TOL's limit is 0.04
    elif what == "unusable_all":
        for v in bad["metrics"].values():
            v["usable"] = False                                                                             # a hand-made "gate off"
    elif what == "extra_metric":
        bad["metrics"]["g_extra/start"] = dict(bad["metrics"][k0])
    elif what == "usable_not_bool":
        bad["metrics"][k0]["usable"] = "yes"
    else:
        bad["floor"] = 0.5
    t2 = tmp_path / "speedcheck_tolerance_bad.json"
    t2.write_text(json.dumps(bad))
    r = gate_cli(refp, t2, f)
    assert r.returncode == 2 and r.stdout == "erroneous\n", (what, r.stdout, r.stderr)
    assert "R-TOL" in r.stderr or "tolerance" in r.stderr
    # the untouched file still gates: the slow reading is flagged
    assert gate_cli(refp, tolp, f).stdout == "flagged\n"
    # the verdict of a wave refuses it as well
    lst = make_list(tmp_path, {"j": ["r1"]})
    healthy_job(tmp_path / "jj", ["r1"])
    with pytest.raises(V.Refused):
        V.run_jobs(str(refp), str(t2), [(str(tmp_path / "jj"), str(lst), "j", ["r1"])], "w1", str(tmp_path / "res"), "20261201T100000Z")


# ------------------------------------------------------------------------------------------------ the probe file holds no engine line when the lines go to a sealed file (fix round 1)
def test_probe_prefill_with_engine_lines_out_keeps_the_queue_and_batch_fields_out_of_the_probe_file(tmp_path):
    import http.server
    import threading
    log = tmp_path / "server.log"
    log.write_text("start\n")
    line = ("[2026-11-20 10:00:00 TP0] Prefill batch. #new-seq: 1, #new-token: 64, #cached-token: 0, token usage: 0.93, #running-req: 17, #queue-req: 4321, "
            "input throughput (token/s): 12345.6")

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):                                           # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            with open(log, "a") as f:
                f.write(line + "\n")
            body = b'{"choices": []}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        probe = REPO / "slurm" / "delta" / "probe_prefill.py"
        base = [sys.executable, "-I", str(probe), "--base-url", "http://127.0.0.1:%d" % srv.server_address[1], "--model", "m", "--run", "arc", "--when", "r1",
                "--n", "2", "--tokens", "64", "--warmup-n", "0", "--server-log", str(log), "--log-wait-s", "0"]
        plain = tmp_path / "plain.json"
        r = subprocess.run(base + ["--out", str(plain)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        d0 = json.loads(plain.read_text())
        assert d0["engine_prefill_lines_total"] == 2 and "#queue-req: 4321" in json.dumps(d0)              # the old behaviour is unchanged without the option
        sealed, lines = tmp_path / "P_arc.json", tmp_path / "arc_R4_engine_lines.txt"
        r = subprocess.run(base + ["--out", str(sealed), "--engine-lines-out", str(lines)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        text = sealed.read_text()
        for bad in ("Prefill batch", "#queue-req", "#running-req", "token usage", "4321", "engine_prefill_lines_total"):
            assert bad not in text, bad
        d1 = json.loads(text)
        assert d1["engine_prefill_lines"] == [] and d1["n_ok"] == 2 and d1["median_s"] is not None and "engine_input_throughput_median" in d1
        assert lines.read_text().count("#queue-req: 4321") == 2 and lines.read_text().count("\n") == 2
    finally:
        srv.shutdown()
