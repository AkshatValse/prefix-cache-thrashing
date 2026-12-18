"""The one list of the registry rows of the two side rules (the per-request rule and the per-run rule).

These rows stay in the registry file ../out/criteria_count.csv (199 rows since stage NS, 2026-12-13; 196 before; the 32 rows below are never edited here). Every generator of the
paper (make_keys.py, tools/make_record_tables.py, plan/make_claims.py) imports this module and leaves these rows out of
every count it prints; no other list of them exists. The tally of what was left out is computed here from the registry.

Stage CR (2026-12-12): the rules left the paper and the supplement; one note in the printed appendix gives this tally.
"""


def _ids(a, b):
    return [f"C{i:03d}" for i in range(a, b + 1)]


SIDE_RULE_ROWS = {
    "per-request": _ids(48, 60) + _ids(185, 192),
    "per-run": _ids(41, 47) + _ids(193, 196),
}
SIDE_IDS = frozenset(i for v in SIDE_RULE_ROWS.values() for i in v)
SIDE_CODES = ("F7B", "law criteria", "LAW32")
REGISTRY_ROWS = 226   # 224 until stage B6 (2026-12-16): + RRATES C225-C226, two rows, in no side rule; 214 until stage T5 (2026-12-16): + FINE2 C215-C224, ten rows, in no side rule; 210 until stage T1 (2026-12-15): + T1SPREAD C211-C214, four readings, in no side rule; 207 until stage T2 (2026-12-15): + CAPRULE2 C208-C210, three rows, in no side rule; 199 until stage FL (2026-12-14): + FLEET C200-C207, eight rows, in no side rule; 196 until stage NS (2026-12-13): + NS1 C197-C199, three readings, in no side rule


def check_registry(rows):
    """rows: iterable of dicts with keys id and code (the registry rows). Fails if the list and the registry disagree."""
    rows = list(rows)
    assert len(rows) == REGISTRY_ROWS, len(rows)
    by_code = {r["id"] for r in rows if r["code"] in SIDE_CODES}
    assert by_code == set(SIDE_IDS), sorted(by_code ^ set(SIDE_IDS))
    assert len(SIDE_IDS) == sum(len(v) for v in SIDE_RULE_ROWS.values()) == 32


def _tri(rs):
    cnt = [r for r in rs if r["counted"] == "yes"]
    return len(cnt), sum(r["verdict"] == "met" for r in cnt)


def side_tally(rows):
    """The ten values of the note, from the registry rows (dicts with id, verdict, counted)."""
    rows = [r for r in rows if r["id"] in SIDE_IDS]
    assert len(rows) == 32
    pr = [r for r in rows if r["id"] in SIDE_RULE_ROWS["per-request"]]
    pn = [r for r in rows if r["id"] in SIDE_RULE_ROWS["per-run"]]
    cnt = [r for r in rows if r["counted"] == "yes"]
    met = sum(r["verdict"] == "met" for r in cnt)
    nover = sum(r["verdict"] == "no verdict" for r in rows)
    late = sum(r["counted"] != "yes" and r["verdict"] == "met" for r in rows)
    prn, prmet = _tri(pr)
    rn, rmet = _tri(pn)
    out = {
        "SIDEPRQMET": prmet, "SIDEPRQN": prn, "SIDERUNMET": rmet, "SIDERUNN": rn,
        "SIDEROWS": len(rows), "SIDECOUNTN": len(cnt), "SIDEMET": met, "SIDENOT": len(cnt) - met,
        "SIDENOVERD": nover, "SIDELATE": late,
    }
    assert out["SIDECOUNTN"] + out["SIDENOVERD"] + out["SIDELATE"] == out["SIDEROWS"]
    assert out["SIDEMET"] + out["SIDENOT"] == out["SIDECOUNTN"]
    assert out["SIDEPRQN"] + out["SIDERUNN"] == out["SIDECOUNTN"]
    assert out["SIDEPRQMET"] + out["SIDERUNMET"] == out["SIDEMET"]
    return out
