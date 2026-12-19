"""Checks of the table of fleet service times and the bin-free terminal hit shares."""
from pathlib import Path
import csv
from statistics import median

DATA = Path(__file__).resolve().parent


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def check():
    rows = read("cohorts.csv")
    assert len(rows) == 18
    values = {}
    print("Medians over seeds, completion percentages and nearest-rank p95 bounds")
    for arm in ("E4", "EC4", "S4"):
        subset = sorted((r for r in rows if r["arm"] == arm), key=lambda x: x["seed"])
        assert len(subset) == 3 and sum(int(x["n"]) for x in subset) == 13642
        values[arm] = subset
        percentages = [median([100 * float(row["fraction_completed_by_"+str(t)+"s"])
                               for row in subset]) for t in (300, 600, 1200)]
        tail = [median([float(row["p95_"+side]) for row in subset]) for side in ("lower","upper")]
        print(arm, [round(v, 1) for v in percentages], [round(x, 1) for x in tail])
    for t in (300, 600):
        key = f"fraction_completed_by_{t}s"
        assert all(float(s[key]) > float(c[key]) for s,c in zip(values["S4"],values["EC4"]))
    windows = read("terminal.csv")
    assert len(windows) == len({(x["run"], x["engine"]) for x in windows}) == 72
    for arm,expected in [("EC4",[5701,5733,5701,6779]), ("E4",[0,4676,0,5726])]:
        subset = [x for x in windows if x["run"].split("-")[1] == arm]
        counts = [sum(int(x[k]) for x in subset) for k in ("followup_hits","followups","all_hits","all_turns")]
        assert len(subset) == 12 and counts == expected
        print(arm, "non-migrated follow-up hits and total, all hits and total", counts)
    return values


if __name__ == "__main__":
    check()

