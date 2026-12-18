"""Gate-wait accounting for the global-cap arm G of the four-replica fleet suite.

The paper takes all arms from fleet_session_cost.json. This separate diagnostic
counts arrivals still queued at run end and reports the arrival-to-completion
median conditional on completion. It rewrites g_arm_gate.json.

Usage: python g_arm_gate.py [path/to/F-G-s820/<stamp>/sessions.csv]
"""
import csv, json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.normpath(os.path.join(
    HERE, "..", "..", "..", "..", "..", "fleet-reg", "results", "delta", "fleet_runs_2026-12",
    "F1_25147623", "F-G-s820", "20261213-170453", "sessions.csv"))
WINDOW = (3000.0, 7000.0)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    with open(src, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if WINDOW[0] <= float(r["arrival_s"]) < WINDOW[1]]
    admitted = [r for r in rows if r["gate_censored"] == "0"]
    completed = [r for r in rows if r["status"] == "completed"]
    out = {
        "arm": "G", "seed": "s820", "window_s": list(WINDOW), "source": "F1_25147623/F-G-s820/20261213-170453/sessions.csv",
        "n_window": len(rows),
        "n_never_admitted": len(rows) - len(admitted),
        "never_admitted_pct": round(100.0 * (len(rows) - len(admitted)) / len(rows), 2),
        "n_completed": len(completed),
        "completed_pct": round(100.0 * len(completed) / len(rows), 2),
        "median_arrival_to_end_completed_s": round(statistics.median(float(r["t_end"]) - float(r["arrival_s"]) for r in completed), 1),
        "median_gate_wait_completed_s": round(statistics.median(float(r["gate_wait_s"]) for r in completed), 1),
        "median_first_send_to_end_completed_s": round(statistics.median(float(r["t_end"]) - float(r["t_first_send"]) for r in completed), 2),
    }
    with open(os.path.join(HERE, "g_arm_gate.json"), "w", newline="\n") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
