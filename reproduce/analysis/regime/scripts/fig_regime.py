"""Figure of the operating-regime study (a MODEL study with the calibrated simulator; not an engine test).

    python -I fig_regime.py CONFIG_NAME     (reads results/<name>/cells.csv; writes fig/regime_<name>.pdf and .png)

One panel per (pool, trace): mean fraction of the scored simulated day spent trapped against the provisioning level
(multiple of the simulator's all-miss rate), with its 95% bootstrap interval as a band (offsets resampled), for the
primary arm of that trace without the cap (solid) and with the engine tests' cap (dashed), beside the Poisson control at
the same mean (grey; solid no cap, dashed cap). Vertical lines: the all-miss rate (1x) and the from-empty cache-on edge
(C_on). Top axis: utilisation of C_on.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STUDY = Path(__file__).resolve().parent.parent
TRACES = [("copilot", "Copilot agent sessions"), ("azure24_code", "Azure 2024 code"),
          ("azure24_conv", "Azure 2024 conversation"), ("burstgpt", "BurstGPT 1+2")]
POOLS = [(300000, "pool 300,000 tokens", 2.0, 20), (955757, "pool 955,757 tokens", 6.5, 64)]
TRACE_C = "#257de0"
POIS_C = "#7a7a7a"
TEXT2 = "#666666"


def main(name: str) -> None:
    rows = list(csv.DictReader(open(STUDY / "results" / name / "cells.csv", encoding="utf-8")))

    def series(arm, src, pool, cap):
        rs = [r for r in rows if r["arm"] == arm and r["source"] == src and int(r["pool"]) == pool
              and int(r["cap"]) == int(cap) and r.get("frac_mean", "") != ""]
        rs.sort(key=lambda r: float(r["level"]))
        return ([float(r["level"]) for r in rs], [float(r["frac_mean"]) for r in rs],
                [float(r["frac_lo"]) for r in rs], [float(r["frac_hi"]) for r in rs])

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.4), sharey=True)
    for i, (pool, plabel, edge, cap) in enumerate(POOLS):
        for j, (src, tlabel) in enumerate(TRACES):
            ax = axes[i, j]
            ax.axvline(1.0, color="#bbbbbb", lw=0.8, zorder=0)
            xmax = 3.2 if pool == 300000 else 4.8
            if edge <= xmax:
                ax.axvline(edge, color="#bbbbbb", lw=0.8, ls=":", zorder=0)
                ax.text(edge, 1.0, " C_on", fontsize=6.5, color=TEXT2, va="top", ha="left")
            for arm, s, col, lab in (("poisson", "poisson", POIS_C, "Poisson, same mean"),
                                     ("primary", src, TRACE_C, "trace shape")):
                for cp, ls, mk in ((False, "-", "o"), (True, "--", "s")):
                    x, y, lo, hi = series(arm, s, pool, cp)
                    if not x:
                        continue
                    ax.fill_between(x, lo, hi, color=col, alpha=0.15 if not cp else 0.08, lw=0)
                    ax.plot(x, y, ls=ls, color=col, lw=1.6, marker=mk, ms=3.5,
                            label=f"{lab}, {'cap (20 / 64 sessions)' if cp else 'no cap'}")
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlim(0.4, xmax)
            ax.grid(axis="y", color="#eeeeee", lw=0.6)
            if i == 0:
                ax.set_title(tlabel, fontsize=9, color="#191919")
            if j == 0:
                ax.set_ylabel(f"{plabel}\nfraction of day in collapse")
            if i == 1:
                ax.set_xlabel("mean load, x all-miss rate")
            sec = ax.secondary_xaxis("top", functions=(lambda v, e=edge: v / e, lambda u, e=edge: u * e))
            sec.tick_params(labelsize=6.5, colors=TEXT2)
            if j == 3:
                sec.set_xlabel("utilization of cache-on edge", fontsize=6.5, color=TEXT2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1.0))
    out = STUDY / "fig"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"regime_{name}.pdf")
    fig.savefig(out / f"regime_{name}.png", dpi=200)
    print("wrote", out / f"regime_{name}.pdf", out / f"regime_{name}.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")
