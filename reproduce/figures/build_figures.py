"""Rebuild all eight manuscript figures without modifying the source or reference PDFs."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from prepare_type1 import FIGURES

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY = HERE.parent / "analysis/regime"


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(script), *args], cwd=script.parent,
                   env=dict(os.environ, MPLBACKEND="Agg"), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="also require byte-identical manuscript PDFs")
    args = parser.parse_args()
    out = REPO / "results/redrawn"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        figures = stage / "figures"
        figures.mkdir()
        shutil.copytree(HERE / "data", figures / "data")
        for name in ("figstyle.py", "prepare_type1.py"):
            shutil.copyfile(HERE / name, figures / name)
        (stage / "paper").mkdir()
        shutil.copyfile(REPO / "paper/labels.tex", stage / "paper/labels.tex")
        for name in ("pair", "regimes", "boundary", "certificate", "life", "trajectories"):
            script = figures / f"make_fig_{name}.py"
            shutil.copyfile(HERE / script.name, script)
            run(script)
        study = stage / "regime"
        (study / "scripts").mkdir(parents=True)
        (study / "results/production").mkdir(parents=True)
        for name in ("scripts/fig_regime.py", "results/production/cells.csv"):
            shutil.copyfile(STUDY / name, study / name)
        run(study / "scripts/fig_regime.py", "production")
        (figures / "regime").mkdir()
        shutil.copyfile(study / "fig/regime_production.pdf", figures / "regime/regime_production.pdf")
        run(figures / "prepare_type1.py")
        run(HERE / "check_figs.py", "--figures", str(figures), *(["--strict"] if args.strict else []))
        for stem in FIGURES:
            dest = out / f"{stem}.pdf"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(figures / f"{stem}.pdf", dest)
    print(f"Published {len(FIGURES)} redrawn PDFs to {out}")


if __name__ == "__main__":
    main()
