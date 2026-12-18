#!/bin/sh
# Builds the six figures (fig_theory and fig_states: round 6) from the CSV files of data/ (Git Bash). prep_data.py is NOT run here: it reads the work tree
# and rewrites data/; run it by hand only to refresh the data (python prep_data.py [--tree <work tree>]).
set -e
cd "$(dirname "$0")"
PY="C:/Users/Akshat/Desktop/Claude Code/.venvs/nova-research/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1
"$PY" make_fig_outcomes.py
"$PY" make_fig_pair.py
"$PY" make_fig_regimes.py          # reads three keys of ../paper/labels.tex; no data
"$PY" make_fig_cuts.py
"$PY" make_fig_life.py
"$PY" make_fig_theory.py
"$PY" make_fig_mechanism.py
"$PY" make_fig_drain.py
"$PY" make_fig_states.py
"$PY" make_fig_boundary.py           # stage P 2026-12-06: draw_p (four panels, linear axis)
"$PY" make_fig_policies.py           # stage P 2026-12-06: Fig. fig:policies (reads labels.tex keys)
"$PY" make_fig_certificate.py
"$PY" make_fig_trajectories.py
"$PY" prepare_type1.py             # embed Type 1 fonts in the plots the paper uses (no change to files already converted)
"$PY" check_figs.py
