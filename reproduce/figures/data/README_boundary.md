# Data of fig_boundary (Figure 2, paper pass 2026-12-06, item A3)

Written by `make_fig_boundary.py --prep` (work tree head b698910c, branch icml/cut9-pass). The script checks the sha256 of
each score file before it reads it and stops on a mismatch. The figure script reads only the three CSV files below and
`cut_counts.csv`; no number in the figure is typed.

| file | made from | source sha256 | file sha256 |
|---|---|---|---|
| boundary_sat_runs.csv | `runs[*]` with arm ON or OFF and valid (28 rows: run_id, pool, arm, n, seed, x) of `paper_icml/v4/plan/score_files_2026-12-06/score_sat.json` (SAT, first scoring, without --fine-score) | 54c6d4b92232c19d60cc7ca4cc2faca3aebb57010022fe14b89f837bfcfe1a54 | d5a749cb4715cd297cc4dc22a8c4d609c6e1c24cfe3e3cdecde28dd4b1f326d5 |
| boundary_sat_summary.csv | `pools.300k.x_star`, `pools.native.x_star` (c, lo, hi, k, name), `pools.*.S_ON.status`, `pools.*.S_OFF.status` of the same file | 54c6d4b9... (as above) | 6c3a891b36430a5fa61073a8053e07bf911994eda58f9c75b6363363920accef |
| boundary_cuts.csv | SGLang rows: `cut_counts.csv` (byte copy, see SOURCES.csv), k_out and n summed per pool and level (1.15 at 300k: the 8,700 s cut test and the 12 h bracket test together); vLLM rows: `Nova-Research-wt/vcut-reg/paper_icml/vcut_2026-12-02/score_vcut.json` (commit 72f0296a), `per_run[*].measure.recovered` of the valid complete runs; replay rows: `paper_icml/v4/plan/score_files_2026-12-06/score_trace.json`, `cut.per_run[*].hits_back` (recovered) and `cls` (BELOW = outstanding requests fell, ABOVE = rose) | cut_counts c80426d3...; score_vcut 9faecedaca88747029afd21ddae22abdde3bc64d093569c50b16d7b6840e9377; score_trace 3bcdd82c23da86d03c51763b6a4283b384c55e0574b6f1e4e3161627f1b917ba | 2e14dfccf7acbcfa533f9f9aa469eca9fed1e43d0e5b02c7dd385617cc899e4a |

Check against the printed keys (labels.tex): x_* 1.019 [1.009, 1.030] = SATXSTAR, SATXSTARCI (7 runs, SATRUNS); native
1.028 [1.023, 1.033] = SATNSTAR (not drawn: S UNDECIDED, SATNSON); vLLM 4 of 4 at 0.80 and 0 of 4 at 1.15 = VCUTDRAIN,
VCUTKEPT; replay 1 of 5 hits back at 0.80 = TRTCUT80HITS, 5 of 5 fell = TRTCUT80, 5 of 5 rose at 1.15 = TRTCUT115;
SGLang 300k: 0.15 and 0.30 6 of 6 each, 0.80 6 of 6, 0.85 0 of 3, 1.15 0 of 6 (with the native pool's 3 + 3 these are
the 33 runs of CLCUTRUNS); native 3 of 3 at 0.80, 0 of 3 at 1.15 = outcome BRK-NAT.

fig_certificate (Figure 3) is a schematic; it reads no data.

## Stage B addition (2026-12-08): the fine cut test (FINE), top row of the figure

`make_fig_boundary.py --prep` now also reads `paper_icml/v4/plan/score_files_2026-12-08/score_fine.json` (byte copy of
`fine-reg/paper_icml/fine_2026-11-30/score/score_fine.json` at commit 1632b73a; sha256
189d45dab1019b3712e0942bb4ec309677eb981c9b55bd180a96a7291e2b8d7e, checked before it is read; the record prints the same
sha, SUBMISSION_FINE.md L100). Owner K's README in that folder lists the copy.

| file | made from | file sha256 |
|---|---|---|
| boundary_cuts.csv (rows `fine300`, `finenat` added; new last column `k_other`, blank on the older rows; the older rows are byte-identical to before) | `per_run[*]` of the score file, per `half` (P300 = 300,000-token pool, NAT = native pool) and `level`: n = runs; `k_recovered` = runs with `measure.hits_back` (hits back within the 12 h run); `k_fell` = runs with `cls` BELOW (classed below); `k_rose` = `cls` ABOVE; `k_other` = the rest (UNDECIDED); run length 43,200 s checked from `measure.t_end_run` | dd153ba893bb2e70d724a00350ad55a7e9745f463eb9c72b92e4d3fa6aaea062 |
| boundary_fine_summary.csv (new) | `L4.centre`, `L4.interval`, `L4.n_decided`, `L4.status` (Firth centre 1.0055, 95% profile interval 0.9709 to 1.0371, as the record prints them) | 26faa963bc72f0eeece29609572164f9968806e616b3610e1c202976bf5d9c4b |

The other CSV files are rewritten by `--prep` byte for byte as before (boundary_sat_runs.csv d5a749cb..., boundary_sat_summary.csv 6c3a891b...).
Per-level counts and the keys they equal: `C:/Users/Akshat/base_wait/paper_pass_2026-12-06/stageB/fine_per_level_counts.md`.

Drawing: the default form is `draw_b` (top row: FINE at the 300,000-token pool on x 0.87 to 1.13 and at the native pool on x 0.965 to
1.085; open diamond = share classed below, filled circle = share with hits back, counts of both printed above each level; bracket =
the fine test's centre and interval; below it stage P's four panels). Printed size 3.25 in by 4.05 in (stage P: 2.62 in). The stage P
form stays reachable with `--stage-p`. Rebuild, from this `figures/` directory:

    "C:/Users/Akshat/Desktop/Claude Code/.venvs/nova-research/Scripts/python.exe" make_fig_boundary.py --prep
    "C:/Users/Akshat/Desktop/Claude Code/.venvs/nova-research/Scripts/python.exe" make_fig_boundary.py

(`--prep` needs the vLLM score file under `Nova-Research-wt/vcut-reg/`; the plain run reads only the CSV files.)

## Stage B2 addition (2026-12-08, ruling P1): two outputs

The default run of `make_fig_boundary.py` (no flag) now writes two figures from the same CSV files (no new data, no new
count; `--prep` is unchanged):

| output | function | printed size | included by |
|---|---|---|---|
| `fig_boundary.pdf` (+ `.png`, `_grey.png`) | `draw_two` | 3.25 in by 2.50 in | `paper/floats/fig_boundary.tex` (Fig. 2, label `fig:boundary`) |
| `fig_boundary_full.pdf` (+ `.png`, `_grey.png`) | `draw_b` (the stage B seven-panel form, unchanged; pixel-identical to the stage B `fig_boundary.png`) | 3.25 in by 4.05 in | `paper/floats/fig_boundary_full.tex` (appendix, label `fig:boundaryfull`, input in `sections/lean/appMoved.tex`) |

`draw_two`, panel (a) (redrawn 2026-12-08 after the lead's review): a grid of counts. Rows = the four tests (sgl300, sglnat, vllm,
replay), columns = the cut levels that occur (0.15, 0.30, 0.80, 0.85, 1.15) as equally spaced categories; the column heads are the
tick labels. Each cell with runs: one round mark whose filled share is `k_recovered` / `n` (full disc: all, ring: none) with k/N
beside it; where `k_fell` is given and differs from `k_recovered` (replay at 0.80) also an open diamond with `k_fell`/`n`. An empty
cell stays empty. Dotted line between the columns 0.85 and 1.15 = the all-miss rate (1.00). No lines between marks. Panel (b): rows fine300 only, both marks per level (`k_recovered`
filled circle, `k_fell` open diamond, shifted by 0.0085 on x), the bracket (boundary_fine_summary.csv), the band
(boundary_sat_summary.csv 300k), the dotted all-miss line. The native pool's fine cuts (row finenat) and the per-engine panels are
in the appendix figure only. The stage B form stays reachable with `--stage-b` (writes `fig_boundary` in the old form);
`--stage-p` etc. as before.

Every plotted count equals this file's CSV and the keys: `C:/Users/Akshat/base_wait/paper_pass_2026-12-06/stageB2/fig_counts_check.md`
(made by `stageB2/f2_check.py`).
