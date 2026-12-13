# Paper

`main.tex` and `refs.bib` are the final report. The course requires the NIPS 2015 style: on Overleaf, make a
Blank Project and upload `main.tex`, `refs.bib`, `figures/` and `nips15submit_e.sty`
(included here, from http://media.nips.cc/Conferences/2015/Styles/nips15submit_e.sty). `\nipsfinalcopy` in `main.tex` prints
author names; comment it out for an anonymous version.

## Figures

Every figure is made from files in the repository, without a GPU (see the top-level `README.md` for the release
that holds the model outputs):

| Figure | File | Made by |
|---|---|---|
| 1 (prompt layouts) | `figures/method_variants.pdf` | `python paper/make_method_variants.py` |
| 2 (training and held-out curves) | `figures/curves_a100.pdf` | `python paper/make_curves_a100.py` |
| 3 (security against utility) | `figures/tradeoff_a100.pdf` | `python paper/make_tradeoff_a100.py` |

`make_curves_a100.py` also writes `figures/norms_a100.pdf` (embedding norms over training), and
`make_sweep_figure.py` draws the V1 development sweep and prints the numbers of Table 8
(`git checkout 4e47c71 -- results/sweep` first). Neither figure is in the final report.

The numbers in the tables come from `results/secpo_protocol_a100/tables.md` (`eval/make_tables_a100.py`) and
`results/secpo_protocol_a100/paired_tests.md` (`eval/paired_tests_a100.py`), with the rest listed in the
top-level `README.md`, which maps each table to its file.

## First draft

The first draft (laptop runs in 4-bit), its source `draft_final.tex`, its figure and table scripts
(`make_figures.py`, `make_tradeoff.py`) and their outputs were removed from this folder. They and their inputs are
in the repository's history up to commit `4e47c71`.
