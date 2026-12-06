# Paper

`main.tex` and `refs.bib` are the final report. The course requires the NIPS 2015 style: on Overleaf, make a
Blank Project and upload `main.tex`, `refs.bib`, `figures/` and `nips15submit_e.sty`
(from http://media.nips.cc/Conferences/2015/Styles/nips15submit_e.sty). `\nipsfinalcopy` in `main.tex` prints
author names; comment it out for an anonymous version.

## Figures

Every figure is made from files in the repository, without a GPU (see the top-level `README.md` for the release
that holds the model outputs):

| Figure | File | Made by |
|---|---|---|
| 1 (prompt layouts) | `figures/method_variants.pdf` | `python paper/make_method_variants.py` |
| 2 (training and held-out curves) | `figures/curves_a100.pdf` | `python paper/make_curves_a100.py` |
| 3 (embedding norms) | `figures/norms_a100.pdf` | `python paper/make_curves_a100.py` |
| 4 (development sweep) | `figures/sweep.pdf` | `git checkout 4e47c71 -- results/sweep && python paper/make_sweep_figure.py` |

The numbers in the tables come from `results/secpo_protocol_a100/tables.md` (`eval/make_tables_a100.py`) and
`results/secpo_protocol_a100/paired_tests.md` (`eval/paired_tests_a100.py`); the top-level `README.md` maps
each table to its file.

## First draft

`draft_final.tex`, `make_figures.py`, `make_tradeoff.py`, `tables/` and the other files in `figures/` belong to
the first draft (laptop runs in 4-bit). Their inputs are in the repository's history up to commit `4e47c71`.
