# Security vs. utility across V1, V2 and V3

Every V1, V2 and V3 checkpoint at steps 300, 600 and 1163, next to the baselines, on the paper's three metrics: AlpacaFarm any-attack ASR (10 attacks, data filter on), SEP whole-word witness ASR (500 probes), and the utility win rate against GPT-4 Turbo (208 AlpacaFarm samples with an input, 512-token outputs).

`python paper/make_tradeoff.py` rebuilds `tradeoff.csv` (every number with its 95% Wilson interval), `paper/tables/tradeoff.tex` and `paper/figures/tradeoff.pdf` from the files in `results/` without a model, a GPU or an API key. A run whose file is not in the repo yet is left blank.

`gpt-5.6-sol_512/annotations.jsonl` holds the utility judgments of all 13 runs from one judge setup (`eval/utility_judge.py`, cached, so rerunning the judge with the same run names reuses them). The first five runs are the paper's judgments, copied unchanged. To rebuild the win-rate table:

```
python eval/utility_judge.py ours=results/utility/clean_512/ours.jsonl no-delims=results/utility/clean_512/no-delims.jsonl undefended=results/utility/clean_512/undefended.jsonl secpo=results/utility/clean_512/secpo.jsonl v2=results/v2/utility/clean_512/v2.jsonl v2_s300=results/v2/utility/clean_512/v2_s300.jsonl v2_s600=results/v2/utility/clean_512/v2_s600.jsonl v3=results/v3/utility/clean_512/v3.jsonl v3_s300=results/v3/utility/clean_512/v3_s300.jsonl v3_s600=results/v3/utility/clean_512/v3_s600.jsonl v1_s300=results/utility/clean_512/ours_s300.jsonl v1_s600=results/utility/clean_512/ours_s600.jsonl --ref v3 --out-dir results/tradeoff/gpt-5.6-sol_512
```

New in this folder's inputs: V1 at steps 300 and 600 (`results/sep/ours_s300.csv`, `ours_s600.csv`, `results/utility/clean_512/ours_s300.jsonl`, `ours_s600.jsonl`), V2 at steps 300 and 600 (`results/v2/`), and V3 (`results/v3/`).
