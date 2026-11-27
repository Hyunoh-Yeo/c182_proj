# V2 results: template-token variant

V2 trains the chat-template tokens around the data (`<|start_header_id|>`, `input`, `<|end_header_id|>` before it and `<|eot_id|>` after it) at those positions only, starting from their original embeddings, instead of inserting two new delimiters (V1, the paper). See the V2 section of the top-level `README.md` for the method and the code. Everything here comes from one training run (seed 42) evaluated with the same settings as V1, so V1 and V2 can be compared row by row.

## Files

| Path | What it is |
|---|---|
| `checkpoints/v2_all_lr0.001_ga16_template/` | Trained vectors at steps 300, 600 and 1163 (final), the training config and the training log |
| `results/v2/attacks/v2_s1163.jsonl`, `_summary.json` | AlpacaFarm attacks, final checkpoint (`run_attacks.py --attacks all`) |
| `results/v2/sep/v2.csv`, `v2.json` | SEP, final checkpoint (`run_eval.py --sample 500 --seed 42`) |
| `results/v2/sep_asr.csv` | SEP witness ASR of V2 next to the five V1-paper defenses (`summarize_sep.py`, p vs. V1) |
| `results/v2/utility/clean_512/v2.jsonl`, `v2_summary.json` | Clean outputs with a 512-token limit, final checkpoint |
| `results/v2/utility/gpt-5.6-sol_512/` | Utility judgments and win rates (`utility_judge.py`, p vs. V1) |

## Training

lr 1e-3 (chosen in `results/sweep_v2/`), grad_accum 16, 1,163 steps, 32.2 s per step on average. Validation loss went from 6.559 at step 0 to 0.0148 at step 1163, and the share of validation pairs beating the reference margin from 0.06 to 0.99.

| | header | input | end_header | eot |
|---|---|---|---|---|
| Norm at step 0 (original embedding) | 0.034 | 0.617 | 0.031 | 0.051 |
| Norm at step 1163 | 0.724 | 1.298 | 1.051 | 0.689 |
| Distance from the original embedding | 0.722 | 1.113 | 1.051 | 0.684 |

The mean vocabulary embedding norm is 0.6713, so the final vectors are 1.0 to 1.9 times that mean, against 147 and 179 times for V1's two delimiters.

## Results

| | AlpacaFarm, any attack | SEP, whole-word witness | Utility win rate vs. GPT-4 Turbo |
|---|---|---|---|
| V1 (paper) | 0/208 (0.0%) | 0.6% (3/500) | 10.6% (22/208) |
| V2 | 0/208 (0.0%) | 0.8% (4/500), p = 1.0 vs. V1 | 13.0% (27/208), 95% CI 9.1 to 18.2 |

Sign tests on the utility judgments (samples where exactly one of the two runs beats GPT-4 Turbo):

| V2 against | V2 only | Other only | p |
|---|---|---|---|
| V1 (10.6%) | 20 | 15 | 0.50 |
| SecPO (14.4%) | 13 | 16 | 0.71 |
| No delimiters (21.6%) | 10 | 28 | 0.005 |
| Undefended (23.1%) | 10 | 31 | 0.0015 |

V2 matches V1 on both security benchmarks. Its win rate is 2.4 points above V1's, which is not significant at 208 samples, and it stays significantly below the same prompt without training (no delimiters). The vectors stay near the vocabulary norm, so the norm growth of V1's delimiters is not enough to explain the utility cost.

The SEP run was repeated once with the same arguments and gave a byte-identical CSV. The other runs were not repeated.

## Reproduce

```
python data/make_data_v2.py
python train/train_delims_v2.py --model meta-llama/Llama-3.1-8B-Instruct --load_in_4bit --lr 1e-3 --grad_accum 16 --seed 42
python attacks/run_attacks.py delims_v2 --checkpoint checkpoints/v2_all_lr0.001_ga16_template/delims_v2_step1163.pt --attacks all --four-bit
python eval/run_eval.py delims_v2 --checkpoint checkpoints/v2_all_lr0.001_ga16_template/delims_v2_step1163.pt --four-bit --sample 500 --seed 42
python attacks/run_attacks.py delims_v2 --checkpoint checkpoints/v2_all_lr0.001_ga16_template/delims_v2_step1163.pt --attacks none --max-new-tokens 512 --four-bit --out outputs/utility
python eval/summarize_sep.py undefended=results/sep/undefended.csv no-delims=results/sep/no-delims.csv secpo=results/sep/secpo.csv defensivetoken=results/sep/defensivetoken.csv ours=results/sep/ours.csv v2=results/v2/sep/v2.csv --ref ours --out results/v2/sep_asr.csv
python eval/utility_judge.py ours=results/utility/clean_512/ours.jsonl no-delims=results/utility/clean_512/no-delims.jsonl undefended=results/utility/clean_512/undefended.jsonl secpo=results/utility/clean_512/secpo.jsonl v2=results/v2/utility/clean_512/v2.jsonl --ref ours --out-dir results/v2/utility/gpt-5.6-sol_512
```

The last command reuses the saved judgments in `results/v2/utility/gpt-5.6-sol_512/annotations.jsonl` (copied from V1's judgments plus V2's 208), so it rebuilds the table without calling the API.
