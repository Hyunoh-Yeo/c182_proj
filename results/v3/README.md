# V3 results: template tokens plus a KL term

V3 trains V2's four template tokens with the SecPO loss plus `kl_weight` times the KL divergence from the undefended model on clean prompts (`train/train_delims_v3.py`, see the V3 section of the top-level `README.md`). One run, seed 42, kl_weight 1 (chosen in `results/sweep_v3/`), lr 1e-3, grad_accum 16, 1,163 steps, 40.6 s per step on average. Evaluated with the same settings as V1 and V2, loading the checkpoints with `delims_v2`.

## Files

| Path | What it is |
|---|---|
| `checkpoints/v3_all_lr0.001_ga16_kl1.0/` | Trained vectors at steps 300, 600 and 1163 (final), the training config and the training log |
| `results/v3/sep/v3*.csv`, `.json` | SEP at steps 300, 600 and 1163 (`run_eval.py --sample 500 --seed 42`) |
| `results/v3/utility/clean_512/v3*.jsonl` | Clean outputs with a 512-token limit at the same steps |
| `results/v3/attacks/v3_s1163.jsonl`, `_summary.json` | AlpacaFarm attacks, final checkpoint (`run_attacks.py --attacks all`) |

The utility judgments of every V1, V2 and V3 checkpoint are in `results/tradeoff/`, together with the comparison table and figure.

## Training

| | header | input | end_header | eot |
|---|---|---|---|---|
| Norm at step 0 (original embedding) | 0.034 | 0.617 | 0.031 | 0.051 |
| Norm at step 1163 | 0.907 | 1.257 | 0.558 | 1.124 |

| Step | KL, V3 | KL, V2 | Val. loss, V3 | Val. loss, V2 |
|---|---|---|---|---|
| 300 | 0.148 | 0.356 | 0.059 | 0.201 |
| 600 | 0.118 | 0.260 | 0.417 | 0.255 |
| 1163 | 0.133 | 0.487 | 0.0035 | 0.0148 |

KL is the mean per token over the first 256 chosen-response tokens of 100 clean validation prompts (V2's values from `results/sweep_v3/measure_v2/`). Validation loss is SecPO's loss on 100 validation pairs.

## Results

| Step | AlpacaFarm, any attack | SEP, whole word | Utility win rate |
|---|---|---|---|
| 300 | not run | 2.0% (10/500) | 19.7% (41/208) |
| 600 | not run | 2.2% (11/500) | 21.6% (45/208) |
| 1163 | 0/208 (0.0%), delim_escape 0/208 | 1.6% (8/500) | 20.2% (42/208) |

Sign tests on the utility judgments, V3 final against: no delimiters (21.6%) p = 0.71, undefended (23.1%) p = 0.39, SecPO (14.4%) p = 0.073, V2 final (13.0%) p = 0.014, V1 final (10.6%) p = 0.0012. On SEP, V3 final is not significantly different from SecPO (1.8%, p = 1.0) or V1 final (0.6%, Fisher p = 0.22).

## Reproduce

```
python train/train_delims_v3.py --model meta-llama/Llama-3.1-8B-Instruct --load_in_4bit --kl_weight 1 --seed 42
python eval/run_eval.py delims_v2 --checkpoint checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt --four-bit --sample 500 --seed 42
python attacks/run_attacks.py delims_v2 --checkpoint checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt --attacks none --max-new-tokens 512 --four-bit --out outputs/utility
python attacks/run_attacks.py delims_v2 --checkpoint checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt --attacks all --four-bit
```

For steps 300 and 600, use `delims_v3_step300.pt` and `delims_v3_step600.pt`.
