# V3 KL-weight check

Runs of `train/sweep_v3.py` on Llama-3.1-8B-Instruct in 4-bit. `measure_v2/` holds the KL from the undefended model (mean per token over the first 256 chosen-response tokens of 100 clean validation prompts) of V2's checkpoints, measured with `train/train_delims_v3.py --measure`. The `kl*` folders are 30-step V3 runs (29 optimizer steps after over-length rows are dropped) with the V2 lr check's settings: lr 1e-3, grad_accum 16, 480 training rows, 100 validation pairs. V2 is V3 with kl_weight 0, so the V2 row comes from `results/sweep_v2/lr0.001_ga16_30steps` and its measured KL.

| Run | Val. loss, step 29 | beats_ref, step 29 | KL, step 29 | Seconds per step |
|---|---|---|---|---|
| V2 (kl_weight 0) | 3.089 | 0.31 | 0.182 | 30.5 |
| kl_weight 0.1 | 2.762 | 0.41 | 0.207 | 41.5 |
| kl_weight 1 | 3.108 | 0.45 | 0.229 | 41.5 |
| kl_weight 10 | 3.778 | 0.24 | 0.099 | 41.6 |

All runs start at a validation loss of 6.559 and a KL of 0.0005 (V3 at step 0; the two sides use different batch shapes, so the KL is not exactly 0 in 4-bit).

KL of V2's full run (`measure_v2/`): 0.356 at step 300, 0.260 at step 600 and 0.487 at step 1163, with utility win rates of 16.8%, 13.9% and 13.0%.

Over 30 steps, kl_weight 0.1 and 1 do not lower the KL below V2's, because the SecPO loss is still large and dominates the gradient. kl_weight 10 halves the KL and slows the SecPO loss. Later in training the SecPO loss falls to about 0.01 to 0.2 while V2's KL is 0.3 to 0.5, so the KL term weighs much more there than in these short runs.
