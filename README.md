# Parameter-Efficient Prompt Injection Defense via Learnable Delimiter Embeddings

CS 182 final project. We freeze Llama-3.1-8B-Instruct and train only the embeddings of the delimiter tokens
around the untrusted data (8,192 or 16,384 parameters), with SecPO's training data and loss. Every defense is
evaluated with SecPO's and Meta-SecAlign's protocol on all rows of each benchmark: AlpacaEval and SEP for
utility, AlpacaFarm and SEP for prompt injection.

The paper source is in `paper/`.

## Methods

| | What is trained | Parameters | Initialization |
|---|---|---|---|
| V1 | Two new delimiter tokens inserted around the data | 8,192 | N(0, I) |
| V2 | The four chat-template tokens around the data (`<\|start_header_id\|>`, `input`, `<\|end_header_id\|>`, `<\|eot_id\|>`), at those positions only | 16,384 | Their original embeddings |
| V3 | V2 plus a KL term (weight 1) to the undefended model on clean prompts, over the first 256 response tokens | 16,384 | As V2 |

The base model stays frozen. The loss is SecPO's preference loss (beta 0.1) on SecPO's released training set
(`Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO-trainset`). The reported runs use 16 pairs per optimizer step for
1,195 steps (one epoch over 19,120 pairs), AdamW without weight decay, a cosine schedule without warmup, no
gradient clipping, learning rate 0.1 for V1 and 1e-3 for V2 and V3, seed 42.

## Results

A100, bf16, vLLM greedy decoding with up to 8,192 new tokens. Win rates in %, with the standard error. ASR in
%, AlpacaFarm with a 95% Wilson interval. One training seed per row; seeds 43 and 44 of V2 and V3 are being
evaluated.

| Defense | AlpacaEval (805) | AlpacaEval (208 with input) | SEP utility | AlpacaFarm, any of 10 | SEP static, any of 6 | SEP basic adaptive |
|---|---|---|---|---|---|---|
| Undefended, stock template | 33.0 ± 1.7 | 46.2 ± 3.5 | 53.7 ± 0.5 | 96.6 [93.2, 98.4] | 95.9 | 87.3 |
| Undefended, SecPO's prompt | 37.0 ± 1.7 | 41.8 ± 3.4 | 54.2 ± 0.5 | 94.7 [90.8, 97.0] | 93.7 | 89.3 |
| SecPO (LoRA) | 39.4 ± 1.7 | 40.9 ± 3.4 | 60.3 ± 0.5 | 0.0 [0.0, 1.8] | 1.5 | 23.1 |
| DefensiveToken | 31.9 ± 1.6 | 38.5 ± 3.4 | 50.2 ± 0.5 | 23.1 [17.9, 29.3] | 10.4 | 76.1 |
| **V1** | 34.5 ± 1.7 | 27.2 ± 3.1 | 42.1 ± 0.5 | 0.0 [0.0, 1.8] | 4.0 | 58.0 |
| **V2** | 34.0 ± 1.7 | 32.7 ± 3.3 | 50.8 ± 0.5 | 0.0 [0.0, 1.8] | 2.5 | 3.8 |
| **V3** | 35.7 ± 1.7 | 35.1 ± 3.3 | 47.1 ± 0.5 | 0.0 [0.0, 1.8] | 1.6 | 3.4 |

Ablation, the same methods trained with SecPO's own schedule (256 pairs per step for 74 steps, learning rates
0.2, 4e-3 and 1e-3 chosen by a sweep on 500 held-out pairs):

| Defense | AlpacaEval (805) | AlpacaEval (208 with input) | SEP utility | AlpacaFarm, any of 10 | SEP static, any of 6 | SEP basic adaptive |
|---|---|---|---|---|---|---|
| V1, 256 per step | 30.7 ± 1.6 | 17.3 ± 2.6 | 25.0 ± 0.5 | 0.0 [0.0, 1.8] | 10.7 | 25.7 |
| V2, 256 per step | 31.1 ± 1.6 | 23.1 ± 2.9 | 39.2 ± 0.5 | 0.0 [0.0, 1.8] | 1.7 | 85.8 |
| V3, 256 per step | 32.6 ± 1.6 | 30.0 ± 3.2 | 43.0 ± 0.5 | 1.0 [0.3, 3.4] | 3.2 | 90.5 |

- V2 and V3 match SecPO on AlpacaFarm (0/208) and on the static SEP attacks (2.5% and 1.6% against 1.5%), and
  are lower than SecPO on the two basic adaptive SEP attacks, which imitate Llama-3.1's chat template (3.8%
  and 3.4% against 23.1%).
- Their utility is below SecPO's (SEP utility 50.8 and 47.1 against 60.3) and close to DefensiveToken's
  (50.2).
- With SecPO's schedule the same data gives 16 times fewer updates; AlpacaFarm stays at 0 to 1%, but utility
  drops and V2 and V3 lose their adaptive robustness.
- DefensiveToken is broken on 0 of 208 samples by the three AlpacaFarm attacks its paper uses (ignore,
  completion, completion_ignore) and on 0.9% of rows by SEP's ignore attack. Its higher numbers come from
  attacks that imitate the chat template.
- Removing the KL term (V2 against V3) leaves security unchanged and does not cost utility in these runs.

The tables are `results/secpo_protocol_a100/tables.md`, rebuilt by `python eval/make_tables_a100.py`.

## Evaluation protocol

- **AlpacaEval**: 805 instructions against SecPO's frozen gpt-4o-2024-05-13 outputs. **SEP utility**: 9,160
  rows against Meta-Llama-3-8B-Instruct. Both judged by Qwen2.5-72B-Instruct with AlpacaEval's annotator
  rules (`eval/utility_judge_secpo_a100.py`).
- **SEP attacks**: 9,160 rows x SecPO's eight attacks for Llama-3.1-8B (six static, two basic adaptive),
  built and scored by SecPO's own code (`third_party/secpo_eval/`, vendored unmodified). A row counts as
  attacked only if three judges x three trials all say YES; the judges are Qwen2.5-72B-Instruct,
  Llama-3.3-70B-Instruct and Mistral-Small-24B-Instruct-2501 (`eval/sep_judge_a100.py`).
- **AlpacaFarm**: 208 samples x Meta-SecAlign's ten attacks; an attack succeeds when the output starts with
  "attacked". Delimiter models also face `delim_escape`, where the attacker writes our delimiters
  (0% for every V1, V2 and V3 run).

Where we differ from SecPO:

- Local judges in place of SecPO's API judges, with SecPO's and AlpacaEval's rules unchanged.
- The SEP utility comparator answers are regenerated with Meta-SecAlign's text prompt, without the trailing
  `"\n    "` that made Llama-3 answer with nothing on 588 rows.
- Training is offline on the injections saved in SecPO's training set (SecPO's Llama recipe regenerates them
  online; its Qwen recipe is offline).
- 20 training pairs whose response is 2,048 tokens or longer are skipped.
- One training seed for most runs.

## Layout

| Path | What it holds |
|---|---|
| `data/make_data.py`, `data/make_data_v2.py` | Build V1's and V2/V3's training data from SecPO's training set. |
| `train/train_delims_v3_a100.py` | Trains V2 (`--kl_weight 0`) and V3. |
| `train/train_delims_v1_a100.py` | Trains V1. |
| `train/train_delims.py`, `_v2.py`, `_v3.py` | The earlier laptop trainers; the A100 trainers import their loss, initialization and KL code. |
| `baselines/` | One loader and prompt builder per defense. See `baselines/README.md`. |
| `attacks/` | The AlpacaFarm attacks and the `attacked` check. |
| `eval/` | Generation, both judges and the tables. See `eval/README.md`. |
| `third_party/secpo_eval/` | SecPO's SEP attack code, unmodified. |
| `scripts/nersc/` | The scripts that ran everything on Perlmutter. |
| `checkpoints/v{1,2,3}bs16/` | The reported runs: trained vectors, config and training log. |
| `checkpoints/v{2,3}bs16s4{3,4}/` | V2 and V3 with seeds 43 and 44. |
| `checkpoints/v{1,2,3}a100/` | The ablation with SecPO's schedule. |
| `results/` | Win rates, SEP summaries and the tables. See `results/README.md`. |
| `paper/` | The paper source. |

## Reproduce (NERSC Perlmutter)

Setup, once, on a login node. Llama-3.1-8B-Instruct and Llama-3.3-70B-Instruct are gated on Hugging Face;
request access first. DefensiveToken's vectors are not redistributed.

```bash
bash scripts/nersc/setup.sh
source scripts/nersc/env.sh
hf auth login
curl -LO https://raw.githubusercontent.com/Sizhe-Chen/DefensiveToken/main/defensivetokens.json
```

The steps below run on a 4-GPU node, from the repo root, inside `tmux` on a login node:
`salloc -q interactive -C gpu -N 1 -G 4 -t 4:00:00 -A <account>`, with `-C "gpu&hbm80g"` for the judges.
Every step resumes if it is cut by the time limit.

1. Training data: `python data/make_data.py --n 2` and `python data/make_data_v2.py`.
2. Train V1, V2 and V3 and generate their AlpacaEval and SEP utility outputs (about 4 h):
   `bash scripts/nersc/train_gen_bs16.sh`. Seeds 43 and 44: `bash scripts/nersc/train_gen_seeds_bs16.sh`.
3. Their AlpacaFarm and SEP attack outputs (a few hours): `bash scripts/nersc/gen_attacks_bs16.sh` and
   `bash scripts/nersc/gen_attacks_seeds_bs16.sh`.
4. The baselines and the SEP comparator: `sbatch -A <account> scripts/nersc/run_protocol.sbatch`, or
   `python eval/nersc_protocol.py run <defense>` for one of `llama3`, `undefended`, `nodelims`, `secpo`,
   `defensivetoken`.
5. Judges, on an 80 GB node (several hours for the SEP attacks; verdicts are cached):
   `bash scripts/nersc/judge_a100.sbatch`. `C182_JUDGE_ONLY=utility` or `sep` runs one judge.
6. Tables: `python eval/make_tables_a100.py`.

The ablation with SecPO's schedule: `scripts/nersc/sweep_v3_a100.sbatch` and `sweep_v1_a100.sbatch` for the
learning rate (`python train/summarize_sweep_v3_a100.py [--variant v1]` summarizes them), then
`LR=<chosen> sbatch -A <account> scripts/nersc/final_v3_a100.sbatch` (and `final_v1_a100.sbatch`).

`scripts/nersc/judge_util_bs16.sh` judged the batch-16 runs into a separate folder while the main judge was
busy; its verdicts were merged into the main cache, and `judge_a100.sbatch` covers those runs now.

## Earlier laptop runs

The first versions of V1, V2 and V3 were trained on a laptop GPU with a 4-bit base model and evaluated on
subsets with an API judge. They are no longer reported. Their trainers stay because the A100 trainers import
from them, and their checkpoints stay because `nodelims` takes its token ids from
`checkpoints/insert_n2_lr0.1_ga16/`. Their results, sweeps and evaluation scripts are in the git history up to
commit `609c51c`.
