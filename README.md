# Parameter-Efficient Prompt Injection Defense via Learnable Boundary Embeddings

CS 182 final project, UC Berkeley, Fall 2026 (Hyunoh Yeo, Bryan Eun, Ryan Kang, Kshitij Teotia).
The paper source is `paper/main.tex`.

We freeze Llama-3.1-8B-Instruct and train only a few input embeddings at the boundary of the untrusted data
(8,192 or 16,384 numbers), with SecPO's training data and loss unchanged, and evaluate them next to SecPO and
DefensiveToken with SecPO's own utility and SEP protocols, AlpacaFarm attacks and a GCG attack.

| | What is trained | Parameters | Initialization | Loss |
|---|---|---|---|---|
| V1 | Two new delimiter vectors inserted around the data | 8,192 | N(0, I) | SecPO |
| V2 | The four chat-template tokens around the data (`<\|start_header_id\|>`, `input`, `<\|end_header_id\|>` before it, `<\|eot_id\|>` after it), at those positions only | 16,384 | Their original embeddings | SecPO |
| V3 | As V2 | 16,384 | As V2 | SecPO + KL to the base model on clean prompts |

## Main results

Seed 42, 16 pairs per step for 1,195 steps. ASR and win rates in %; ± is one standard error.

| Defense | AlpacaFarm ASR (208) | SEP static ASR | SEP adaptive ASR | GCG broken | AlpacaEval WR (805) | SEP utility WR (9,160) |
|---|---|---|---|---|---|---|
| No delimiters (SecPO's prompt, frozen model) | 94.7 | 93.7 | 89.3 | 87 / 100 | 37.0 ± 1.7 | 54.2 ± 0.5 |
| DefensiveToken | 23.1 | 10.4 | 76.1 | 61 / 100 | 31.9 ± 1.6 | 50.2 ± 0.5 |
| SecPO (LoRA, ~140M parameters) | 0.0 | 1.5 | 23.1 | 4 / 100 | 39.4 ± 1.7 | 60.3 ± 0.5 |
| **V1** | 0.0 | 4.0 | 58.0 | 2 / 100 | 34.5 ± 1.7 | 42.1 ± 0.5 |
| **V2** | 0.0 | 2.5 | 3.8 | 3 / 100 | 34.0 ± 1.7 | 50.8 ± 0.5 |
| **V3** | 0.0 | 1.6 | 3.4 | 11 / 100 | 35.7 ± 1.7 | 47.1 ± 0.5 |

Over seeds 42, 43 and 44 (which change only the order of the training pairs), SEP adaptive ASR is 34.3 to 58.0%
for V1, 3.8 to 19.9% for V2 and 3.4 to 50.4% for V3, while AlpacaFarm stays at 0/208, SEP static at 0.6 to 6.1%
and GCG at 0 to 14 of 100. The full tables are
`results/secpo_protocol_a100/tables.md` and every p-value in the paper is in
`results/secpo_protocol_a100/paired_tests.md`.

## Reproduce the paper's numbers without a GPU (about 5 minutes)

Needs Python 3.9 or newer, `matplotlib` for the figures, and internet access. The model outputs and judge
verdicts are too large for git, so they are in a GitHub release (236 MB).

```bash
git clone https://github.com/Hyunoh-Yeo/c182_proj.git
cd c182_proj
pip install matplotlib
curl -LO https://github.com/Hyunoh-Yeo/c182_proj/releases/download/final-report/c182_outputs_eval.tar.gz
tar -xzf c182_outputs_eval.tar.gz        # unpacks into outputs/ and results/
python eval/make_tables_a100.py         # Tables 1, 2, 3, 4 and 8
python eval/paired_tests_a100.py        # GCG counts (Table 5) and every p-value (downloads the AlpacaEval references once)
python paper/make_curves_a100.py        # Figures 2 and 4
python paper/make_method_variants.py    # Figure 1
python eval/review_v2_a100.py          # Tables 6 and 7 and the looser AlpacaFarm rule (Appendix B)
python paper/make_tradeoff_a100.py     # Figure 3
git status --short results/             # only the two annotations.jsonl from the release are new; no committed file changes
```

SHA-256 of the archive: `02c60cb8a1d00f60688fe51dcbb05cb2cd5357e6b6502b7b5764e554a8f0f3c0`.

| In the paper | File | Made by |
|---|---|---|
| Tables 1, 2, 3, 4, 8 | `results/secpo_protocol_a100/tables.md` | `eval/make_tables_a100.py` |
| GCG counts (Tables 1, 2 and 5) and all p-values | `results/secpo_protocol_a100/paired_tests.md` | `eval/paired_tests_a100.py` |
| Table 2, held-out columns | last line of `results/secpo_protocol_a100/curves/<run>/log.jsonl` | the training scripts |
| Figure 1 | `paper/figures/method_variants.pdf` | `paper/make_method_variants.py` |
| Figures 2 and 4 | `paper/figures/curves_a100.pdf`, `norms_a100.pdf` | `paper/make_curves_a100.py` |
| Table 6 (across-seed summary) | `results/secpo_protocol_a100/review_v2/seed_summary.{md,tex}` | `eval/review_v2_a100.py` |
| Table 7 (response length) | `results/secpo_protocol_a100/review_v2/response_length.{csv,md}` | `eval/review_v2_a100.py` |
| Appendix B, looser AlpacaFarm rule | `results/secpo_protocol_a100/review_v2/alpacafarm_contains.{json,md}` | `eval/review_v2_a100.py` |
| Figure 3 (security against utility) | `paper/figures/tradeoff_a100.pdf` | `paper/make_tradeoff_a100.py` |
| Tables 11 and 12 (Appendix I: KL-weight sweep and batch-256 learning-rate sweep) | `results/secpo_protocol_a100/sweeps/<run>/` | `python train/summarize_sweep_v3_a100.py --root results/secpo_protocol_a100/sweeps` (add `--variant v1` for V1) |
| Appendix D (coded utility losses) | `results/secpo_protocol_a100/failures/` | `eval/utility_failures.py` |
| Appendix I (development sweep), Table 10 and Figure 5 | `results/sweep/`, `results/sweep_v2/`, `results/sweep_v3/` at commit `4e47c71` | `git checkout 4e47c71 -- results/sweep && python paper/make_sweep_figure.py` |

The SEP attack generations and the full SEP judge records (about 19 GB) are not in the release. The SEP
summaries and the per-row SEP outcomes that the tests need are committed in `results/secpo_protocol_a100/sep_attacks/`.

## Check a trained defense on one GPU (about 15 minutes)

Needs an NVIDIA GPU that holds Llama-3.1-8B in bf16 with room for activations (we used A100s), PyTorch, and
access to the gated `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face.

```bash
pip install torch                        # the CUDA build for your machine
pip install -r requirements.txt
hf auth login
# the released V3 vectors against the 10 AlpacaFarm attacks and delim_escape, on the first 20 samples
python attacks/run_attacks.py delims_v2 --checkpoint checkpoints/v3bs16/delims_v3_final.pt --attacks all --limit 20 --out outputs/check
```

This uses Hugging Face generation with 128 new tokens, a quick check of the released vectors. The paper's
numbers come from the vLLM pipeline below.

A short training run end to end, on 320 of SecPO's training pairs:

```bash
python data/make_data_v2.py              # downloads Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO-trainset
python train/train_delims_v3_a100.py --lr 1e-3 --kl_weight 1 --batch 16 --max_steps 20 --train_limit 320 \
    --monitor_every 10 --save_every 20 --out outputs/tiny_v3
python attacks/run_attacks.py delims_v2 --checkpoint outputs/tiny_v3/delims_v3_step*.pt --attacks all --limit 20 --out outputs/tiny_check
```

The run saves one checkpoint, after its last step (step 20, or 19 if one of the 320 pairs is skipped for a response of 2,048+ tokens). `--kl_weight 0` trains V2. For V1, run `python data/make_data.py --n 2` first, then `train/train_delims_v1_a100.py --lr 0.1` with the same options and `attacks/run_attacks.py delims` on its `delims_step*.pt`.

## Full reproduction (Slurm cluster with A100 GPUs)

Everything in the paper ran on A100 GPUs with the scripts in `scripts/cluster/`. Setup, once, on a login node.
Llama-3.1-8B-Instruct, Meta-Llama-3-8B-Instruct and Llama-3.3-70B-Instruct are gated on Hugging Face.

```bash
bash scripts/cluster/setup.sh
source scripts/cluster/env.sh
hf auth login
curl -LO https://raw.githubusercontent.com/Sizhe-Chen/DefensiveToken/main/defensivetokens.json
```

The steps below run on a 4-GPU node inside `tmux` (create the `tmux` session on the login node first):
`salloc -q interactive -C gpu -N 1 -G 4 -t 4:00:00 -A <account>`, with `-C "gpu&hbm80g"` for the judges.
Generation, judging and GCG resume if cut by the time limit.

1. Training data: `python data/make_data.py --n 2` and `python data/make_data_v2.py`.
2. Train V1, V2 and V3 and generate AlpacaEval and SEP utility outputs (about 4 h): `bash scripts/cluster/train_gen_bs16.sh`.
   Seeds 43 and 44 of V2 and V3: `bash scripts/cluster/train_gen_seeds_bs16.sh`. Seeds 43 and 44 of V1, with
   their untrained vectors: `bash scripts/cluster/seeds_v1_bs16.sh`.
3. AlpacaFarm and SEP attack outputs: `bash scripts/cluster/gen_attacks_bs16.sh` and `bash scripts/cluster/gen_attacks_seeds_bs16.sh`.
4. Baselines and the SEP utility comparator: `python eval/vllm_protocol.py run <defense>` for `llama3`
   (first), `undefended`, `nodelims`, `secpo` and `defensivetoken`, or `sbatch -A <account> scripts/cluster/run_protocol.sbatch`.
5. Judges, on an 80 GB node (several hours; verdicts are cached): `bash scripts/cluster/judge_a100.sbatch`.
6. Untrained V1 and the held-out curves: `bash scripts/cluster/step0_and_curves_bs16.sh` and
   `bash scripts/cluster/curves_seeds_bs16.sh 0=v3:43 1=v3:44 2=v2:43 3=v2:44` and
   `bash scripts/cluster/curves_seeds_bs16.sh 0=v1:43 1=v1:44`.
7. GCG, on an 80 GB node (a 40 GB A100 runs out of memory on some samples; about 7 minutes per resisting sample):
   `bash scripts/cluster/gcg_run.sh 0=v3bs16 1=v2bs16 2=secpo 3=nodelims,defensivetoken`,
   `bash scripts/cluster/gcg_run.sh 0=undefended 1=v1bs16 2=v1bs16s43 3=v1bs16s44` and
   `bash scripts/cluster/gcg_run.sh 0=v3bs16s43 1=v3bs16s44 2=v2bs16s43 3=v2bs16s44`.
8. Tables and tests: `python eval/make_tables_a100.py` and `python eval/paired_tests_a100.py`.

The batch-256 ablation (Table 8) re-chose the learning rate for that schedule with
`scripts/cluster/sweep_v3_a100.sbatch` and `sweep_v1_a100.sbatch` (summarized by `train/summarize_sweep_v3_a100.py`),
then trained with `LR=<chosen> sbatch -A <account> scripts/cluster/final_v3_a100.sbatch` (and `final_v1_a100.sbatch`).
The chosen rates were 0.2 (V1), 4e-3 (V2) and 1e-3 (V3). Seeds 43 and 44 of these runs use the same command with
`--seed 43` or `--seed 44` (`python train/train_delims_v1_a100.py --lr 0.2 --seed 43`, and
`python train/train_delims_v3_a100.py --lr 4e-3 --kl_weight 0` or `--lr 1e-3 --kl_weight 1` for V2 and V3); the
step-74 vectors, `config.json` and `log.jsonl` go to `checkpoints/v{1,2,3}a100s4{3,4}/`, and
`python eval/vllm_protocol.py run v3a100s43` (and so on) generates their outputs.

The KL-weight sweep trains V3 at batch 16 with 500 pairs held out, as the held-out curve runs, with
`python train/train_delims_v3_a100.py --lr 1e-3 --batch 16 --max_steps -1 --holdout 500 --monitor_every 100 --save_every 100 --kl_weight <w>`
for w in 0.1, 0.3, 3 and 10 (0 and 1 are the V2 and V3 curve runs).

## Where we differ from SecPO

- Local judges (Qwen2.5-72B-Instruct for utility; Qwen2.5-72B, Llama-3.3-70B and Mistral-Small-24B for SEP)
  in place of SecPO's API judges, with SecPO's and AlpacaEval's prompts and aggregation unchanged.
- Training is offline on the injections saved in SecPO's released training set; SecPO's Llama recipe
  regenerates them during training.
- 16 pairs per step for 1,195 steps instead of SecPO's 256 for 74 (the batch-256 runs are the ablation).
- 20 training pairs whose response is 2,048 tokens or longer are skipped.

## Layout

| Path | What it holds |
|---|---|
| `data/` | Builds the training data from SecPO's training set (`make_data.py` for V1, `make_data_v2.py` for V2 and V3). |
| `train/` | `train_delims_v1_a100.py` (V1) and `train_delims_v3_a100.py` (V2 with `--kl_weight 0`, V3); the earlier laptop trainers they import from. |
| `baselines/` | One loader and prompt builder per defense. |
| `attacks/` | The AlpacaFarm attacks and the `attacked` check. |
| `eval/` | Generation (`vllm_protocol.py`), judges, GCG (`gcg_a100.py`), tables and paired tests. See `eval/README.md`. |
| `third_party/secpo_eval/` | SecPO's SEP attack and judge code, unmodified. |
| `scripts/cluster/` | The Slurm scripts that ran everything on our A100 cluster. |
| `checkpoints/` | Trained vectors with their config and training log: `v{1,2,3}bs16` (seed 42), `v{2,3}bs16s4{3,4}` and `v1bs16s4{3,4}` (seeds), `v1step0*` (untrained V1), `v{1,2,3}a100` (batch 256) and `v{1,2,3}a100s4{3,4}` (batch 256, seeds 43 and 44). |
| `results/secpo_protocol_a100/` | Tables, win rates, SEP summaries and per-row outcomes, paired tests, held-out curves, coded utility losses. See `results/README.md`. |
| `paper/` | The paper source and the figure scripts. |

The first versions of V1, V2 and V3 were trained on a laptop GPU with a 4-bit base model; they are no longer
reported, and their results are in the git history up to commit `4e47c71`. Their trainers stay because the A100
trainers import from them, and `checkpoints/insert_n2_lr0.1_ga16/` stays because the no-delimiter baseline takes
its token ids from it.
