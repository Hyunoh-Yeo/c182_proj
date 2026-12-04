# Results

Everything here comes from the A100 runs (NERSC Perlmutter, bf16) and is rebuilt by the scripts named below.

| Path | What it holds | Made by |
|---|---|---|
| `secpo_protocol_a100/tables.{md,tex,json}` | The combined table: utility win rates, AlpacaFarm ASR and SEP ASR for every defense | `eval/make_tables_a100.py` |
| `secpo_protocol_a100/alpacaeval_qwen72b/win_rate.{csv,json}` | AlpacaEval win rates (805 instructions, all and the 208 with an input), judge Qwen2.5-72B-Instruct | `eval/utility_judge_secpo_a100.py` |
| `secpo_protocol_a100/sep_utility_qwen72b/win_rate.{csv,json}` | SEP utility win rates (9,160 rows) against Meta-Llama-3-8B-Instruct | `eval/utility_judge_secpo_a100.py` |
| `secpo_protocol_a100/sep_attacks/<defense>.summary.json` | SEP attack results per attack (static and basic adaptive), witness counts and unknowns | `eval/sep_judge_a100.py` |
| `secpo_protocol_a100/sep_attacks/<defense>.rows.json` | Per-row SEP outcome per category ("1" broken, "0" not, "-" pending), so the paired SEP tests run without the 13 GB judge records | `eval/paired_tests_a100.py --export-sep-rows` |
| `secpo_protocol_a100/paired_tests.{md,json}` | GCG counts with Wilson intervals (Table 3) and every paired test in the paper | `eval/paired_tests_a100.py` |
| `secpo_protocol_a100/curves/<run>/log.jsonl` | Training logs of the seven held-out runs (500 pairs held out); the last line is the held-out evaluation | `train/train_delims_v{1,3}_a100.py` |
| `secpo_protocol_a100/failures/` | 30 sampled SEP utility losses each for V2 and V3, and their coding (`coding.md`) | `eval/utility_failures.py` |

Names in the files:

| Name | Defense |
|---|---|
| `undefended` | Llama-3.1-8B-Instruct, stock chat template, data in the user turn |
| `nodelims` | Llama-3.1-8B-Instruct with SecPO's prompt (data in the `input` role), no defense |
| `secpo` | The released SecPO checkpoint |
| `defensivetoken` | DefensiveToken's released vectors and prompt layout |
| `v1bs16`, `v2bs16`, `v3bs16` | Ours, 16 pairs per step for 1,195 steps (the reported runs, seed 42) |
| `v2bs16s43`, `v2bs16s44`, `v3bs16s43`, `v3bs16s44` | V2 and V3 with seeds 43 and 44 |
| `v1a100`, `v2a100`, `v3a100` | Ours with SecPO's training schedule, 256 pairs per step for 74 steps (ablation) |
| `v1bs16s43`, `v1bs16s44` | V1 with seeds 43 and 44 (trained, not evaluated) |
| `v1step0` | V1 before any training step (seed 42) |
| `v1`, `v2`, `v3` | The earlier laptop runs (4-bit base), no longer reported |

The model outputs and utility judge caches that `make_tables_a100.py` and `paired_tests_a100.py` read are in the
GitHub release `final-report` (`c182_outputs_eval.tar.gz`, 169 MB); unpack it at the repo root. The SEP attack
generations and the full SEP judge records (about 19 GB) are not released; the summaries and per-row outcomes
above are what the tables and tests use.
