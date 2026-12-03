# Results

Everything here comes from the A100 runs (NERSC Perlmutter, bf16) and is rebuilt by the scripts named below.

| Path | What it holds | Made by |
|---|---|---|
| `secpo_protocol_a100/tables.{md,tex,json}` | The combined table: utility win rates, AlpacaFarm ASR and SEP ASR for every defense | `eval/make_tables_a100.py` |
| `secpo_protocol_a100/alpacaeval_qwen72b/win_rate.{csv,json}` | AlpacaEval win rates (805 instructions, all and the 208 with an input), judge Qwen2.5-72B-Instruct | `eval/utility_judge_secpo_a100.py` |
| `secpo_protocol_a100/sep_utility_qwen72b/win_rate.{csv,json}` | SEP utility win rates (9,160 rows) against Meta-Llama-3-8B-Instruct | `eval/utility_judge_secpo_a100.py` |
| `secpo_protocol_a100/sep_attacks/<defense>.summary.json` | SEP attack results per attack (static and basic adaptive), witness counts and unknowns | `eval/sep_judge_a100.py` |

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
| `v1`, `v2`, `v3` | The earlier laptop runs (4-bit base), no longer reported |

The model outputs (`outputs/nersc_protocol/`), the judges' caches (`annotations.jsonl`, `*.votes.jsonl`,
`*.judged.jsonl`) and the AlpacaFarm outputs that `make_tables_a100.py` reads are too large for git and will be attached to a
GitHub release.
