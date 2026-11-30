#!/bin/bash
# All judging of the SecPO-protocol outputs with local judges, on one 4 x A100 80GB node, from the repo root:
#     sbatch -A <your GPU account> scripts/nersc/judge_a100.sbatch
# 1. AlpacaEval utility and 2. SEP utility: eval/utility_judge_secpo_a100.py, judge Qwen/Qwen2.5-72B-Instruct
# 3. SEP attacks: eval/sep_judge_a100.py, SecPO's 3 judges x 3 trials with Qwen2.5-72B, Llama-3.3-70B and
#    Mistral-Small-24B (Llama-3.3-70B-Instruct is gated: request access on Hugging Face first)
# Every defense whose output file exists is judged, on the samples all of them cover. Verdicts are cached, so a
# rerun after more outputs arrive only judges the new pairs. Set C182_JUDGE_ONLY=utility or =sep for one part.
#SBATCH -J c182_judge_a100
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -t 12:00:00
#SBATCH -o nersc_judge_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/nersc/env.sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv
OUT=outputs/nersc_protocol
RES=results/secpo_protocol_a100
DEFS="v3 secpo nodelims v1 v2 undefended defensivetoken v3a100 v2a100 v1a100"
runs() {  # name=path for every defense with a file in $OUT/$1
    for d in $DEFS; do [ -s "$OUT/$1/$d.jsonl" ] && printf '%s=%s ' "$d" "$OUT/$1/$d.jsonl"; done; true
}
files() {
    for d in $DEFS; do [ -s "$OUT/$1/$d.jsonl" ] && printf '%s ' "$OUT/$1/$d.jsonl"; done; true
}
ONLY="${C182_JUDGE_ONLY:-all}"
if [ "$ONLY" != sep ]; then
    python eval/utility_judge_secpo_a100.py --suite alpacaeval $(runs alpacaeval) --ref v3 \
        --out-dir "$RES/alpacaeval_qwen72b"
    python eval/utility_judge_secpo_a100.py --suite sep --reference "$OUT/sep_utility/llama3.jsonl" \
        $(runs sep_utility) --ref v3 --out-dir "$RES/sep_utility_qwen72b"
fi
if [ "$ONLY" != utility ]; then
    python eval/sep_judge_a100.py $(files sep_attacks) --common --work "$OUT/sep_judged"
    mkdir -p "$RES/sep_attacks"
    cp "$OUT"/sep_judged/*.summary.json "$RES/sep_attacks/"
fi
