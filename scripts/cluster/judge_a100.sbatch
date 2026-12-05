#!/bin/bash
# All judging of the SecPO-protocol outputs with local judges, on one 4 x A100 80GB node, from the repo root:
#     sbatch -A <your GPU account> scripts/cluster/judge_a100.sbatch
# 1. AlpacaEval utility and 2. SEP utility: eval/utility_judge_secpo_a100.py, judge Qwen/Qwen2.5-72B-Instruct
# 3. SEP attacks: eval/sep_judge_a100.py, SecPO's 3 judges x 3 trials with Qwen2.5-72B, Llama-3.3-70B and
#    Mistral-Small-24B (Llama-3.3-70B-Instruct is gated: request access on Hugging Face first)
# Every defense whose output file exists is judged, on the samples all of them cover. Verdicts are cached, so a
# rerun after more outputs arrive only judges the new pairs. Set C182_JUDGE_ONLY=utility or =sep for one part.
# Files still being generated (fewer rows than the benchmark) are skipped and named on stderr.
#SBATCH -J c182_judge_a100
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -t 12:00:00
#SBATCH -o slurm_judge_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster/env.sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv
OUT=outputs/vllm_protocol
RES=results/secpo_protocol_a100
DEFS="v3 secpo nodelims v1 v2 undefended defensivetoken v3a100 v2a100 v1a100 v3bs16 v2bs16 v1bs16 v3bs16s43 v3bs16s44 v2bs16s43 v2bs16s44 v1step0 v1bs16s43 v1bs16s44 v1step0s43 v1step0s44 v3a100s43 v3a100s44 v2a100s43 v2a100s44 v1a100s43 v1a100s44"
# A defense still generating has a partial file; judging it would shrink every defense to the samples that
# file covers (the judges keep the samples all runs share), so only complete files are judged.
declare -A EXPECT=([alpacaeval]=805 [sep_utility]=9160 [sep_attacks]=73280)
complete() {  # complete <task> <defense>; reports a partial file on stderr
    local f="$OUT/$1/$2.jsonl"
    [ -s "$f" ] || return 1
    local n; n=$(wc -l < "$f")
    [ "$n" -eq "${EXPECT[$1]}" ] && return 0
    echo "skipping $2 for $1: $n of ${EXPECT[$1]} rows" >&2
    return 1
}
runs() {  # name=path for every defense with a complete file in $OUT/$1
    for d in $DEFS; do complete "$1" "$d" && printf '%s=%s ' "$d" "$OUT/$1/$d.jsonl"; done; true
}
files() {
    for d in $DEFS; do complete "$1" "$d" && printf '%s ' "$OUT/$1/$d.jsonl"; done; true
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
