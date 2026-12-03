#!/bin/bash
# Utility judge (Qwen2.5-72B) for the batch-16 retrains, next to the laptop and batch-256 versions.
# The cache is seeded from the main utility run, so only the batch-16 outputs are judged anew.
cd "$(dirname "$0")/../.."
source scripts/nersc/env.sh
P=outputs/nersc_protocol; R=results/secpo_protocol_a100; L=outputs/nersc_logs
for n in v3bs16 v2bs16 v1bs16; do
  [ "$(wc -l < $P/sep_utility/$n.jsonl)" = 9160 ] && [ "$(wc -l < $P/alpacaeval/$n.jsonl)" = 805 ] || { echo "generation incomplete: $n"; exit 1; }
done
for s in sep_utility alpacaeval; do
  mkdir -p $R/${s}_qwen72b_bs16
  [ -f $R/${s}_qwen72b_bs16/annotations.jsonl ] || cp $R/${s}_qwen72b/annotations.jsonl $R/${s}_qwen72b_bs16/
done
runs() { for n in v3 v3a100 v3bs16 v2 v2a100 v2bs16 v1 v1a100 v1bs16; do echo -n "$n=$P/$1/$n.jsonl "; done; }
python eval/utility_judge_secpo_a100.py $(runs sep_utility) --suite sep --reference $P/sep_utility/llama3.jsonl --out-dir $R/sep_utility_qwen72b_bs16 > $L/judge_util_bs16.log 2>&1
python eval/utility_judge_secpo_a100.py $(runs alpacaeval) --suite alpacaeval --out-dir $R/alpacaeval_qwen72b_bs16 >> $L/judge_util_bs16.log 2>&1
echo "utility judge done $(date)"
