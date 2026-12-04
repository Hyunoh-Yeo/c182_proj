#!/bin/bash
# Before the full run: on an interactive GPU node, check that vLLM with the exported model reproduces the
# Hugging Face bf16 loader path (batch 1) on 32 SEP rows, where our delimiters are in the prompt.
#     salloc -N 1 -C gpu -q interactive -t 01:00:00 -G 4 -A <your GPU account>
#     bash scripts/cluster/check.sh
# Different kernels can make long greedy outputs part ways late, so expect most rows identical and the rest
# sharing a long prefix. A wrong export (vectors missing) shows up as many rows differing early.
set -euo pipefail
source scripts/cluster/env.sh
CHK=outputs/vllm_check
mkdir -p "$CHK"
python eval/vllm_protocol.py export v3
python eval/vllm_protocol.py run v3 --tasks sep_utility --sample 32 --max-tokens 256 --out-root "$CHK"
python eval/generate_utility.py delims_v2 --checkpoint checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt \
    --suite sep --sample 32 --batch-size 1 --max-new-tokens 256 --out "$CHK/hf_v3_sep.jsonl"
python eval/vllm_protocol.py compare "$CHK/hf_v3_sep.jsonl" "$CHK/sep_utility/v3.jsonl"
