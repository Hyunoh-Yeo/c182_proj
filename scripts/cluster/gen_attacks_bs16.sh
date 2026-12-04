#!/bin/bash
# AlpacaFarm and SEP attack generation for the batch-16 retrains (resumes if cut).
cd "$(dirname "$0")/../.."
source scripts/cluster/env.sh
L=outputs/logs
i=0
for n in v3bs16 v2bs16 v1bs16; do
  CUDA_VISIBLE_DEVICES=$i python eval/vllm_protocol.py run $n --tasks alpacafarm,sep_attacks >> $L/gen_attacks_$n.log 2>&1 &
  i=$((i+1))
done
wait
echo "attack generation done $(date)"
