#!/bin/bash
# AlpacaFarm and SEP attack generation for the extra seeds (43, 44) of V2 and V3 at batch 16 (resumes if cut).
cd "$(dirname "$0")/../.."
source scripts/nersc/env.sh
L=outputs/nersc_logs
i=0
for n in v3bs16s43 v3bs16s44 v2bs16s43 v2bs16s44; do
  CUDA_VISIBLE_DEVICES=$i python eval/nersc_protocol.py run $n --tasks alpacafarm,sep_attacks >> $L/gen_attacks_$n.log 2>&1 &
  i=$((i+1))
done
wait
echo "seed attack generation done $(date)"
