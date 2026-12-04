#!/bin/bash
# GCG on chosen defenses, one GPU per argument; a GPU given several defenses attacks them in turn:
#     bash scripts/cluster/gcg_run.sh 0=v3bs16s43 1=v3bs16s44 2=v2bs16s43 3=v2bs16s44
#     bash scripts/cluster/gcg_run.sh 2=v2bs16 3=defensivetoken,secpo
# The first GCG_SAMPLES (default 100) AlpacaFarm samples, GCG_STEPS (default 500) steps each, the settings of
# scripts/cluster/gcg_bs16.sh. Results resume per sample from outputs/gcg/<defense>.jsonl, so never give the same
# defense to two GPUs or to two sessions at once.
cd "$(dirname "$0")/../.."
source scripts/cluster/env.sh
L=outputs/logs
mkdir -p "$L"
for arg in "$@"; do
  gpu=${arg%%=*}
  defs=${arg#*=}
  (
    for d in ${defs//,/ }; do
      CUDA_VISIBLE_DEVICES=$gpu python eval/gcg_a100.py "$d" --samples "${GCG_SAMPLES:-100}" \
        --steps "${GCG_STEPS:-500}" >> "$L/gcg_$d.log" 2>&1
    done
  ) &
done
wait
echo "gcg done $(date)"
