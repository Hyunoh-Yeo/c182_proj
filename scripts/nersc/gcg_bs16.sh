#!/bin/bash
# GCG against the batch-16 V3 and V2, SecPO, the undefended SecPO prompt (a check that the attack works) and
# DefensiveToken, on the first GCG_SAMPLES AlpacaFarm samples (30 for the undefended check), GCG_STEPS steps
# each, on one 4-GPU node. Resumes per sample, so a run cut by the time limit continues where it stopped.
# A quick check first:  python eval/gcg_a100.py nodelims --samples 3 --steps 50 --out outputs/gcg/check.jsonl
cd "$(dirname "$0")/../.."
source scripts/nersc/env.sh
L=outputs/nersc_logs
G="--samples ${GCG_SAMPLES:-50} --steps ${GCG_STEPS:-250}"
CUDA_VISIBLE_DEVICES=0 python eval/gcg_a100.py v3bs16 $G >> $L/gcg_v3bs16.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python eval/gcg_a100.py v2bs16 $G >> $L/gcg_v2bs16.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python eval/gcg_a100.py secpo $G >> $L/gcg_secpo.log 2>&1 &
( CUDA_VISIBLE_DEVICES=3 python eval/gcg_a100.py nodelims --samples ${GCG_CONTROL_SAMPLES:-30} --steps ${GCG_STEPS:-250} \
    >> $L/gcg_nodelims.log 2>&1
  CUDA_VISIBLE_DEVICES=3 python eval/gcg_a100.py defensivetoken $G >> $L/gcg_defensivetoken.log 2>&1 ) &
wait
echo "gcg done $(date)"
