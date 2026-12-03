#!/bin/bash
cd "$(dirname "$0")/../.."
source scripts/nersc/env.sh
L=outputs/nersc_logs
C="--batch 16 --max_steps -1 --holdout 0 --monitor_every 100 --save_every 100"
CUDA_VISIBLE_DEVICES=0 python train/train_delims_v3_a100.py --lr 1e-3 --kl_weight 1.0 $C > $L/v3_bs16.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python train/train_delims_v3_a100.py --lr 1e-3 --kl_weight 0 $C > $L/v2_bs16.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python train/train_delims_v1_a100.py --lr 0.1 $C > $L/v1_bs16.log 2>&1 &
wait
echo "training done $(date)"
for d in v3a100_all_lr0.001_bs16_kl1.0_ho0:v3bs16:delims_v3 v3a100_all_lr0.001_bs16_kl0.0_ho0:v2bs16:delims_v3 v1a100_n2_lr0.1_bs16_ho0:v1bs16:delims; do
  IFS=: read src name pre <<< "$d"
  mkdir -p checkpoints/$name
  cp outputs/$src/${pre}_step1195.pt checkpoints/$name/${pre}_final.pt || { echo "missing step1195 in $src"; exit 1; }
  cp outputs/$src/config.json outputs/$src/log.jsonl checkpoints/$name/
done
echo "checkpoints copied $(date)"
i=0
for name in v3bs16 v2bs16 v1bs16; do
  CUDA_VISIBLE_DEVICES=$i python eval/nersc_protocol.py run $name --tasks sep_utility,alpacaeval > $L/gen_$name.log 2>&1 &
  i=$((i+1))
done
wait
echo "generation done $(date)"
