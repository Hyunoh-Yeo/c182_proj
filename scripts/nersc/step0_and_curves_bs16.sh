#!/bin/bash
# Two checks the reviews asked for, on one 4-GPU node (about 3.5 h):
#   GPU 0: V1 before training. One optimizer step at learning rate 0 saves exactly the seed-42 N(0, I) vectors
#          the batch-16 run starts from; they are then evaluated like any defense (AlpacaFarm and utility).
#   GPUs 1-3: V3, V2 and V1 at batch 16 with the 500 held-out pairs, for training and validation curves
#          (val_* on 100 held-out pairs every 100 steps, then all 500 after the last step).
cd "$(dirname "$0")/../.."
source scripts/nersc/env.sh
L=outputs/nersc_logs
C="--batch 16 --max_steps -1 --holdout 500 --monitor_every 100 --save_every 100"
(
  CUDA_VISIBLE_DEVICES=0 python train/train_delims_v1_a100.py --lr 0 --batch 16 --max_steps 1 --save_every 1 \
    --out "outputs/v1a100_n{n}_lr{lr}_bs{bs}_ho{ho}_step0" > $L/train_v1step0.log 2>&1 &&
  d=outputs/v1a100_n2_lr0.0_bs16_ho0_step0 && mkdir -p checkpoints/v1step0 &&
  cp $d/delims_step1.pt checkpoints/v1step0/delims_final.pt && cp $d/config.json $d/log.jsonl checkpoints/v1step0/ &&
  CUDA_VISIBLE_DEVICES=0 python eval/nersc_protocol.py run v1step0 --tasks alpacafarm,sep_utility,alpacaeval > $L/gen_v1step0.log 2>&1
) &
CUDA_VISIBLE_DEVICES=1 python train/train_delims_v3_a100.py --lr 1e-3 --kl_weight 1.0 $C > $L/train_v3bs16_ho500.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python train/train_delims_v3_a100.py --lr 1e-3 --kl_weight 0 $C > $L/train_v2bs16_ho500.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python train/train_delims_v1_a100.py --lr 0.1 $C > $L/train_v1bs16_ho500.log 2>&1 &
wait
echo "step-0 and curves done $(date)"
