#!/bin/bash
# Learning-rate choice for V1 with SecPO's training settings (train/train_delims_v1_a100.py), from the repo root:
#     sbatch -A <your GPU account> scripts/nersc/sweep_v1_a100.sbatch
# One learning rate per GPU. Each run holds out the laptop V1 run's 500 validation pairs (--holdout 500) and
# scores all of them after the last step. The laptop V1 used 0.1 at a batch of 16; the batch here is 16x larger,
# so the rates span 2x to 16x of it, as scripts/nersc/sweep_v3_a100.sbatch does for V3. Then:
#     python train/summarize_sweep_v3_a100.py --variant v1
# and train on all pairs with the chosen rate (scripts/nersc/final_v1_a100.sbatch).
#SBATCH -J c182_sweep_v1
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -t 12:00:00
#SBATCH -o nersc_sweep_v1_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/nersc/env.sh
LRS=(${LRS:-0.2 0.4 0.8 1.6})
[ -d data/processed/secpo_n2 ] || python data/make_data.py --n 2
mkdir -p outputs/nersc_logs
nvidia-smi --query-gpu=index,name,memory.total --format=csv
for g in 0 1 2 3; do
    lr=${LRS[$g]:-}
    [ -n "$lr" ] || continue
    CUDA_VISIBLE_DEVICES=$g python train/train_delims_v1_a100.py --lr "$lr" --holdout 500 \
        > "outputs/nersc_logs/sweep_v1_a100_lr${lr}_${SLURM_JOB_ID}.log" 2>&1 &
done
wait
python train/summarize_sweep_v3_a100.py --variant v1
