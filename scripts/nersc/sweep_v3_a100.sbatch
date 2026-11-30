#!/bin/bash
# Learning-rate choice for V3 with SecPO's training settings (train/train_delims_v3_a100.py), from the repo root:
#     sbatch -A <your GPU account> scripts/nersc/sweep_v3_a100.sbatch
#     KL=0 sbatch -A <your GPU account> scripts/nersc/sweep_v3_a100.sbatch      # the same for V2
# One learning rate per GPU. Each run holds out the laptop runs' 500 validation pairs (--holdout 500, so 72
# steps of 256 instead of 74) and scores all of them after the last step. The batch is 16x the laptop's, so the
# rates span square-root (4e-3) to linear (1.6e-2) scaling of the laptop's 1e-3. Then:
#     python train/summarize_sweep_v3_a100.py
# and train on all pairs with the chosen rate (scripts/nersc/final_v3_a100.sbatch).
#SBATCH -J c182_sweep_a100
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -t 12:00:00
#SBATCH -o nersc_sweep_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/nersc/env.sh
KL="${KL:-1}"
LRS=(${LRS:-2e-3 4e-3 8e-3 1.6e-2})
[ -d data/processed/secpo_v2_all ] || python data/make_data_v2.py
mkdir -p outputs/nersc_logs
nvidia-smi --query-gpu=index,name,memory.total --format=csv
for g in 0 1 2 3; do
    lr=${LRS[$g]:-}
    [ -n "$lr" ] || continue
    CUDA_VISIBLE_DEVICES=$g python train/train_delims_v3_a100.py --lr "$lr" --kl_weight "$KL" --holdout 500 \
        > "outputs/nersc_logs/sweep_a100_kl${KL}_lr${lr}_${SLURM_JOB_ID}.log" 2>&1 &
done
wait
python train/summarize_sweep_v3_a100.py
