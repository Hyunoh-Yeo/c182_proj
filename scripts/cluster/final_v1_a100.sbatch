#!/bin/bash
# Final V1 with SecPO's training settings on all pairs (74 steps of 256), then its SecPO-protocol generation, on
# one GPU of a shared node. From the repo root, with the rate the sweep chose:
#     LR=0.4 sbatch -A <your GPU account> scripts/cluster/final_v1_a100.sbatch
# The final vectors are copied to checkpoints/v1a100/, the checkpoint eval/vllm_protocol.py evaluates as the
# defense v1a100. Resubmitting skips the training once that file exists, and the generation resumes. Its SEP
# attacks wait for the SEP comparator of scripts/cluster/run_protocol.sbatch.
#SBATCH -J c182_final_v1
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -G 1
#SBATCH -t 24:00:00
#SBATCH -o slurm_final_v1_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster/env.sh
: "${LR:?set LR to the learning rate chosen by the sweep}"
DEST="checkpoints/v1a100"
[ -d data/processed/secpo_n2 ] || python data/make_data.py --n 2
if [ ! -f "$DEST/delims_final.pt" ]; then
    OUT="outputs/v1a100_final_lr${LR}"
    python train/train_delims_v1_a100.py --lr "$LR" --out "$OUT"
    LAST=$(ls "$OUT"/delims_step*.pt | sed 's/.*step\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
    mkdir -p "$DEST"
    cp "$OUT/config.json" "$DEST/config.json"
    cp "$OUT/log.jsonl" "$DEST/log.jsonl"
    cp "$LAST" "$DEST/delims_final.pt"
    echo "final vectors: $LAST -> $DEST/delims_final.pt"
fi
python eval/vllm_protocol.py run v1a100
