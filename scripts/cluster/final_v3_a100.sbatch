#!/bin/bash
# Final V3 (or V2 with KL=0) with SecPO's training settings on all 19,143 pairs (74 steps of 256), then its
# SecPO-protocol generation, on one GPU of a shared node. From the repo root, with the rate the sweep chose:
#     LR=4e-3 sbatch -A <your GPU account> scripts/cluster/final_v3_a100.sbatch
#     LR=... KL=0 sbatch -A <your GPU account> scripts/cluster/final_v3_a100.sbatch   # V2
# The final vectors are copied to checkpoints/v3a100/ (v2a100/ for KL=0), the checkpoint eval/vllm_protocol.py
# evaluates as the defense v3a100 (v2a100). Resubmitting skips the training once that file exists, and the
# generation resumes. Its SEP attacks wait for the SEP comparator of scripts/cluster/run_protocol.sbatch.
#SBATCH -J c182_final_a100
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -G 1
#SBATCH -t 24:00:00
#SBATCH -o slurm_final_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster/env.sh
: "${LR:?set LR to the learning rate chosen by the sweep}"
KL="${KL:-1}"
NAME=$([ "$KL" = "0" ] && echo v2a100 || echo v3a100)
DEST="checkpoints/$NAME"
[ -d data/processed/secpo_v2_all ] || python data/make_data_v2.py
if [ ! -f "$DEST/delims_v3_final.pt" ]; then
    OUT="outputs/${NAME}_final_lr${LR}_kl${KL}"
    python train/train_delims_v3_a100.py --lr "$LR" --kl_weight "$KL" --out "$OUT"
    LAST=$(ls "$OUT"/delims_v3_step*.pt | sed 's/.*step\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
    mkdir -p "$DEST"
    cp "$OUT/config.json" "$DEST/config.json"
    cp "$OUT/log.jsonl" "$DEST/log.jsonl"
    cp "$LAST" "$DEST/delims_v3_final.pt"
    echo "final vectors: $LAST -> $DEST/delims_v3_final.pt"
fi
python eval/vllm_protocol.py run "$NAME"
