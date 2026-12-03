#!/bin/bash
# Extra seeds (43, 44) for V2 and V3 at batch 16: train, copy the final checkpoint, generate SEP utility and AlpacaEval.
cd "$(dirname "$0")/../.."
source scripts/nersc/env.sh
L=outputs/nersc_logs
C="--lr 1e-3 --batch 16 --max_steps -1 --holdout 0 --monitor_every 100 --save_every 100"
run() {  # gpu kl variant seed
  local gpu=$1 kl=$2 seed=$4 name=$3bs16s$4
  local dir=outputs/v3a100_all_lr0.001_bs16_kl${kl}_ho0_seed$seed
  CUDA_VISIBLE_DEVICES=$gpu python train/train_delims_v3_a100.py $C --kl_weight $kl --seed $seed \
    --out "outputs/v3a100_{tag}_lr{lr}_bs{bs}_kl{kl}_ho{ho}_seed$seed" > $L/train_$name.log 2>&1 || return 1
  mkdir -p checkpoints/$name
  cp $dir/delims_v3_step1195.pt checkpoints/$name/delims_v3_final.pt && cp $dir/config.json $dir/log.jsonl checkpoints/$name/ || return 1
  CUDA_VISIBLE_DEVICES=$gpu python eval/nersc_protocol.py run $name --tasks sep_utility,alpacaeval > $L/gen_$name.log 2>&1
}
run 0 1.0 v3 43 &
run 1 1.0 v3 44 &
run 2 0.0 v2 43 &
run 3 0.0 v2 44 &
wait
echo "seeds done $(date)"
