#!/bin/bash
# Training and validation curves of scripts/nersc/step0_and_curves_bs16.sh (batch 16, 500 held-out pairs) for
# more seeds, one run per argument as gpu=variant:seed, variant v3, v2 or v1:
#     bash scripts/nersc/curves_seeds_bs16.sh 0=v3:43 1=v3:44 2=v2:43 3=v2:44
#     bash scripts/nersc/curves_seeds_bs16.sh 0=v1:43 1=v1:44
# Logs go to outputs/nersc_logs/train_<variant>bs16_ho500_s<seed>.log; nothing is evaluated afterwards.
cd "$(dirname "$0")/../.."
source scripts/nersc/env.sh
L=outputs/nersc_logs
mkdir -p "$L"
C="--batch 16 --max_steps -1 --holdout 500 --monitor_every 100 --save_every 100"
for arg in "$@"; do
  gpu=${arg%%=*}
  spec=${arg#*=}
  v=${spec%%:*}
  seed=${spec#*:}
  log=$L/train_${v}bs16_ho500_s$seed.log
  case $v in
    v3) CUDA_VISIBLE_DEVICES=$gpu python train/train_delims_v3_a100.py --lr 1e-3 --kl_weight 1.0 $C --seed $seed \
          --out "outputs/v3a100_{tag}_lr{lr}_bs{bs}_kl{kl}_ho{ho}_seed$seed" > $log 2>&1 & ;;
    v2) CUDA_VISIBLE_DEVICES=$gpu python train/train_delims_v3_a100.py --lr 1e-3 --kl_weight 0 $C --seed $seed \
          --out "outputs/v3a100_{tag}_lr{lr}_bs{bs}_kl{kl}_ho{ho}_seed$seed" > $log 2>&1 & ;;
    v1) CUDA_VISIBLE_DEVICES=$gpu python train/train_delims_v1_a100.py --lr 0.1 $C --seed $seed \
          --out "outputs/v1a100_n{n}_lr{lr}_bs{bs}_ho{ho}_seed$seed" > $log 2>&1 & ;;
    *) echo "unknown variant in $arg" >&2; exit 1 ;;
  esac
done
wait
echo "curves done $(date)"
