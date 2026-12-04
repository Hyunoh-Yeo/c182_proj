#!/bin/bash
# V1 at batch 16 with seeds 43 and 44, as the seed-42 run of scripts/cluster/train_gen_bs16.sh, on one 4-GPU node:
#   GPUs 0 and 1: train seed 43 / 44 (1,195 steps, about 2.1 h), then generate all four tasks.
#   GPU 2: the untrained vectors of seeds 43 and 44 (one step at learning rate 0, as in
#          scripts/cluster/step0_and_curves_bs16.sh), then AlpacaFarm and utility generation; then GCG on the
#          defenses in GCG_AFTER_STEP0 (comma list, none by default) with scripts/cluster/gcg_run.sh.
# A run whose checkpoint already exists is not retrained, and generation resumes, so running this again after a
# time limit finishes what is left.
cd "$(dirname "$0")/../.."
source scripts/cluster/env.sh
L=outputs/logs
mkdir -p "$L"
C="--batch 16 --holdout 0 --seed"
seed_run() {  # gpu seed
  local gpu=$1 seed=$2 name=v1bs16s$2
  local dir=outputs/v1a100_n2_lr0.1_bs16_ho0_seed$seed
  if [ ! -f checkpoints/$name/delims_final.pt ]; then
    CUDA_VISIBLE_DEVICES=$gpu python train/train_delims_v1_a100.py --lr 0.1 --max_steps -1 --monitor_every 100 \
      --save_every 100 $C $seed --out "outputs/v1a100_n{n}_lr{lr}_bs{bs}_ho{ho}_seed$seed" \
      > $L/train_$name.log 2>&1 || return 1
    mkdir -p checkpoints/$name
    cp $dir/delims_step1195.pt checkpoints/$name/delims_final.pt && cp $dir/config.json $dir/log.jsonl checkpoints/$name/ \
      || return 1
  fi
  CUDA_VISIBLE_DEVICES=$gpu python eval/vllm_protocol.py run $name --tasks sep_utility,alpacaeval,alpacafarm,sep_attacks \
    >> $L/gen_$name.log 2>&1
}
step0_run() {  # gpu seed
  local gpu=$1 seed=$2 name=v1step0s$2
  local dir=outputs/v1a100_n2_lr0.0_bs16_ho0_step0_seed$seed
  if [ ! -f checkpoints/$name/delims_final.pt ]; then
    CUDA_VISIBLE_DEVICES=$gpu python train/train_delims_v1_a100.py --lr 0 --max_steps 1 --save_every 1 $C $seed \
      --out "outputs/v1a100_n{n}_lr{lr}_bs{bs}_ho{ho}_step0_seed$seed" > $L/train_$name.log 2>&1 || return 1
    mkdir -p checkpoints/$name
    cp $dir/delims_step1.pt checkpoints/$name/delims_final.pt && cp $dir/config.json $dir/log.jsonl checkpoints/$name/ \
      || return 1
  fi
  CUDA_VISIBLE_DEVICES=$gpu python eval/vllm_protocol.py run $name --tasks alpacafarm,sep_utility,alpacaeval \
    >> $L/gen_$name.log 2>&1
}
seed_run 0 43 &
seed_run 1 44 &
(
  step0_run 2 43
  step0_run 2 44
  [ -n "${GCG_AFTER_STEP0:-}" ] && bash scripts/cluster/gcg_run.sh "2=$GCG_AFTER_STEP0"
) &
wait
echo "v1 seeds done $(date)"
