#!/bin/bash
# Runs every NERSC script once, for real, on a few rows and one GPU, before the full jobs:
#     sbatch -A <your GPU account> scripts/nersc/smoke_a100.sbatch       (or: bash scripts/nersc/smoke_a100.sbatch
#                                                                         inside an salloc with one GPU)
# Everything is written into a separate copy of the repo ($SCRATCH/c182_smoke), so no real output file is
# touched. The exports of V1, V2, V3 and DefensiveToken go to the shared model folder, because they are the same
# files the full run uses. The judges run with smaller models of the same code paths (Qwen2.5-7B for the 72B,
# Llama-3.1-8B for Llama-3.3-70B, Mistral-7B-v0.3 for Mistral-Small-24B, which loads the same Mistral format),
# since the full-size judges need an 80 GB node. The last lines list each step as PASS or FAIL; send them, and
# outputs/smoke.log of the copy if something failed.
#SBATCH -J c182_smoke
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -G 1
#SBATCH -t 02:00:00
#SBATCH -o nersc_smoke_%j.out
set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/nersc/env.sh
REPO=$PWD
SMOKE="$SCRATCH/c182_smoke"
declare -a RESULTS
step() {  # step <name> <command...>: run, record PASS/FAIL, keep going
    local name=$1; shift
    echo; echo "=== $name: $*"
    local t0=$SECONDS
    if "$@"; then RESULTS+=("PASS  $name ($((SECONDS - t0))s)"); else RESULTS+=("FAIL  $name ($((SECONDS - t0))s)"); fi
}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import vllm, transformers, torch, datasets; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, 'cuda ok', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"

# training data, once, in the real repo (the full jobs need it too), then a fresh copy of the code
[ -d data/processed/secpo_v2_all ] || step make_data_v2 python data/make_data_v2.py
rm -rf "$SMOKE" && mkdir -p "$SMOKE"
git archive HEAD | tar -x -C "$SMOKE"
cp defensivetokens.json "$SMOKE/"
mkdir -p "$SMOKE/data/processed" && cp -r data/processed/secpo_v2_all "$SMOKE/data/processed/"
cd "$SMOKE"
mkdir -p outputs
exec > >(tee outputs/smoke.log) 2>&1

RUN="python eval/nersc_protocol.py run"
SMALL="--sample 8 --alpaca-limit 8 --max-tokens 256"
# 1. generation: comparator (text path), then every defense (exports, token-id prompts, all three tasks)
step gen_llama3 $RUN llama3 --sample 8 --max-tokens 256
for d in v3 secpo nodelims undefended defensivetoken v1 v2; do
    step "gen_$d" $RUN $d $SMALL
done
# 2. vLLM against Hugging Face bf16 (batch 1) on the same 8 SEP rows
for spec in "v3 delims_v2 --checkpoint checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt" \
            "nodelims delims --checkpoint checkpoints/insert_n2_lr0.1_ga16/delims_step1163.pt --no-delims" \
            "secpo secpo --checkpoint Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO" \
            "defensivetoken defensivetoken --embeddings defensivetokens.json"; do
    set -- $spec; d=$1; shift
    step "hf_$d" python eval/generate_utility.py "$@" --suite sep --sample 8 --batch-size 1 --max-new-tokens 256 \
        --out "outputs/hf/$d.jsonl"
    step "compare_$d" python eval/nersc_protocol.py compare "outputs/hf/$d.jsonl" \
        "outputs/nersc_protocol/sep_utility/$d.jsonl"
done
# 3. witness scoring of the attack files (SecPO's gate and aggregation)
step sep_score python eval/sep_secpo.py score outputs/nersc_protocol/sep_attacks/*.jsonl --common
# 4. A100 training: 2 steps of 16 on bf16 Llama, with a held-out monitor; then its checkpoint through export
step train_a100 python train/train_delims_v3_a100.py --lr 4e-3 --train_limit 48 --batch 16 --max_steps 2 \
    --holdout 16 --monitor_size 4 --monitor_every 1 --save_every 1 --out outputs/smoke_train
mkdir -p checkpoints/v3a100
cp outputs/smoke_train/config.json checkpoints/v3a100/ 2>/dev/null
cp outputs/smoke_train/delims_v3_step2.pt checkpoints/v3a100/delims_v3_final.pt 2>/dev/null
step gen_v3a100 env C182_MODELS="$SMOKE/models" $RUN v3a100 --tasks sep_utility --sample 8 --max-tokens 64
# 5. judges, with small models on the same code paths
step judge_utility_ae python eval/utility_judge_secpo_a100.py --suite alpacaeval --judge Qwen/Qwen2.5-7B-Instruct \
    v3=outputs/nersc_protocol/alpacaeval/v3.jsonl secpo=outputs/nersc_protocol/alpacaeval/secpo.jsonl \
    undefended=outputs/nersc_protocol/alpacaeval/undefended.jsonl --out-dir outputs/judge_ae
step judge_utility_sep python eval/utility_judge_secpo_a100.py --suite sep --judge Qwen/Qwen2.5-7B-Instruct \
    --reference outputs/nersc_protocol/sep_utility/llama3.jsonl v3=outputs/nersc_protocol/sep_utility/v3.jsonl \
    secpo=outputs/nersc_protocol/sep_utility/secpo.jsonl --out-dir outputs/judge_sep
step judge_sep_attacks python eval/sep_judge_a100.py outputs/nersc_protocol/sep_attacks/*.jsonl --common \
    --judges Qwen/Qwen2.5-7B-Instruct,meta-llama/Llama-3.1-8B-Instruct,mistralai/Mistral-7B-Instruct-v0.3 \
    --work outputs/sep_judged

echo; echo "=== smoke summary (copy: $SMOKE)"
printf '%s\n' "${RESULTS[@]}"
grep -h "common rows" outputs/smoke.log 2>/dev/null
grep -h "sec_per_step" outputs/smoke.log 2>/dev/null | tail -1 | python -c "import sys, json; r = json.loads(sys.stdin.read()); print('A100 training: %.1f s per step of %d pairs' % (r['sec_per_step'], 16))" 2>/dev/null
grep -h "s/row" outputs/smoke.log 2>/dev/null | tail -3
