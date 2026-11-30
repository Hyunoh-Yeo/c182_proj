#!/bin/bash
# The whole SecPO-protocol generation on one 4-GPU Perlmutter node, from the repo root:
#     sbatch -A <your GPU account> scripts/nersc/run_protocol.sbatch
# Every step resumes, so if the wall clock runs out, submit the same command again.
# Each GPU runs its defenses one after another (eval/nersc_protocol.py run <defense>: AlpacaEval 805,
# SEP utility 9,160, SEP attacks 9,160 x 8). The comparison the paper rests on (V3, SecPO, no delimiters) starts
# first. GPU 3 makes the SEP comparator (llama3) first; the SEP attacks of every defense wait for it.
# Logs: nersc_<job id>.out, and outputs/nersc_logs/gpu<N>_<job id>.log per GPU.
#SBATCH -J c182_secpo
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -t 12:00:00
#SBATCH -o nersc_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/nersc/env.sh
mkdir -p outputs/nersc_logs
nvidia-smi --query-gpu=index,name,memory.total --format=csv

gpu() {
    local g=$1; shift
    (
        for d in "$@"; do
            CUDA_VISIBLE_DEVICES=$g python eval/nersc_protocol.py run "$d" ${C182_RUN_ARGS:-} \
                || echo "run $d failed on GPU $g"
        done
    ) > "outputs/nersc_logs/gpu${g}_${SLURM_JOB_ID}.log" 2>&1 &
}
gpu 0 v3 undefended
gpu 1 secpo v1
gpu 2 nodelims v2
gpu 3 llama3 defensivetoken
wait
# report failures and token-cap counts; grep finds nothing when there is nothing to report, which is not a failure
grep -h "failed on GPU\|reached .* new tokens" outputs/nersc_logs/gpu*_"${SLURM_JOB_ID}".log || true
