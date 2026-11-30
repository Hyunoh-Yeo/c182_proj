# Sourced by the other scripts in this folder. Override any variable by exporting it first.
module load python 2>/dev/null || true
export C182_VENV="${C182_VENV:-$SCRATCH/c182_venv}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"                       # model downloads (home quota is small)
export C182_MODELS="${C182_MODELS:-$SCRATCH/c182_vllm_models}"  # exported V1, V2, V3, DefensiveToken (16 GB each)
# caches that default to the home folder (40 GiB quota): pip, vLLM and anything else under ~/.cache, triton
# kernels, torch compile
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH/.cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$XDG_CACHE_HOME/pip}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$XDG_CACHE_HOME/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$XDG_CACHE_HOME/torchinductor}"
# flashinfer (vLLM's sampling kernels) builds and locks its JIT cache under $FLASHINFER_WORKSPACE_BASE/.cache, by
# default the home folder, whose file system does not support flock (OSError: [Errno 524] in the first smoke
# test). The node's own /tmp does; the kernels are rebuilt once per job, which takes about a minute.
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${TMPDIR:-/tmp}/$USER-flashinfer}"
mkdir -p "$HF_HOME" "$C182_MODELS" "$XDG_CACHE_HOME" "$FLASHINFER_WORKSPACE_BASE"
if [ "${1:-}" != "--no-activate" ]; then
    source "$C182_VENV/bin/activate"
fi
