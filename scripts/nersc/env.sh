# Sourced by the other scripts in this folder. Override any variable by exporting it first.
module load python 2>/dev/null || true
export C182_VENV="${C182_VENV:-$SCRATCH/c182_venv}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"                       # model downloads (home quota is small)
export C182_MODELS="${C182_MODELS:-$SCRATCH/c182_vllm_models}"  # exported V1, V2, V3, DefensiveToken (16 GB each)
mkdir -p "$HF_HOME" "$C182_MODELS"
if [ "${1:-}" != "--no-activate" ]; then
    source "$C182_VENV/bin/activate"
fi
