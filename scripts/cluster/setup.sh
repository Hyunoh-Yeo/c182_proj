#!/bin/bash
# One-time setup on the cluster, from the repo root on a login node:
#     bash scripts/cluster/setup.sh
# Makes a virtual environment in $SCRATCH with vLLM and the pinned libraries, and fetches defensivetokens.json.
# Hugging Face access: accept the licenses of meta-llama/Llama-3.1-8B-Instruct, meta-llama/Meta-Llama-3-8B-Instruct
# and Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO on the website, then `hf auth login` (or export HF_TOKEN) once.
set -euo pipefail
source scripts/cluster/env.sh --no-activate
python -m venv "$C182_VENV"
source "$C182_VENV/bin/activate"
pip install --upgrade pip
# vllm 0.34.0 pins torch 2.14.0 and accepts transformers 5.16.1 to 5.22; 5.21.0 is the repo's pin
pip install vllm==0.34.0 transformers==5.21.0 peft==0.21.0 accelerate==1.15.0 safetensors huggingface_hub datasets matplotlib
if [ ! -f defensivetokens.json ]; then
    curl -fLO https://raw.githubusercontent.com/Sizhe-Chen/DefensiveToken/main/defensivetokens.json
fi
python -c "import vllm, transformers, torch; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "Next, on a GPU node: python -c 'import torch; print(torch.cuda.is_available())' must print True."
