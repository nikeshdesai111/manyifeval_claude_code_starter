#!/usr/bin/env bash
# Rule-free generation for the awkwardness analysis (pilots/awkwardness/PRESPEC_awkwardness.md). Run from ~/mife/repo
# on Betty. 4,320 records per model; one job per model. Weights: the K10 snapshot (HK_HF_CACHE, as for K10), or a
# per-job download to node-local disk if unset (needs huggingface-cli login).
#   sbatch --export=ALL pilots/awkwardness/code/awk.sbatch gemma2b
#   sbatch --export=ALL pilots/awkwardness/code/awk.sbatch llama
#   sbatch --export=ALL pilots/awkwardness/code/awk.sbatch gemma9b
# Smoke (50 records): sbatch --export=ALL,MAXREC=50 pilots/awkwardness/code/awk.sbatch gemma2b
# Resumable: resubmitting skips finished (task, sample) records.
#SBATCH --job-name=mife-awk
#SBATCH --account=zives-cis-academic-curri
#SBATCH --partition=dgx-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=28
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
M="${1:?usage: sbatch pilots/awkwardness/code/awk.sbatch gemma2b|llama|gemma9b}"
[[ "$M" == gemma2b || "$M" == llama || "$M" == gemma9b ]] || { echo "model must be gemma2b, llama or gemma9b"; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export MIFE_REPO="$(pwd)"
source scripts/betty/env.sh
mife_activate
if [[ -n "${HK_HF_CACHE:-}" ]]; then
  export HF_HUB_CACHE="$HK_HF_CACHE"
else
  LOCAL="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mife_awk_${SLURM_JOB_ID:-$$}"
  mkdir -p "$LOCAL/hub"; trap 'rm -rf "$LOCAL"' EXIT
  export HF_HUB_CACHE="$LOCAL/hub" HF_XET_CACHE="$LOCAL/xet" HF_HUB_DISABLE_XET=1
  for T in "${HF_HOME:+$HF_HOME/token}" "$HOME/mife/hf/token" "$HOME/.cache/huggingface/token"; do
    [[ -n "$T" && -s "$T" ]] && { export HF_TOKEN_PATH="$T"; break; }
  done
  [[ -n "${HF_TOKEN_PATH:-}" ]] || { echo "no HF token file on Betty (gated weights)"; exit 3; }
  python - "$M" <<'P'
import json, sys
from huggingface_hub import snapshot_download
s = json.load(open("pilots/high_k/data/inputs/build_summary.json"))["models"][sys.argv[1]]
print(snapshot_download(s["hf_id"], revision=s["revision"],
                        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "LICENSE*", "USE_POLICY.md"]), flush=True)
P
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p pilots/awkwardness/data/env logs
python -m mife.cli env-report "pilots/awkwardness/data/env/${M}_job${SLURM_JOB_ID:-local}.json"
python pilots/awkwardness/code/generate.py generate "$M" ${MAXREC:+--max-records "$MAXREC"}
python pilots/awkwardness/code/generate.py check "$M"
echo "DONE $M"
