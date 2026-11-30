#!/usr/bin/env bash
# Difficulty main build, variant (a) (docs/amendment_main_build_2026-11-29.md): K10's runner, backend and decoding
# (generate.py / features.py with --inputs-dir/--outputs-dir), one array task per chunk (32 chunks per model; TRAIN
# chunks first). Gemma stops at <end_of_turn> (build_summary.json extra_stop_token_ids). From ~/mife/repo on Betty:
#   sbatch --export=ALL --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b      (Gemma: per-job download)
#   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
#   (features: replace gen by feat)
# Smoke: sbatch --export=ALL,HK_HF_CACHE=<dir>,MAXREC=200 --array=0 ... gen gemma2b
# Writes only data/difficulty/main/betty/. Resumable: resubmit a chunk (check squeue first).
# TEST all-subsets expansion (45 chunks, all TEST): add DM_INPUTS/DM_OUT, e.g.
#   sbatch --export=ALL,DM_INPUTS=data/difficulty/main/inputs_testexp,DM_OUT=data/difficulty/main/betty_testexp \
#     --array=0-44%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
# Defaults are unchanged, so the main-build commands above behave exactly as before.
#SBATCH --job-name=mife-diffmain
#SBATCH --account=zives-cis-academic-curri
#SBATCH --partition=dgx-b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=28
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
MODE="${1:?usage: sbatch --array=0-31 difficulty_main.sbatch gen|feat gemma2b|llama|gemma9b}"
M="${2:?model}"
[[ "$MODE" == gen || "$MODE" == feat ]] || { echo "mode must be gen or feat"; exit 2; }
[[ "$M" == gemma2b || "$M" == llama || "$M" == gemma9b ]] || { echo "model must be gemma2b, llama or gemma9b"; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export MIFE_REPO="$(pwd)"
source scripts/betty/env.sh
mife_activate
D=pilots/difficulty_main/code
IN="${DM_INPUTS:-data/difficulty/main/inputs}"
OUT="${DM_OUT:-data/difficulty/main/betty}"
[[ -f "$IN/build_summary.json" ]] || { echo "missing $IN/build_summary.json"; exit 3; }
if [[ -n "${HK_HF_CACHE:-}" ]]; then
  export HF_HUB_CACHE="$HK_HF_CACHE"        # llama: ~/mife/hf/hub (same revision as K10)
else
  # Gemma (as in the difficulty pilots): download the pinned snapshot to node-local disk, wiped at job end
  LOCAL="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mife_diffmain_${SLURM_JOB_ID:-$$}"
  mkdir -p "$LOCAL/hub"; trap 'rm -rf "$LOCAL"' EXIT
  export HF_HUB_CACHE="$LOCAL/hub" HF_XET_CACHE="$LOCAL/xet" HF_HUB_DISABLE_XET=1
  for T in "${HF_HOME:+$HF_HOME/token}" "$HOME/mife/hf/token" "$HOME/.cache/huggingface/token"; do
    [[ -n "$T" && -s "$T" ]] && { export HF_TOKEN_PATH="$T"; break; }
  done
  [[ -n "${HF_TOKEN_PATH:-}" ]] || { echo "no HF token file on Betty (gated weights)"; exit 3; }
  python - "$M" "$IN" <<'P'
import json, sys
from huggingface_hub import snapshot_download
s = json.load(open(f"{sys.argv[2]}/build_summary.json"))["models"][sys.argv[1]]
print(snapshot_download(s["hf_id"], revision=s["revision"],
                        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "LICENSE*", "USE_POLICY.md"]), flush=True)
P
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HK_MAX_GB="${HK_MAX_GB:-1.5}"
C="${SLURM_ARRAY_TASK_ID:?submit as an array}"
mkdir -p "$OUT/env" logs
python $D/generate.py weights "$M" --inputs-dir "$IN"
echo "mode=$MODE model=$M chunk=$C job=${SLURM_ARRAY_JOB_ID}/${C} host=$(hostname)"
python -m mife.cli env-report "$OUT/env/${MODE}_${M}_c${C}_job${SLURM_ARRAY_JOB_ID}.json"
if [[ "$MODE" == gen ]]; then
  python $D/generate.py generate "$M" --chunk "$C" --inputs-dir "$IN" --outputs-dir "$OUT" ${MAXREC:+--max-records "$MAXREC"}
else
  (cd $D && python features.py run "$M" --chunk "$C" --inputs-dir "$MIFE_REPO/$IN" --outputs-dir "$MIFE_REPO/$OUT" ${MAXREC:+--max-prompts "$MAXREC"})
fi
echo "DONE $MODE $M chunk $C"
