#!/usr/bin/env bash
# Run on the MAC from the repository root.
#   bash pilots/small_model/code/stage.sh push                  # code + inputs to Betty, sha256-checked
#   bash pilots/small_model/code/stage.sh push-weights llama1b  # pinned snapshot from the Mac HF cache to Betty $PROJ/hf/hub
#   bash pilots/small_model/code/stage.sh fetch llama1b|qwen1b  # generations back to the Mac, md5-checked
set -euo pipefail
B="${BETTY:-desai7@login.betty.parcc.upenn.edu}"
R="${BETTY_REPO:-mife/repo}"
D=pilots/small_model
case "${1:-push}" in
push)
  ssh "$B" "mkdir -p $R/$D/code $R/$D/data/inputs $R/logs"
  rsync -a $D/PRESPEC.md "$B:$R/$D/"
  rsync -a $D/code/ "$B:$R/$D/code/"
  rsync -a $D/data/inputs/ "$B:$R/$D/data/inputs/"
  (cd $D/data/inputs && shasum -a 256 *) > /tmp/small_sha.txt
  ssh "$B" "cd $R/$D/data/inputs && sha256sum -c -" < /tmp/small_sha.txt
  ;;
push-weights)
  M="${2:?model}"
  read -r HFID REV < <(python3 -c "import json;s=json.load(open('$D/data/inputs/build_summary.json'))['models']['$M'];print(s['hf_id'],s['revision'])")
  python3 -c "from huggingface_hub import snapshot_download as s; print(s('$HFID', revision='$REV', allow_patterns=['*.json','*.safetensors','tokenizer*','LICENSE*','USE_POLICY.md']))"
  C="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
  P="models--${HFID//\//--}"
  ssh "$B" "mkdir -p mife/hf/hub/$P/snapshots"
  rsync -aL "$C/$P/snapshots/$REV" "$B:mife/hf/hub/$P/snapshots/"
  ssh "$B" "mkdir -p mife/hf/hub/$P/refs && echo -n $REV > mife/hf/hub/$P/refs/main"
  (cd "$C/$P/snapshots/$REV" && shasum -a 256 *.safetensors) > /tmp/small_w.txt
  ssh "$B" "cd mife/hf/hub/$P/snapshots/$REV && sha256sum -c -" < /tmp/small_w.txt
  ;;
fetch)
  M="${2:?model}"
  mkdir -p "$D/data/generations/$M"
  rsync -a "$B:$R/$D/data/generations/$M/" "$D/data/generations/$M/"
  ssh "$B" "cd $R/$D/data/generations/$M && md5sum *" > "/tmp/small_${M}_md5.txt"
  (cd "$D/data/generations/$M" && md5 -r * | awk '{print $1"  "$2}') | diff - "/tmp/small_${M}_md5.txt" && echo "fetch $M: all files identical"
  ;;
*) echo "usage: $0 [push | push-weights MODEL | fetch MODEL]"; exit 2 ;;
esac
