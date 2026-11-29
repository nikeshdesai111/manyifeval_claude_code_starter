#!/usr/bin/env bash
# Run on the MAC from the repository root.
#   bash pilots/distractors/code/stage.sh push           # code + inputs to Betty ~/mife/repo/pilots/distractors, sha256-checked
#   bash pilots/distractors/code/stage.sh fetch llama|qwen   # generations back to the Mac, md5-checked
set -euo pipefail
B="${BETTY:-desai7@login.betty.parcc.upenn.edu}"
R="${BETTY_REPO:-mife/repo}"
D=pilots/distractors
case "${1:-push}" in
push)
  ssh "$B" "mkdir -p $R/$D/code $R/$D/data/inputs $R/logs"
  rsync -a $D/PRESPEC.md "$B:$R/$D/"
  rsync -a $D/code/ "$B:$R/$D/code/"
  rsync -a $D/data/inputs/ "$B:$R/$D/data/inputs/"
  (cd $D/data/inputs && shasum -a 256 *) > /tmp/distract_sha.txt
  ssh "$B" "cd $R/$D/data/inputs && sha256sum -c -" < /tmp/distract_sha.txt
  ;;
fetch)
  M="${2:?model}"
  mkdir -p "$D/data/generations/$M"
  rsync -a "$B:$R/$D/data/generations/$M/" "$D/data/generations/$M/"
  ssh "$B" "cd $R/$D/data/generations/$M && md5sum *" > "/tmp/distract_${M}_md5.txt"
  (cd "$D/data/generations/$M" && md5 -r * | awk '{print $1"  "$2}') | diff - "/tmp/distract_${M}_md5.txt" && echo "fetch $M: all files identical"
  ;;
*) echo "usage: $0 [push | fetch llama|qwen]"; exit 2 ;;
esac
