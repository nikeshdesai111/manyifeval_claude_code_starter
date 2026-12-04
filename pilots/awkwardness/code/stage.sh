#!/usr/bin/env bash
# Run on the MAC from the repository root.
#   bash pilots/awkwardness/code/stage.sh push           # code + inputs (+ the K10 helpers they import) to Betty, sha256-checked
#   bash pilots/awkwardness/code/stage.sh fetch MODEL    # rule-free generations back to the Mac, md5-checked
set -euo pipefail
B="${BETTY:-desai7@login.betty.parcc.upenn.edu}"
# One Betty login (one Duo prompt) is reused for 60 min by every ssh/rsync call below (OpenSSH connection sharing).
SSHO="-o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%C -o ControlPersist=60m"
R="${BETTY_REPO:-mife/repo}"
D=pilots/awkwardness
case "${1:-push}" in
push)
  ssh $SSHO "$B" "mkdir -p $R/$D/code $R/$D/data/inputs $R/pilots/high_k/code $R/pilots/high_k/data/inputs $R/logs"
  rsync -a -e "ssh $SSHO" $D/PRESPEC_awkwardness.md $D/PRESPEC_awkwardness.sha256 "$B:$R/$D/"
  rsync -a -e "ssh $SSHO" $D/code/ "$B:$R/$D/code/"
  rsync -a -e "ssh $SSHO" $D/data/inputs/ "$B:$R/$D/data/inputs/"
  rsync -a -e "ssh $SSHO" pilots/high_k/code/generate.py pilots/high_k/code/models.yaml "$B:$R/pilots/high_k/code/"
  rsync -a -e "ssh $SSHO" pilots/high_k/data/inputs/build_summary.json "$B:$R/pilots/high_k/data/inputs/"
  (cd $D/data/inputs && shasum -a 256 *) > /tmp/awk_sha.txt
  ssh $SSHO "$B" "cd $R/$D/data/inputs && sha256sum -c -" < /tmp/awk_sha.txt
  ;;
fetch)
  M="${2:?model}"
  mkdir -p "$D/data/generations/$M"
  rsync -a -e "ssh $SSHO" "$B:$R/$D/data/generations/$M/" "$D/data/generations/$M/"
  ssh $SSHO "$B" "cd $R/$D/data/generations/$M && md5sum *" > "/tmp/awk_${M}_md5.txt"
  (cd "$D/data/generations/$M" && md5 -r * | awk '{print $1"  "$2}') | diff - "/tmp/awk_${M}_md5.txt" && echo "fetch $M: all files identical"
  ;;
*) echo "usage: $0 [push | fetch MODEL]"; exit 2 ;;
esac
