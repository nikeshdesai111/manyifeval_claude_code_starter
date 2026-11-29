#!/usr/bin/env bash
# Every 10 min: non-interactive ssh check to Betty (BatchMode; never prompts). When it succeeds, resume the gemma9b
# stager with the v2 fix, detached, and log to alerts.log. Exits after one resume.
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter || exit 1
D=pilots/high_k/data; A=$D/alerts.log; B=desai7@login.betty.parcc.upenn.edu
while true; do
  ssh -o BatchMode=yes -o ConnectTimeout=15 $B true </dev/null >/dev/null 2>&1 & P=$!
  ( sleep 25; kill $P 2>/dev/null ) >/dev/null 2>&1 & K=$!
  wait $P; rc=$?; kill $K 2>/dev/null
  if [ $rc -eq 0 ]; then
    echo "$(date '+%F %T') ssh to Betty works again; resuming gemma9b stager (v2)" >> $A
    bash pilots/high_k/code/k10fit/stage_fit_v2.sh gemma9b both 03:00:00 >> $D/k10fit_g9.log 2>&1
    exit 0
  fi
  sleep 600
done
