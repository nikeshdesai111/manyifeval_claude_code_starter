#!/usr/bin/env bash
# Logs per-unit times of the Mac llama fits (data/llama_unit_times.log) and alerts if no unit finishes for 10 h, or
# if a finished unit of an H2 type other than the known slow one (type 9) took over 2 h (a second stall).
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter || exit 1
D=pilots/high_k/data; A=$D/alerts.log; W=$D/k10fit_workers.log; T=$D/llama_unit_times.log
seen=$(grep -c '"unit"' $W); alerted10=""
while true; do
  now=$(grep -c '"unit"' $W)
  if [ "$now" -gt "$seen" ]; then
    tail -n +1 $W | grep '"unit"' | tail -n $((now-seen)) | while read -r l; do
      echo "$(date '+%F %T') $l" >> $T
      s=$(echo "$l" | sed -E 's/.*"s": ([0-9.]+).*/\1/'); ty=$(echo "$l" | sed -E 's/.*"unit": \[[0-9]+, ([0-9]+)\].*/\1/')
      sp=$(echo "$l" | sed -E 's/.*"spec": "([^"]+)".*/\1/')
      if [ "$sp" = "H2" ] && [ "$ty" != "9" ] && awk -v s="$s" 'BEGIN{exit !(s>7200)}'; then
        echo "$(date '+%F %T') ALERT llama monitor: second slow H2 type $ty took ${s}s" >> $A
      fi
    done
    seen=$now; alerted10=""
  fi
  age=$(( $(date +%s) - $(stat -f %m $W) ))
  if [ $age -gt 36000 ] && [ -z "$alerted10" ]; then
    echo "$(date '+%F %T') ALERT llama monitor: no unit finished for $((age/3600)) h" >> $A; alerted10=1
  fi
  sleep 300
done
