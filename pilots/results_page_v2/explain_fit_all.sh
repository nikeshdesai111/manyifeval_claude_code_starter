#!/bin/bash
# TRAIN out-of-fold refits for PRESPEC_explain_gain (DRAFT). One model at a time, one MPS job at a time.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=src MIFE_V2_HESS=mps OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p results/k10_paper/explain/logs
for m in gemma2b llama gemma9b; do
  .venv/bin/python pilots/results_page_v2/explain_fit.py "$m" >> "results/k10_paper/explain/logs/fit_${m}.log" 2>&1 || echo "FAILED $m" >> results/k10_paper/explain/logs/fit_all.status
done
echo "done $(date)" >> results/k10_paper/explain/logs/fit_all.status
