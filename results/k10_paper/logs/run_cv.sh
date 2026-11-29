#!/bin/bash
# usage: run_cv.sh <model>; waits for that model's hidden-state cache
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
m=$1
while [ ! -f data/k10_paper/$m/A1R.npy ]; do sleep 60; done
MIFE_V2_HESS=${HESS:-mps} PYTHONPATH=src .venv/bin/python -m mife.k10paper.run_cv $m > results/k10_paper/logs/cv_$m.log 2>&1 && echo done > results/k10_paper/logs/cv_$m.done
