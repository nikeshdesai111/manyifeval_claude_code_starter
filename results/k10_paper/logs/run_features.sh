#!/bin/bash
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
export PYTHONPATH=src
.venv/bin/python -m mife.k10paper.features structure gemma2b,llama > results/k10_paper/logs/structure.log 2>&1
.venv/bin/python -m mife.k10paper.features hidden gemma2b > results/k10_paper/logs/hidden_gemma2b.log 2>&1
.venv/bin/python -m mife.k10paper.features hidden llama > results/k10_paper/logs/hidden_llama.log 2>&1
echo done > results/k10_paper/logs/features.done
