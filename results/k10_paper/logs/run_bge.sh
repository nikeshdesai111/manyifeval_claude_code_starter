#!/bin/bash
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
PYTHONPATH=src .venv/bin/python -m mife.k10paper.features bge > results/k10_paper/logs/bge.log 2>&1 && echo done > results/k10_paper/logs/bge.done
