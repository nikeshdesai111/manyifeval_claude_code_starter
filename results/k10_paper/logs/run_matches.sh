#!/bin/bash
cd /Users/nickydesai/Documents/manyifeval_claude_code_starter
PYTHONPATH=src .venv/bin/python -m mife.k10paper.ev.matches > results/k10_paper/logs/matches.log 2>&1
