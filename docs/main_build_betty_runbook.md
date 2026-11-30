# Difficulty main build: Betty runbook (2026-11-30)

Inputs: data/difficulty/main/inputs (frozen; sha256 in results/difficulty/main_build/inputs_sha256.txt; check.json all_pass).
480,000 prompts x 5 responses = 2.4M records per model; 32 chunks per model (75,000 records each; chunks 0-19 TRAIN,
20-31 TEST); K10 runner/decoding; Gemma stops at <end_of_turn>.

1. Mac (after `kinit desai7@UPENN.EDU` + one Duo ssh login opening the ControlMaster):
   bash pilots/high_k/code/difficulty_main_stage.sh push
2. Betty space: `ssh betty 'quota -s; du -sh ~/mife/repo/data ~/mife/repo/pilots/high_k/data'`. Generation output is
   about 1-2 GB per model; the space guard waits above data/difficulty/main/betty/env/max_gb (default HK_MAX_GB 1.5):
   `echo 8 > ~/mife/repo/data/difficulty/main/betty/env/max_gb` if the quota allows, else fetch between waves.
3. Smoke (one chunk, 200 records), from ~/mife/repo:
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub,MAXREC=200 --array=0 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
4. Full generation (needs Nicky's direct approval in the thread):
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
   (K10 submitted models one after another with --dependency=afterany:<previous job>; all three at once is also fine
   if the fair-share allows 24 tasks.)
5. Features (K10 features.py; ~80 KB per prompt per model, ~38 GB per model): only after generation, and only with
   fetch-and-clear between chunks, because Betty home is 50 GB:
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%4 pilots/difficulty_main/code/difficulty_main.sbatch feat gemma2b
6. Fetch: bash pilots/high_k/code/difficulty_main_stage.sh fetch (sha256-checked). Timed-out chunks: resubmit that
   array index (ledgers resume).
