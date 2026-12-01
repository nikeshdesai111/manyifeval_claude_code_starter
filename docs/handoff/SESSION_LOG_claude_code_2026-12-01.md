# Session log: Claude Code on the Mac (difficulty-dataset)

## 2026-12-01, request 1: read the handoff and help with section 4a
- Fast-forwarded the local branch to bd12a4c (handoff doc only). A plain `git pull` follows `claude/project-thread-sg1u0u` and would not have brought it in.
- Checked locally, metadata only (no responses read): worklist and tokenized sha256 match `build_summary.json` for all three models; 16 chunks x 75,000 records each; TRAIN chunks 0-9, TEST chunks 10-15; Gemma extra stop token 107; `--time` and `env/max_gb` behave as the handoff says.
- Nothing was run on Betty; section 4a commands were handed to Nicky.

## 2026-12-01, request 2: "You have access to terminal, you can do it all. Please go ahead" (4a on Betty)
- Preflight passed: quota 37.93 of 50 GB used (12.07 GB free); all 13 input files and the 3 code files match the Mac sha256; no mife-diffmain jobs queued; smoke shards present in betty_steps.
- Set `betty_steps/env/max_gb` to 8 and submitted `gen`, array 0-15%8, `--time=02:00:00`: gemma2b 11457527, llama 11457528, gemma9b 11457529.
- Other project's jobs (mife-awk 11442117-19) left untouched. Nothing deleted, fetched or read.
- After submission all three arrays were pending with no start estimate.

## 2026-12-01, request 3: "Yes, push log"
- Committed and pushed this log only; other untracked files left as they were.
