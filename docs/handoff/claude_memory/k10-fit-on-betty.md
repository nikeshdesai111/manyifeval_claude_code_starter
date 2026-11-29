---
name: k10-fit-on-betty
description: 2026-11-27 K10 probe head fits (results/k10_paper) moved from Mac to Betty; plan, sizes, constraints
metadata:
  type: project
---
Nicky approved 2026-11-27 19:14 UTC moving the K10 head fits and hyperparameter search to Betty (the "Build the 10-rule
main dataset" thread owns this; the paper thread stopped its Mac fits and keeps TEST verify and BGE on the Mac).
Nicky also approved unsealing K10 TEST (paper thread, 16:24 UTC); TEST prespec results/k10_paper/prespec/K10_TEST_PRESPEC.md
sha256 a42cbbd9...; TEST scoring stays on the Mac after cv.freeze.
- Code: src/mife/k10paper/ (cv.py, extra.py, run_cv.py, recipe_k10.yaml); order cv.run(m,1) -> extra.run(m,1) -> cv.freeze(m).
  ridge = damped Newton, float32 Gram (MPS/CPU; adding cuda is a small change) plus float64 scipy Cholesky.
- The Mac estimate was ~90 h gemma2b and ~200 h llama (20.7 s/fit), too slow for Dec 7. gemma9b is not in the k10paper code yet.
- Inputs (TRAIN): gemma2b 18 GB, llama 39 GB (A1R 11 GB), shared 1.4 GB. Betty home only has ~9 GB free, so the Mac
  pushes bundles of 8 GB or less (split by type if needed), fits, pulls back and deletes.
- Betty env ~/mife/envs/mife lacked scipy. CPU partitions genoa-std-mem/genoa-lrg-mem; GPU dgx-b200.
UPDATE 21:15 UTC: Betty smoke OK (B200 matches Mac 1.2e-9) but no faster per fit (2.9 s vs Mac CPU 1.95 s); upload 4.7 MB/s makes Betty slower overall. Fits now run on the MAC (CPU Hessian, 2 workers): gemma2b ~9 h, llama ~1 day. Betty stager (stage_fit.sh, unitfit, cuda branch) kept unused.
2026-11-28 00:55 UTC: Llama/gemma2b fit on Mac (local_fit.py PID 84965); gemma9b fits on Betty via stage_fit.sh (PID 22734, whole-spec packs <=8 GB, home limit 46 GB). Deleted Betty vLLM torch_compile_cache (5.2 GB); home 35.8 GB. ~/mife/hf holds weights (keep).
02:30 UTC 11/28: Betty arrays resubmitted smaller (CPU 8 cpu/45 min, 11306564; GPU 11306563); stager PID 42760. Mac fallback g9_mac_fallback.sh (PID 38750) runs gemma9b on Mac after llama, stopping Betty first.
**Why:** deadline Dec 7. **How to apply:** recipe/grids/folds/prespec unchanged; see [[high-k-pilot]].
13:34 UTC 11/28: gemma2b frozen 08:55 UTC; F3 48/48. gemma9b H2 (36 settings) timed out at 45 min -> stager restarted PID 47551 with 3 h limit (`stage_fit.sh gemma9b both 03:00:00`), arrays GPU 11320016 / CPU 11320017. Wide specs need the 3 h limit. Clear stale .lock files in units dir before restarting.
Betty login (11/28): Kerberos + Duo. In Terminal (outside conda): `/usr/bin/kinit desai7@UPENN.EDU` then `/usr/bin/ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o GSSAPIAuthentication=yes -o GSSAPIDelegateCredentials=yes desai7@login.betty.parcc.upenn.edu` (approve Duo). Plain ssh gives "Permission denied (publickey,gssapi-with-mic)" without GSSAPI. 21:52 UTC: stager v2 PID 88459 resumed gemma9b at B1+H1 (10/~14 specs done).
11/29 08:38 UTC: gemma9b frozen (results/k10_paper/v2/models/gemma9b/obj1/HASHES.json); Betty jobs done, packs cleaned, home 36.4 GB. Only llama left on Mac (ETA Sun 14-17 ET); then TEST scoring on Mac.
11/29 19:08 UTC: K10 TEST scored for all 3 (results/k10_paper/test/tables; summary /mnt/project-files/high_k/K10_TEST_RESULTS.md). Probes beat embeddings everywhere; A2 over H2 small; Eval2 H2>B2.
