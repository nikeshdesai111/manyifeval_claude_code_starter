---
name: pilot-working-rules
description: Nicky's standing rules for exploratory pilots in the ManyIFEval repo (folder, framing, cluster)
metadata:
  type: feedback
  modified: 2026-11-25T20:00:30.870Z
---

- Put all exploration in its own folder, pilots/<topic>/ inside the repo; never modify existing files, results or code.
- Don't frame findings as Llama vs Qwen. Analyse within each model and look for a signal consistent across both.
- Ask Nicky before using the Betty cluster.
- The device VM has no pyarrow and only 3 GB RAM; stage files to the cloud container to run analyses (per-file stage limit 400 MB, so downcast big .npy to float16 first).

**Why:** stated by Nicky on 2026-11-25 (project chat / other threads).
**How to apply:** every new pilot thread.
- HF access (updated 2026-11-26): Betty now has a valid token at ~/mife/hf/token with gated access to Gemma-2-2B/9B and Llama-3.1-8B (high_k jobs download weights per node). Older note (2026-11-25): Betty had no HF token; its ~/mife/hf/hub holds only bge-m3 and Llama-3.1-8B. The Mac's HF login is refused for meta-llama/Llama-3.2-1B-Instruct (403). Open models (Qwen) download on the node. Betty ~/mife was at 41 GB of a ~50 GB quota.
