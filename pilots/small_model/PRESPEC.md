# Small-model pilot: pre-specification (written 2026-11-25, before any generation)

**Question.** Does a ~1B-parameter generator fail more often, and does the probe's lead over the text baseline get
larger than it is for the same-family 8B generator on the same prompts?

**Status.** Exploratory pilot, approved by Nicky on 2026-11-25 (generation on Betty). Nothing in `data/`, `results/`,
`src/`, `configs/` or other pilots is changed: every input and output lives in `pilots/small_model/`. Generation only
for now; feature extraction, labels and probes come later. No existing TEST label or TEST feature is read by
generation. The pilot TEST groups are scored only after the TRAIN-side analysis below is written up and Nicky says go.

## Generators

| Key | Model | Compared with (same family) |
|---|---|---|
| `llama1b` | `meta-llama/Llama-3.2-1B-Instruct` | Llama-3.1-8B-Instruct (`llama`) |
| `qwen1b` | `Qwen/Qwen3-1.7B`, `enable_thinking=False` | Qwen3-8B (`qwen`) |

Two small models are run so that a "stronger signal" can be checked for consistency across both families, never
framed as Llama versus Qwen. Qwen3 has no 1B model; 1.7B is its closest. Decoding settings copy the same-family 8B
generator exactly (`code/models.yaml`). Llama-3.2's chat template stamps today's date, so `date_string` is pinned to
`26 Jul 2024`, the date Llama-3.1's template renders. Revisions are resolved once at build time and recorded in
`data/inputs/build_summary.json`; Betty has no HF token, so Llama-3.2-1B weights are copied from the Mac and checksummed.

## Design (fixed before generation)

- **Groups.** 20 of the 50 S3 TRAIN groups, 4 from each of the 5 CV folds in `results/cv_s3/folds.json`, and 10 of
  the 22 S3 TEST groups, the first seeded draw whose pools cover all 15 instruction types. Seed 20261126 (`code/build.py`).
- **Prompts.** All 3 tasks of each group and all 246 ordered rule configurations (k = 1..5, all COA orderings), so the
  COA k × position design is intact. Prompts are the frozen manifest prompts, byte-identical. 30 × 3 × 246 =
  22,140 prompts per model (14,760 TRAIN, 7,380 TEST).
- **Generation.** vLLM, BF16, no quantization, per-sample seeds, 20 completions per prompt as in run main,
  max 2,048 new tokens. Run name `pilot_small_model_20261125`. 442,800 completions per model.

## Analysis (fixed before generation)

All metrics within each model family. Each small model is compared only with its own family's 8B generator.

- **Labels.** Official ManyIFEval verifier on every included rule. No outcome-based exclusions; responses that hit the
  token limit are kept and flagged.
- **Features.** One pre-generation forward pass per prompt on the original backend (HF eager, BF16, Apple MPS): final
  token hidden states for every layer and attention to each rule span, as in run main.
- **Heads.** V2 recipe (`configs/v2_recipe.yaml`), with its layer and hyperparameter selection rerun by 5-fold GroupKFold
  over the 20 pilot TRAIN groups (the S3 folds restricted to the pilot groups, 4 per fold). The 8B comparison heads are
  refit the same way on the same 20 groups from the frozen 8B features, so training size and prompts match exactly.
  Primary probe: H2. Baseline: B2 (S + P + R, frozen BGE-M3). Also reported: RCAP and B1.
- **Primary metric.** The probe gap = H2 AUROC − B2 AUROC over response × rule outcomes, and the matching NLL gap
  (B2 NLL − H2 NLL). Compared quantity: Δgap = gap(small) − gap(8B), on identical prompts.
- **Uncertainty.** Group bootstrap (2,000 draws, seed 20261203), paired across the two generators because they share
  prompts. On TRAIN the gap is the out-of-fold CV gap; on TEST it is heads refit on all 20 pilot TRAIN groups and
  scored on the 10 pilot TEST groups.

## Pass criterion (fixed before generation)

For each family separately:

1. **Manipulation check.** The small model's rule violation rate exceeds the 8B rate on the same pilot TRAIN prompts
   (paired 95% CI above 0).
2. **Stronger signal.** On the pilot TEST groups, Δgap in AUROC has a 95% CI above 0, the NLL Δgap points the same
   way, and the out-of-fold TRAIN Δgap has the same sign.

**Pass** if both families meet 1 and 2. **Partial** if exactly one does. **Fail** otherwise. If 1 fails in a family,
2 is reported as uninformative for it.

**Known confound.** A small model with a higher violation rate also changes the label base rate, and AUROC gaps can move
with it. As context (not part of the criterion), the gap is also reported per instruction type and within base-rate
matched strata (types whose violation rate differs by under 10 points between the two generators). With 10 TEST
groups, the CI half-width on Δgap is expected around 0.03 to 0.05 (a rough guess), so this can detect a clearly larger
lead, not a small one.
