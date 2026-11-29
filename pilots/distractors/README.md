# Distractor-text pilot (2026-11-25/26): result FAIL on the pre-registered manipulation check

**Question.** Does irrelevant distractor text in the prompt raise rule violations, and does the probe's lead over the
text baseline (B2) grow, especially for format rules (title, bullets, placeholders, quotes)?

**Answer.** No usable test. The distractor did not reliably raise format-rule violations in either model, so under
`PRESPEC.md` (written before generation) the probe-versus-baseline comparison is uninformative and the pilot is a **Fail**.
By Nicky's decision (2026-11-26) no probe features were extracted and no heads were refit.

## What was run

- **Design** (`PRESPEC.md`): 10 S3 TRAIN groups (2 per CV fold: g08 g28 g40 g42 g09 g46 g34 g41 g12 g31), 1 task each,
  all 246 COA configurations, distractor at 0 / ~1k / ~4k tokens (filtered WikiText-103 prose between the task and the
  rules; the 1k passage is a prefix of the 4k one; level 0 is byte-identical to the frozen manifest). 7,380 prompts and
  73,800 completions per model. No TEST groups.
- **Generation** on Betty (vLLM, BF16, same decoding settings and settings hashes as the S3 expansion; per-sample seeds).
  Jobs 11248253 (smoke), 11248260 (Llama), 11248261 (Qwen): all tasks completed, 73,800 / 73,800 records per model,
  0 missing, 0 duplicates, 0 seed mismatches. Llama used home-staged weights (no HF token on Betty), Qwen node-local.
- **Verification** with the main run's official verifier (`mife.verifier.verify`, unchanged): 307,800 response x rule
  checks per model (`data/verification/<model>.parquet`).
- **Manipulation check**: paired group bootstrap over the 10 groups, 2,000 draws, seed 20261203
  (`code/analyze.py manip`, `tables/manipulation_check.csv`, `tables/criterion1_manipulation.csv`).

## Results

Raw violation rates (response x rule checks):

| | d0 | d1k | d4k |
|---|---:|---:|---:|
| Llama, format | 23.2% | 25.1% | 27.2% |
| Llama, other | 19.5% | 19.5% | 20.7% |
| Qwen, format | 7.9% | 5.8% | 6.2% |
| Qwen, other | 12.7% | 12.5% | 12.7% |

Change d4k - d0, percentage points [95% CI]:

| | Llama | Qwen |
|---|---|---|
| Format rules (criterion 1) | +3.96 [-2.80, +10.37] | -1.77 [-4.58, +0.35] |
| Other rules | +1.22 [-0.83, +3.59] | 0.00 [-2.67, +2.08] |
| number_placeholders (6 groups) | **+14.0 [+0.6, +27.2]** | -6.1 [-12.4, +0.6] (d1k: -8.0 [-12.6, -3.5]) |
| number_bullet_lists (9 groups) | -1.2 [-11.2, +8.8] | -0.3 [-2.3, +1.7] |
| title (6 groups) | ~0 (at ceiling) | ~0 (at ceiling) |
| quotation (1 group only) | +13.7 (no between-group CI) | 0 |

Responses hitting the 2,048-token limit rise with the distractor (Llama 0.1 / 1.2 / 3.6%, Qwen 0.8 / 3.2 / 5.2%); they
are kept and flagged.

## Reading

- Criterion 1 fails in both models: Llama's increase is not distinguishable from 0 across groups, and Qwen moves the
  wrong way (it follows the placeholder rule *better* with a distractor).
- The only clear effect is Llama on placeholders. Quotes rose for Llama, but only one pilot group has a quotes rule, so
  it carries no group-level evidence.
- Ten groups was the binding limit: format effects differ a lot by group and type, so a pooled 4-point rise is noise.
  A rerun would need many more groups (or a design targeting placeholders/quotes) and a distractor that actually stresses
  format following.

## Feature-extraction note (for any rerun)

The run-main MPS extractor (`output_attentions=True`, all layers kept) cannot run 4k-token prompts on the 64 GB Mac
(Llama swaps at ~78 s/prompt, Qwen runs out of MPS memory). `code/feature_bench.py --lean` hooks each attention module
and keeps only the final-token row; it is bit-identical to the original on 3 d0 + 3 d1k prompts per model (max abs diff
0.0) and needs ~7.5-9 s/prompt and ~44 GB at 4k (projected 6.4 h Llama, 7.7 h Qwen for this pilot).
`code/extract.py` (Llama, lean mode, resumable) is written but was not run.

## Files

`PRESPEC.md`; `code/` (build.py, generate.py, distractors.sbatch, stage.sh, verify.py, analyze.py, feature_bench.py,
extract.py); `data/inputs/`, `data/generations/<model>/`, `data/verification/`, `data/feature_bench/`; `tables/`.
Nothing outside `pilots/distractors/` was changed.
