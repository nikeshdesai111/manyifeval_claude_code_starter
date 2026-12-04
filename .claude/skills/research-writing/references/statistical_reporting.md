# Writing statistics in prose

The catalogue of estimands, intervals and multiplicity families is in the figure skill
(`.claude/skills/scientific-figures/FIGURE_STATISTICS.md` §1–2); it is not repeated here. This file is about
how the text states them. When the code and either file disagree, the code is right and both files are updated.

## 1. Say it once, then refer to it

The paper needs one compact statistics paragraph (methods or evaluation protocol) that states:
- the independent unit (the pool; why: prompts in a pool share rules and tasks) and the number of pools per split;
- the default interval (paired percentile pool bootstrap, 95%, 10,000 draws) and the small-subgroup interval
  (delete-one-pool jackknife-t) — verify both against the spec before writing;
- what "paired" means (all predictors and quantities use the same resamples, so differences carry their own
  interval);
- the multiplicity policy (pre-specified results read pointwise as frozen, with the Holm/BH sensitivity stated;
  named families for per-type tables);
- the three status labels.
Later sentences then need only a short tag: "(95% interval 1.2 to 2.3; exploratory, replicated on training pools)".

## 2. Effect first, uncertainty with it, test only where designated

- Lead with the magnitude in interpretable units (pts, nats per outcome, share of noise-free error), then its
  interval. "Last minus middle is +a pts (95% interval b to c)" — not "a significant positive effect was found".
- p-values only for the tests designated in the specs (e.g. a sign-flip permutation test with Holm across models);
  report them with the correction. Never "p < 0.05" without the test.
- "Significant" means an interval or corrected test excluding the null; say which. Do not use it as an adjective of
  importance.
- A single interval that excludes zero is a finding at that level, not confirmation; an interval that includes zero
  is not evidence of absence.

## 3. The project's quantities, in words

Give the reader the intuition with the definition. Verify each wording against the code before use.
- **Noise-adjusted RMS change (pts):** the typical size of the true change in a rule's violation probability when
  one factor changes, regardless of direction, after removing the variation that five samples per prompt would
  produce by chance (and, for position, variation between orderings with the target in the same slot). Two
  consequences to state when relevant: it is unsigned (a factor that raises risk in some contexts and lowers it in
  others has a large RMS and a near-zero mean); with 22 pools, sizes of about 1–2 pts cannot be distinguished from
  zero.
- **Δ-MSE:** how much closer one predictor's forecast changes are to the observed changes than another's. Sampling
  noise in the observed changes adds the same expected amount to both errors, so it cancels in the difference;
  this is why no noise correction is needed for comparing predictors.
- **Noise-free share of error removed / R²_true:** shares whose denominators exclude binomial noise, so they can be
  compared across factors and subsets. Raw "% of MSE" shares cannot; never compare them across factors.
- **Encompassing coefficient β:** whether the probe's predicted change carries information about the observed
  change beyond the baseline's prediction and the cell controls; 0 = no added information, 1 = the full predicted
  shift. Keep its reading rule (from the spec) next to the number.
- **Independence check for all-followed:** the share of responses that follow every rule matches the product of
  per-rule risks; so the collapse of "all followed" with *k* is per-rule risks multiplying, not failures
  clustering. This is a measurement point worth one clear sentence (the same logic as a strict metric's
  geometric decay; Schaeffer et al. 2023).

## 4. "No effect", "the same", "flat"

- Use equivalence language only after an equivalence test with a stated margin: "within ±1 pt (90% interval inside
  the margin)".
- Otherwise: "not detected; the interval allows effects up to X".
- "Comparable magnitudes" when two quantities are not computed on the same contexts and weights must be labelled as
  descriptive, not tested.

## 5. Pre-specified, exploratory, descriptive

- Define the three labels once. Then make status visible wherever the claim's credibility depends on it: in the
  sentence (a short tag), in captions, and in an appendix registry.
- Exploratory results are reported plainly, not apologetically: what was chosen after unblinding, that the
  specification was hashed before the run, that it was replicated on the training pools, and (only as
  `PAPER_STATUS.md` allows) that a frozen confirmation exists for a sealed dataset. Never imply a confirmation
  result that does not exist yet.
- Keep the order: pre-specified results lead a topic; exploratory ones explain, locate or qualify them.
- Departures from a frozen specification (dropped comparisons, added models, changed grids) are disclosed with
  date and reason (`results/k10_paper/prespec/CHANGES.md`). Which ones the paper mentions in the main text is a user
  decision; omitting a pre-specified primary analysis without disclosure is not an option.

## 6. Reporting across three models

- Say which claims hold in all three models, which in some, and which differ in sign; differences between models are
  claims only if tested as paired differences.
- Triplets in the fixed model order, stated once per paragraph; consider a table when more than two triplets are
  needed in one paragraph.
- Do not average models into one number unless the average is the claim.

## 7. Precision and consistency

- Numbers come from saved tables, rounded once with a consistent rule (the same quantity has the same number of
  decimals everywhere). Do not truncate.
- Units on every number in the text (pts, nats, %), and "pts" for differences in rates.
- The same number in abstract, introduction, results, caption and table is identical. `scripts/draft_check.py
  numbers` lists every number with its line for this check.
