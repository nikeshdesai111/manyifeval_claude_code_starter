# Lessons from published figures (inspected as rendered, 2026-12-02)

Figures were opened from the arXiv HTML versions and judged at roughly print size. Each entry: what the figure does,
why it works or fails for its question, the transferable principle, and where it applies to our paper. These are
references for reasoning, not templates to copy.

## 1. Lost in the Middle (Liu et al., TACL 2024; arXiv 2307.03172)
- **Fig. 1 (hero).** One model, one context length: accuracy (y) by position of the relevant document (x, ordinal
  "1st … 20th"), with a dashed line at the model's *closed-book* accuracy.
  - Works: the reference line turns a U-shape into a striking claim (in the middle, the model does *worse than with no
    documents*). One series, one message, no legend lookup beyond two entries.
  - Principle: **a meaningful reference converts existence into magnitude.** Choose the reference that makes the
    effect interpretable (closed-book, chance, a random ordering, an oracle, the k = 1 rate).
  - For us: position and order-choice figures; e.g. a random-ordering line for N1, the k = 1 rate for increasing k.
- **Fig. 5.** Small multiples by context length (10/20/30 documents), shared y, six models as lines.
  - Works: the U-shape repeats across panels, so its generality is visible.
  - Fails: six similar colours (two models nearly overlap), no uncertainty, legend detached below.
  - Principle: **small multiples show generality; overlaid lines need few, distinguishable series.**

## 2. Do LLMs "know" internally when they follow instructions? (Heo et al., ICLR 2025; arXiv 2410.14516)
- **Fig. 1 (overview).** Three-stage story left to right: a concrete success/failure example → linear probe in
  representation space with a *train/test split grid* (tasks × instruction types, held-out block outlined) →
  representation-engineering intervention.
  - Works: the split grid shows exactly what generalisation is tested; the concrete example grounds the abstraction.
  - Fails: raster PNG, small text, decorative phone mock-ups.
  - Principle: **draw the evaluation split when generalisation is part of the claim.**
  - For us: the pool/task/test-train structure and what the probe is trained and tested on belongs in Fig. 1.

## 3. Quantifying LMs' Sensitivity to Spurious Features in Prompt Design (Sclar et al., ICLR 2024; arXiv 2310.11324)
- **Fig. 1.** A single 0–1 accuracy axis; each dot is one prompt format; boxes with the *actual format text* point to
  their dots; the spread between the worst and best format is shaded and its endpoints written (0.036, 0.804).
  - Works: manipulation and outcome are in the same picture; the reader sees both "what changed" and "how much it
    mattered" without reading the methods.
  - Principle: **hybrid design–data figures make a manipulation's consequence concrete.**
  - For us: arrangement/position effects (N3, card A): actual rule orderings placed on an outcome axis for one
    context, as an intuition panel beside the aggregate result.
- **Fig. 2.** Model-vs-model scatter of per-task spread (r and p printed, regression line).
  - Works: one point per task answers "do models share sensitivities?" at a glance.
  - Weak: a regression line where an identity line answers the question; no per-point uncertainty.
  - Principle: **for agreement between two conditions, scatter with the identity line.**
  - For us: per-type effects, Llama vs Gemma-9B; probe gains per type across models.

## 4. Inference-Time Intervention (Li et al., NeurIPS 2023; arXiv 2306.03341)
- **Fig. 2A.** Probe accuracy for every head in every layer, heads *sorted within each layer*; sequential colormap
  whose floor is near chance.
  - Works: sorting reveals where signal concentrates (middle layers) at the cost of head identity, stated in the
    caption; the colour floor anchors meaning.
  - Fails: crowded, overlapping layer tick labels.
  - Principle: **reordering is a legitimate, powerful encoding choice if disclosed; anchor colour scales at a meaningful value.**
  - For us: per-type and per-layer displays (sort types by effect within a model only if identity is not needed for
    cross-model comparison; otherwise keep the fixed type order).

## 5. Large Language Models Are Not Robust Multiple Choice Selectors (Zheng et al., ICLR 2024; arXiv 2309.03882)
- **Fig. 2.** Two vertically aligned panels sharing the model axis: top = Δ accuracy when the gold answer is moved to
  each option position (signed, zero line); bottom = recall per option ID (axis starting at chance, 25%).
  - Works: effect above, explanatory variable below; the reader reads the mechanism straight down.
  - Fails: no uncertainty; rotated model names.
  - Principle: **aligned stacked panels pair an effect with its explanation.**
  - For us: e.g. per-type position effect above, per-type base rate or probe gain below; "why do probes win" panels.

## 6. How Many Instructions Can LLMs Follow at Once? (IFScale, 2025; arXiv 2507.11538) — counter-example
- **Figs. 1, 3.** Accuracy and primacy ratio vs instruction density for many models.
  - Fails: no uncertainty although five runs exist, so noise spikes look like findings; seven pastel colours per
    panel; no reference line at ratio 1 (no primacy effect); colours re-assigned per panel; serif text too small.
  - Principle: **noisy per-point estimates need bands; keep colour identity fixed across panels; draw the null.**
  - For us: increasing-k curves (bands, test/train), any ratio (reference at 1).

## 7. Discovering Latent Knowledge (CCS; Burns et al., ICLR 2023; arXiv 2212.03827)
- **Fig. 1 (method).** Concrete example questions, the exact notation used in the text (x⁺, x⁻, φ, p_θ), the objective,
  and a result histogram, with plain-language under-braces for each stage; blue = "yes", orange = "no" throughout,
  including in the histogram.
  - Works: the diagram teaches the method in the paper's own symbols; colour meaning carries from method into result.
  - Principle: **method diagrams use the text's notation and introduce colour meanings the result figures reuse.**
  - For us: Fig. 1 should introduce B2 vs H2 (open vs filled) and the four contrasts with the same symbols the results use.

## 8. Adding Error Bars to Evals (Miller, 2024; arXiv 2411.00640) — no figures; statistical guidance
- Clustered questions need clustered standard errors; compare models with paired analyses; plan sample size.
- For us: pool-clustered intervals and paired differences are the correct inferential display; two separate CIs are
  not a comparison.

## Cross-cutting principles extracted
1. Reference lines that make magnitudes meaningful (1, 6, 8).
2. Show the comparison as its own object: paired differences, identity lines, aligned panels (3, 5, 8).
3. Concrete instances next to aggregates (2, 3, 7).
4. Small multiples for generality; few overlaid series (1, 6).
5. Disclosed reordering and anchored colour scales (4).
6. Stable identity of colours, symbols and notation from method to results (6, 7).
7. Uncertainty on every estimate, especially noisy sequences (6, 8).
