# Scientific question → candidate representations

Start from the question, list the comparisons the reader must make, then consider the candidates. Each entry gives
what each representation makes easy, what it makes hard, and when to prefer it. These are starting points; combine or
invent when the question needs it.

## Q1. Does predictor A beat predictor B (per model, per metric)?
| Candidate | Easy | Hard | Prefer when |
|---|---|---|---|
| Forest/dot plot of the paired difference with CI and a zero line, one row per model (or per factor) | the inferential comparison, magnitude, uncertainty | the absolute level | the claim is the difference (our #1/#2/#5/#6) |
| Levels for A and B side by side (dumbbell: open B → filled H) | level and gain together | judging significance (overlapping CIs mislead) | the level matters (e.g. R²_true from 1% to 13%) and the paired test is reported elsewhere |
| Table | exact values, many metrics | pattern | many metrics × models, no visual pattern |
Avoid: grouped bars of levels with value labels on every bar.

## Q2. How does an effect change along an ordered variable (k, slot, step)?
| Candidate | Easy | Hard | Prefer when |
|---|---|---|---|
| Line with interval band, one panel per model | shape, trend, uncertainty | cross-model comparison | shapes differ between models |
| Overlaid lines (≤ 3 series) with bands | cross-model comparison | clutter if bands overlap | shapes are similar and the comparison is the point |
| Dots with CIs per step | discrete steps, uneven support | trend perception | few steps or very different n per step |
| Fitted shape summary (b, c with CIs) as an inset or annotation | the tested quantity | details | a pre-specified shape test exists (append trend) |

## Q3. Does an effect differ across many categories (rule types) and models?
| Candidate | Easy | Hard | Prefer when |
|---|---|---|---|
| Horizontal dot plot: types as rows, models dodged, CI bars, fill = BH-significant | per-type magnitude and uncertainty, long labels | cross-model correlation | default for per-type results |
| Small multiples, one panel per model, types in the fixed order | each model's profile | precise cross-model comparison | profiles differ strongly |
| Model-vs-model scatter, one point per type, identity line, CI crosses | agreement / disagreement between two models | more than two models at once | the question is "do models share this?" |
| Heatmap types × models (diverging, centre 0) | compact overview | uncertainty | appendix overview; mark significant cells |

## Q4. An effect and its explanation
| Candidate | Prefer when |
|---|---|
| Aligned stacked panels sharing the category axis (effect above, explanatory variable below) | the explanation is a per-category quantity (base rate, probe gain, attention) |
| Scatter: effect vs explanatory variable, one point per category | the relationship itself is the claim |
| Encompassing coefficients (β) as a dot plot with 0 and 1 references | the claim is "adds information beyond X" |

## Q5. A manipulation and its consequence (position, arrangement, companion, task)
| Candidate | Prefer when |
|---|---|
| Hybrid: the manipulated objects (actual rule orderings, companions) drawn on the outcome axis for one example context, beside the aggregate | introducing a factor; making the design intuitive |
| Distribution of outcome changes across contexts (strip/violin with the noise floor marked) | the size and spread of the effect matter |
| Matched-pair differences with CIs | the claim is a controlled contrast |

## Q6. Using a predictor (decision value)
| Candidate | Prefer when |
|---|---|
| Gain vs a random choice, with the oracle as an upper reference, per model | order choice (N1) |
| Share of the oracle gain captured | comparing predictors on a common scale |
| Gain curve (fraction of violations caught vs fraction checked) | selective checking |

## Q7. Agreement between test and train (replication)
| Candidate | Prefer when |
|---|---|
| Test estimate filled with CI, train open/dashed beside it | every exploratory figure whose claim needs replication |
| Test-vs-train scatter with identity line, one point per estimate | many estimates; the question is overall replication |

## Q8. Overall structure of results (many findings)
- One figure per claim. Use multi-panel figures only when panels answer parts of one question; share axes and identity.
- A compact results table plus one figure that shows the key pattern is often better than a dense figure.

## Representation checks (apply to every candidate)
- Is the compared quantity adjacent and on a common scale?
- Is the null/reference drawn?
- Is uncertainty shown for what the claim is about (mean vs spread)?
- Would sorting, normalising, or showing the difference instead of levels make the finding faster to read?
- Does any choice hide a qualifying exception?
