# Full-paper review (2026-12-03)

Review mode (`research-writing` `references/review_protocol.md`). Text reviewed: the working abstract
(`PAPER_STRATEGY.md` §8) and drafts of Sections 1–7 in `paper/drafts/`, read in order as one document
(≈ 5,200 words). Nothing was edited during the review. Severity: **Blocker** (false or unsupported claim),
**Major** (a reviewer would cite it; a newcomer cannot follow), **Minor**.

## Mechanical checks

- 46 citation keys, all in `paper/refs.bib`; no unresolved or TODO citations.
- Style check: no AI-prose, intensifier or hedge flags; remaining long-sentence flags are table/heading artefacts.
- Every number in Sections 3–7 is in a section claim ledger with its table.

## Blocker

**B1. "The gap is largest for the task" is not true in all three models.** It appears in the abstract, the
introduction (¶5), contribution 3, Section 5.4 ("the largest gap of the four factors") and the conclusion. On the
measure the paper uses (gain in noise-free variance explained, H2 over B2, same type, cell and predicted risk), the
gains are, for position / adding / companion / task:

| Model | position | adding | companion | task |
|---|---|---|---|---|
| Llama | +12.9 | +8.6 | +6.4 | **+18.5** |
| Gemma-2B | **+11.2** | +4.4 | +6.9 | +10.5 |
| Gemma-9B | +12.1 | +10.2 | +8.3 | **+18.0** |

On noise-free error removed the order also flips for Gemma-2B (position 19.3% vs task 10.8%). What *is* true in all
three models: **position and task are the two factors with the largest gains, and in both the text baseline explains
almost nothing** (position 0.3–1.4%, task 2.0–7.5%). Section 6 already says this correctly.

*Fix (needs your decision, since it touches your abstract):* replace "the gap is largest for the task" with a
sentence true in all models, e.g. "The gap is largest for position and task, the two factors whose effects the text
reveals least: among instructions of the same type and predicted risk, the text baseline explains 0.3–1.4% and
2–8% of the noise-free variation, the probe 12–14% and 15–26%." Keep the task as the showcase because it is the
largest factor and the only one whose structure (instruction-specific) is analysed in depth, not because its gap is
largest. Then align the introduction, contribution 3, Section 5.4 and the conclusion.

## Major

**M1. Abstract headline numbers are exploratory but unlabelled.** The task figures (2–8% vs 15–26%) come from an
exploratory analysis; the abstract presents them next to pre-specified results with no distinction. Reviewers who
read the pre-specification will notice. *Fix:* "in exploratory analyses replicated on training data" once in the
abstract, or lead the abstract's change result with the pre-specified Δ-MSE finding (already there: "better
predicts ... under all four") and introduce the task numbers as "In exploratory analyses, ...".

**M2. "Contrast cell" is used but never defined** (Sections 4.4, 5.3). A newcomer cannot tell what is held fixed in
the R²_true control. *Fix:* in 4.4, "among pairs with the same instruction type, $k$ and slots (or appended step),
and the same predicted risk".

**M3. Status of the cost per added instruction is missing** (5.3: "1.8, 2.4 and 1.4 points"). It comes from the
exploratory position-balanced measure. *Fix:* add "(exploratory, position-balanced measure; Appendix E)".

**M4. Length is likely over 9 pages.** ≈ 4,950 words of main text plus six exhibits and two methods tables. At
≈ 700–750 words per NeurIPS page that is ≈ 6.7–7.1 pages of text plus ≈ 2.3 pages of exhibits, so ≈ 9.0–9.4 pages.
This needs a compile to confirm. *First cuts, in order:* trim §4.2's repeated claim-boundary sentence (stated also in
§1 and §6); shorten "Where the gain is modest" (5.3) to one sentence; shorten related work ¶2's list of
pre-generation studies; move the methods predictor table into Figure 1 if the design figure can carry it.

**M5. Reviewer concern not addressed anywhere: a self-report baseline.** A reviewer may ask why the model is not
simply asked whether it will follow each instruction (verbalised confidence is cited in Section 2). This is out of
scope for new experiments now; one clause in Limitations ("we do not compare with asking the model itself") would
pre-empt it. *Your call.*

## Minor

- m1. **Table numbering.** Table 2 (predictor levels) is referenced in 5.2 before Table 1 (factor sizes) in 5.3;
  LaTeX numbers by placement, so swap the labels (predictor levels = Table 1).
- m2. **Plain-text citation** in §4.2 "(conditional probing; Hewitt et al., 2021)" → `\citep{hewitt2021conditional}`.
- m3. **5.1 logic.** "Like any all-correct metric, the all-followed rate decays as a product of component risks"
  holds only under independence, which the previous sentence establishes. *Fix:* "Because failures are nearly
  independent, the all-followed rate behaves like any all-correct metric: it decays as the product of the
  per-instruction risks."
- m4. **5.2 parenthetical.** "Structure alone (instruction type, $k$, slot and the companion types)": the structure
  block (4.1) does not contain the instruction type, which enters through the per-type heads. *Fix:* "Structure
  alone (the per-type heads with $k$, slot and companion types)".
- m5. **"Detectably"** (5.3 type counts) is undefined. *Fix:* "detectably (jackknife-t interval above zero after
  Benjamini–Hochberg across types and models)" once.
- m6. **"Noise-free variation"** appears in the abstract and introduction before it is defined. Acceptable in an
  abstract; in the introduction add "(after removing sampling noise)".
- m7. **"Constraint"** appears 9 times, all describing other papers' benchmarks in Section 2. Acceptable (their
  terminology); keep "instruction" for our own setting, as now.
- m8. **§3.1 motivation sentence** ("the decisions a forecast could support ... are made before sampling") repeats
  the introduction's motivation; could be cut to save space.

## Newcomer read (summary)

The argument is followable in order: failure → why before generation → open question → design → results →
interpretation. The two places a newcomer stops are the undefined "contrast cell" (M2) and the density of §3.2's
chain and order construction, which depends on Figure 1 being clear. The double-centring explanation in 5.4 works
in words.

## Reviewer read (NeurIPS 2026 criteria; scores 1–4)

| Criterion | Score | What would raise it most |
|---|---|---|
| Quality | 3 | Fix B1; label exploratory headline numbers (M1). |
| Clarity | 3 | Define the R²_true control (M2); confirm the page budget (M4). |
| Significance | 2–3 | A sentence in the discussion on what the controlled setting enables (present in the conclusion) is fine; significance is limited mostly by the frozen-encoder baseline and three ≤ 9B models, which the limitations state. |
| Originality | 3 | Novelty is framed as the setting and evidence, not a component; keep it that way. |

Strengths a reviewer would credit: pre-specification with a frozen test set; pool-level inference; matched text
baselines with shared heads; the replace-and-add comparisons; honest reporting of the H1 Gemma-2B failures, the
weak-pair result and the awkwardness intervals.

## Proposed order of fixes

1. B1 (decide the wording; I then align all five places).
2. M1–M3 and m1–m6 (mechanical; I can apply them in one pass).
3. Assemble the LaTeX and compile to measure the length (M4), then cut.
4. M5 if you want it.

## Applied 2026-12-03 (Nicky: "Yes, and apply fixes")

| Finding | Outcome |
|---|---|
| B1 task gap | Fixed in all places: abstract and §2 answer and contribution 3 (`PAPER_STRATEGY.md`), introduction ¶5 and contribution 3, §5.3 ("the task's gap is similar or larger ... position and task show the largest gains in every model"), §5.4 ("with position, one of the two largest gaps"), conclusion. Position numbers (0.3–1.4% vs 12–14%) added where the claim is quantified. |
| M1 exploratory label in abstract | Fixed: "In exploratory analyses replicated on training data, ...". Abstract now ≈ 259 words. |
| M2 "contrast cell" | Defined in §4.4 ($k$ and the slots involved, or the appended step); §5.3 now refers to "the control of Section 4.4". |
| M3 cost per added instruction | Labelled "(exploratory, position-balanced measure; Appendix E)". |
| M4 length | First cut applied (removed the repeated claim-boundary sentence in §4.2). Compile still needed to measure. |
| M5 self-report baseline | Not applied (your call). |
| m1 table numbering | Predictor levels = Table 1, factor sizes = Table 2, in the drafts, outline and figure plan. |
| m2 citation | `\citep{hewitt2021conditional}` in §4.2. |
| m3 §5.1 logic | Now conditioned on near-independence. |
| m4 structure parenthetical | "the per-type heads with $k$, slot and the companion types". |
| m5 "detectably" | Defined once in §5.3. |
| m6 "noise-free" in the introduction | "after removing sampling noise" added. |
| m7, m8 | Left as is (m8 is a length cut held for after the compile). |

Re-check after fixes: 46 citation keys, all in `refs.bib`; no style flags beyond the deliberate "cause" sentence and
table/heading artefacts; no remaining instance of "largest for the task", "largest gap of the four factors",
"contrast cell and predicted risk" or plain-text citations.

## Length cuts applied 2026-12-03 (Nicky: "Apply cut plan")

Compiled length went from ≈ 10.6 to 9.0 pages of main text:
- Figures: failure figure to panels A–B (5.5 × 2.2 in placeholder); paired Figure 3 at 5.5 × 2.5 in (placeholder);
  Table 2 (factor sizes) removed, values kept in 5.3 prose.
- Methods: predictor table folded into a sentence; 3.1 motivation repeat cut; 3.2 subsets/orders, 4.1, 4.4 and 4.5
  tightened.
- Text: related work 550 → ≈ 440 words (Marks & Tegmark and Sclar et al. no longer cited in the text; still in
  refs.bib); 5.2 second paragraph shortened (within-type levels, macro and recalibrated values now in Appendix D);
  "where the gain is modest" reduced to the companion result; 5.4 opening and closing sentences tightened (the
  difficulty caveat now appears only in Limitations); introduction ¶3–¶4 and contributions tightened; discussion
  ¶1–¶2 and conclusion shortened.
No claim or number was changed; content moved to the appendix or a repeat was removed. Checks after the cuts: 44
citation keys, all in refs.bib; no style flags beyond table/heading artefacts and enumeration sentences.
