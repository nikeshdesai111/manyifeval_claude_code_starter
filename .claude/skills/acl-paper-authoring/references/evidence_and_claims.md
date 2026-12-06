# Evidence and claims

The paper may say exactly what the experiments show, at the strength they show it. This file fixes the vocabulary
for that and the mechanics that keep it true.

## 1. Three kinds of evidence, three kinds of claim

| Evidence | What was done | What may be claimed | Verbs that fit | Verbs that do not |
|---|---|---|---|---|
| **Predictive** | A quantity (text features, a probe on hidden states) predicts an outcome on held-out data | The outcome is predictable from that quantity, by this much, beyond these baselines | predicts, is decodable from, carries information about, improves the forecast by | knows, uses, decides, plans, represents (as a claim about the computation), because |
| **Explanatory** | A measured factor accounts for variation in the outcome (variance shares, covariates that absorb an effect, a pattern consistent with one account and not another) | The variation is associated with, or accounted for by, that factor in this design; this account fits and that one does not | is associated with, accounts for X% of, is consistent with, is not explained by | causes, drives, is the mechanism, is due to (unless the factor was manipulated) |
| **Causal** | The factor was manipulated by the experimenter with everything else held fixed or randomized (a rule moved to another position, a rule added, an activation patched) | Changing the factor changes the outcome by this much, in this population of items | changing X raises/lowers Y, the effect of X on Y | Any claim about a factor that was not the one manipulated, or outside the sampled conditions |

Rules:
- State the kind once where the result is introduced, in plain words ("we move the same rule to each slot and
  hold the rest of the prompt fixed"), so the reader can see why the verb is licensed.
- A causal claim about *behaviour* from a prompt manipulation is not a causal claim about *mechanism*. An
  intervention on inputs shows the model's outputs depend on the input property; it does not show how.
- A probe result is predictive. Incremental value over a text-only baseline is still predictive: it shows
  information the baseline lacks, not that the model consults it.
- An explanation that was found after seeing the data is a hypothesis until it survives a test it could have
  failed. Say which it is.
- Scope is part of the claim: these models, these rule types, this benchmark, this decoding setting, this range
  of k. Generalizing words ("LLMs", "instruction following") need either the breadth to back them or a
  qualifier. Reviewers are told to look for exactly this (issue R2).
- Absence of evidence: "we find no difference" needs an interval that excludes differences that would matter, or
  an equivalence test; otherwise write "we cannot distinguish".

## 2. Status of an analysis

| Status | Meaning | How it is written |
|---|---|---|
| **Pre-specified, held-out** | Defined in a frozen specification before the held-out data were read | Reported as specified. Any deviation stated where the result is reported, with the reason |
| **Pre-specified, not yet unblinded** | Specified, data sealed | Not reported. Never described as if known |
| **Exploratory, replicated** | Found on training or development data, then confirmed on data not used to find it | Both stated: where it was found, where it replicated |
| **Exploratory** | Chosen after seeing the data it is reported on | Labelled exploratory at the claim and in the caption; no confirmatory language; multiplicity acknowledged |
| **Descriptive** | A summary with no inferential claim | Reported as description |
| **Post hoc change to a specified analysis** | A baseline, metric or grouping adopted after results were seen | Stated as post hoc, with the original result also reported |

Rules:
- The frozen specification is the reference. Read it; do not rely on a summary of it. If the plan's description
  of an analysis differs from the specification, that is a Gate A finding.
- A pre-specified analysis that failed, or was dropped, is reported (main text or appendix) with what happened.
  Omitting it is selective reporting under the ACL ethics policy.
- Results that cut against the paper's story are reported at the same resolution as results that support it.
  Place them where the claim they qualify is made, not three sections later.
- Training-set and held-out results are never mixed in one number, one curve or one sentence without labels.
- The project's test-set discipline (`CLAUDE.md`) applies to writing: nothing is read from sealed groups to
  improve a sentence, a figure or a choice of example.

## 3. Statistics in the text

Follow `research-writing/references/statistical_reporting.md` and `scientific-figures/FIGURE_STATISTICS.md`. The
minimum for every reported estimate: the estimand in words; the point estimate with its unit; an interval with
its type, level and resampling unit; n at the level that was resampled; whether it is paired; the multiplicity
family and correction where several tests are read together; the status from §2. "Significant" is never used
without a test and a correction in reach of the reader. Effect sizes are given in units a reader can judge
(percentage points, share of variance) and against a reference (chance, a baseline, the noise ceiling).

## 4. The claim ledger

`CLAIM_LEDGER.csv` in the workspace holds every claim and number in the paper. Columns:

| Column | Content |
|---|---|
| `id` | stable identifier, e.g. `C07` |
| `macro` | LaTeX macro name for a number (letters only), empty for non-numeric claims |
| `claim` | the claim in one sentence, as it will be worded |
| `value` | the number as it will print (e.g. `12.4`), empty for non-numeric claims |
| `unit` | `pp`, `%`, `AUROC`, ... |
| `source_file` | repository path to the saved table |
| `row_filter` | `column=value;column=value` selecting exactly one row |
| `column` | the column holding the value |
| `scale` | multiplier applied to the source before rounding (e.g. `100` for a proportion shown as a percentage); default 1 |
| `evidence_type` | `predictive`, `explanatory`, `causal`, `descriptive` |
| `status` | `prespecified_heldout`, `exploratory_replicated`, `exploratory`, `descriptive`, `post_hoc` |
| `scope` | models, data and conditions the claim covers |
| `verified` | date and by whom the source was opened and matched |
| `where_used` | sections, captions |
| `note` | caveats, deviations, competing results |

`scripts/make_numbers.py` opens each `source_file`, selects the row, applies `scale`, rounds to the number of
decimals in `value`, and fails if they differ. On success it writes `numbers.tex` with one macro per row. The
manuscript uses the macros, so a number in the PDF cannot drift from its table. `scripts/check_tex.py` lists
numbers typed directly into the prose so that each can be moved to the ledger or justified (years, section
numbers and counts defined by the design are fine).

A claim the ledger cannot source is not written. It becomes a `\todo{}` and an author decision.

## 5. When the plan and the evidence disagree

1. Check the source again, then the specification, then whether a newer table exists. Most disagreements are
   stale numbers.
2. If the disagreement is real, write the supported version in the draft, keep the plan's wording in
   `AUTHOR_DECISIONS.md` next to it, and state what evidence would license the stronger version.
3. Never resolve it by choosing the more favourable table, a different subset, or a vaguer sentence.
4. If the weaker claim changes the paper's argument, stop at the next gate; that is the author's call.
