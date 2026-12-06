# Writing principles for an ACL paper

Sentence-level craft, hedging and the catalogue of generic AI prose are in
`.claude/skills/research-writing/WRITING_STYLE.md`; section-by-section jobs are in
`research-writing/references/sections.md`. Read both. This file adds what is specific to this workflow: writing
from someone else's plan, for an ACL audience, in eight two-column pages.

## 1. The reader

An NLP researcher who reviews for ACL: knows transformers, prompting, probing and standard evaluation practice;
does not know this benchmark's details, this project's terms, or why the question is hard. They read the title,
abstract, first figure and contribution statement, skim the tables, and only then decide how carefully to read.
Reviewers have several papers and are not required to open the appendix.

Consequences:
- The first page must state the question, the approach and the main finding with a number.
- Every term the project invented is either replaced by a plain description or defined once in the sentence
  where it first matters, with an example.
- A reader who skips to Section 4 should be able to follow it with at most one backward glance.

## 2. The paper is an argument

Before drafting, write the argument as a chain: *claim, because evidence, which rules out alternative, so next
claim*. Each section and each exhibit is a link. Test: delete a paragraph; if the chain is intact, the paragraph
goes to the appendix or out.

- Organize results by the question each answers, not by the order the experiments were run or by dataset.
- Open each results subsection with the question and close it with what is now established. A subsection
  heading can be the finding itself.
- Say why a result matters for the argument in the sentence after the number.
- Give the alternative explanations a reader would raise, and the evidence against each, where the claim is
  made. An objection answered in place reads as rigour; the same objection found by a reviewer reads as a gap.
- Results that qualify the story are part of the argument. State them plainly; they make the rest credible.

## 3. Intuition before formalism

For every idea that needs notation or a multi-step design:

1. **Concrete case first.** One real example from the data, shown as the model sees it. If the design is a
   contrast, show the two prompts side by side with the difference marked.
2. **What question the design answers, in a sentence without symbols.**
3. **Then the definition**, with the minimum notation, each symbol tied back to the example.
4. **Then what the number means**: what value would indicate what, and what the reference points are.

Formal detail a reader does not need to follow the argument (estimator derivations, full model specifications,
exhaustive conditions) goes to an appendix with an explicit pointer. Detail a reviewer needs to judge soundness
stays in the main text even if it is dry: what was held fixed, what was varied, the unit of analysis, how
uncertainty was computed, how anything tuned was tuned.

Draft the hardest idea two ways (example-led, definition-led, or figure-led) and keep the one a newcomer follows
fastest.

## 4. Working from the author's plan

- The plan's claims, their order of importance and their interpretation are fixed inputs. Read the plan for
  intent, not only content: what does the author want a reader to walk away believing?
- Improve the telling: a sharper opening, a better running example, a clearer contrast, a tighter contribution
  statement, a term that explains itself. Keep the author's own phrases where they are precise and vivid.
- Where the plan's wording claims more than the ledger supports, draft the supported wording and flag it.
- Where the plan's order makes a reader wait for something they need, reorder inside the section and note it;
  propose larger moves at Gate B.
- Do not introduce a claim, a framing device, a metaphor that carries meaning, or a piece of related work the
  plan does not contain without marking it as a proposal.
- Match the author's register in existing text they wrote. The paper should read as one voice, and it is theirs.

## 5. Prose standard

Plain, specific, human. The reference point is a careful researcher explaining the work to a colleague in an
adjacent subfield.

- Say the thing. Subject, verb, object; the actor named; active voice unless the actor is irrelevant.
- One idea per paragraph, stated in its first sentence. The first sentences of a section, read alone, should
  give its argument.
- Specific over general: the number, the example, the named baseline, not "significantly better" or "various
  settings".
- Define, then use the same word every time. Synonyms for technical terms read as new concepts.
- Hedge once, where the uncertainty is. Do not hedge what the evidence supports; do not assert what it does not.
- Cut: announcements of what a section will do, summaries of what it just did, sentences that restate a table,
  transitions that carry no logic, and the closing sentence that repeats the paragraph.
- No promotional vocabulary (novel, comprehensive, extensive, crucial, robust as praise, remarkable, shed light,
  pave the way, delve, leverage, landscape), no "to the best of our knowledge" without a search to back it, no
  rhetorical questions as section openers unless the question is the research question.
- No patterns that mark machine-drafted text: balanced triplets by reflex, "not only X but also Y", colon
  reveals, every paragraph ending on a moral, uniform sentence length, bulleted prose where an argument is needed.
- Contribution lists: two to four items, each a finding or an artifact with its evidence, not an activity
  ("we conduct extensive experiments" is not a contribution).

Run `research-writing/scripts/draft_check.py all` on every draft; read each flag in context. Then read the PDF
aloud in your head at reading speed. Where you would skim, the reader will too.

## 6. Eight pages

Space is the main design constraint. Decide the allocation before writing (stage 3) and hold to it.

Typical allocation for an analysis paper, as a starting point only: introduction 1 to 1.25 pages including the
first figure; related work 0.5 to 0.75; setup and method 1.5 to 2; results 3 to 3.5; discussion and conclusion
0.5. Limitations and ethics are outside the count.

Ways to save space that cost nothing:
- Merge figures that share an axis into panels; replace a figure that shows four numbers with a sentence.
- Move full grids to the appendix and keep the slice that carries the claim, with the pointer.
- State a robustness result in one sentence with its number and an appendix reference.
- Fold "background" into the place it is needed.
- Tighten related work to the papers the reader needs in order to see the gap and the difference; position
  each in a clause, grouped by what they establish.
- Remove a paragraph's last line when it is a widow of a few words by tightening the paragraph, not the spacing.

Ways that are not allowed or not wise: changing spacing, margins or font sizes; shrinking figure text below
readability; moving related work or key method detail to the appendix; putting results in Limitations; cutting
the caveat instead of the repetition.

When the draft is over length, cut in this order: repetition, announcements, secondary results (to the
appendix with a pointer), detail a reader does not need to judge soundness, examples beyond the first. If that is
not enough, the paper has too many claims for the format; raise it with the author.

## 7. Section notes specific to ACL

- **Title**: says what was found or studied in the verbs the evidence supports. Title case. Plain Unicode works
  as metadata.
- **Abstract** (at most 200 words): problem in a sentence, what was done, the main findings with numbers and
  their scope, the most important qualification, what follows. No citations needed, no undefined terms.
- **Introduction**: the specific phenomenon first, then why existing work leaves the question open (as a
  question, not as others' failure), then the approach and findings. Figure 1 on page one, readable alone.
- **Related work**: in the main text. Its job is to let the reader place the contribution. Describe the closest
  papers accurately and say exactly how this work differs; a reviewer who wrote one of them will check.
- **Method / setup**: what was manipulated, what was held fixed, what was measured, how uncertainty was
  computed. State the motivation for the choice of models and data relative to the claim's scope (issue M4).
- **Results**: question, exhibit, number with interval, meaning, qualification.
- **Discussion / conclusion**: what is now known, what it changes, what remains open. No new results.
- **Limitations**: specific, tied to claims (see `responsible_nlp_and_ai_use.md` §2).
- **Appendix**: organized so a reviewer chasing one pointer finds it; each appendix opens by saying which
  main-text claim it supports.
