# Writing style for the K10 paper

The target is the prose of a careful ML researcher: clear, direct, technically exact, restrained, and easy to read
on first pass. The examples below are written for this project; they illustrate a principle and are not text to
paste into the paper.

## 1. Paragraphs

- **One function per paragraph**, stated in its first sentence. A reader who reads only first sentences should get
  the section's argument. If the first sentence is "We next turn to…" or restates the heading, rewrite it as the
  paragraph's claim or question.
- **Order inside a results paragraph:** claim (with the key number) → evidence detail (interval, replication,
  heterogeneity) → interpretation (what it means, what it rules out) → link to the next question. Interpretation is
  not optional (SKILL principle 6).
- **Order inside a methods paragraph:** why this step is needed (the question or confound it addresses) → what is
  done, concretely, with an example if the construction is unfamiliar → what it guarantees → pointer to details.
- **No throat-clearing and no recap paragraphs.** Do not open sections with what the section will do unless the
  structure is genuinely non-obvious, and then in one clause. Do not end sections by summarising them.
- **Paragraph length** follows content. A long methods paragraph that defines one construction is fine; a long
  paragraph that makes three claims is three paragraphs.

## 2. Sentences (reader-expectation principles, after Gopen & Swan 1990)

| Principle | In practice |
|---|---|
| Subject near verb | Put qualifications after the main clause, not between subject and verb. |
| Old before new | Start with what the reader already has (the last sentence's term, a defined object); end with the new information. |
| Stress position | The end of a sentence is where emphasis falls; put the point there ("…moves its risk by about as much as moving the rule itself"). |
| Topic position | The first words tell the reader whose story the sentence is; keep that consistent across a paragraph. |
| Action in the verb | "We match prompts on…" not "Matching of prompts is performed on…". |
| Context before the new | Say why a quantity is needed before defining it; say what to look for before pointing to a figure. |
| One idea per sentence | Two claims or a claim plus its caveat may share a sentence; three may not. |

Also:
- Prefer the active voice with "we" for what the authors did; use the passive when the actor is irrelevant
  ("responses are scored by the official verifiers").
- Avoid stacked parentheticals. One parenthetical per sentence; move lists of three-model numbers to the end of the
  sentence or to a table.
- Use "this X", not bare "this", when the referent is a previous sentence ("This contrast…", "This result…").
- Number triplets follow one fixed model order (`references/project_science.md` §1) and say once per paragraph
  which order that is.

## 3. Words

- **Specific over general.** Name the metric (NLL per outcome, AUROC, Δ-MSE, pts), the unit, the comparison and the
  set. "Performance", "effect", "improves" and "robust" are placeholders until made specific.
- **One term per concept, everywhere** (`references/project_science.md` §1). Do not alternate "rule",
  "instruction" and "constraint", or "probe" and "predictor", for variety. Variation signals a different thing.
- **Define a term where it is first needed**, in plain words, then use it unchanged. Coined labels (e.g. for an
  analysis) only when they are reused at least three times and are self-explanatory.
- **No unexplained jargon or internal shorthand.** Project labels such as card names, block ids, spec file names,
  "S3", "K10", "C2 swaps", "Factor E", "N1–N4", "#5" are not paper vocabulary unless defined for the reader. Code
  identifiers (RCAP, `group_table`) never appear.
- **Delete intensifiers and evaluative adjectives** unless they carry a defined meaning: very, highly, extremely,
  remarkably, substantially, crucially, notably, clearly, strong, rich, novel, comprehensive, rigorous, robust
  (unless a robustness check is named). "Significant" only in the statistical sense, with the test named.
- **Spelling and number style:** one convention for the whole paper (British vs American is a user decision;
  `paper/PAPER_STATUS.md` records it once made). Numbers keep the precision of the source table rounded once, the
  same way everywhere.

## 4. Calibrating claim strength

Match the verb to the evidence. Over- and under-statement are both errors.

| Evidence | Appropriate wording | Not |
|---|---|---|
| Pre-specified test, interval excludes 0 in every model | "H2 has lower test NLL than B2 in all three models" (state the size) | "H2 dramatically outperforms", "suggests H2 may be better" |
| Exploratory, spec hashed before the run, replicated on training pools | "In an exploratory analysis replicated on the training pools, …" then state it plainly | stating it with the same framing as a pre-specified result; or burying it in hedges |
| Holds in some models, not others | name the models where it holds and where it does not | "generally", "largely", "tends to" |
| Interval includes 0 | "not detected (95% interval −a to +b)"; "equivalent within ±m" only after an equivalence test | "no effect", "unchanged", "the same" |
| Point estimates only, descriptive | "descriptively, …", give the estimate and its spread | causal or general language |
| A plausible explanation not tested | "One explanation is …; our data do not test it." | "because", "due to", "driven by" |
| Probe or baseline accuracy | "predicts", "carries information about", "adds predictive information beyond" | "knows", "understands", "decides", "plans", "represents its intention" |

Hedge once, where the uncertainty actually is, and then speak plainly. "May possibly suggest" is never right.

## 5. Generic AI-academic prose: recognise and remove

These patterns make a paper read as machine-written and waste the reader's attention. `scripts/draft_check.py`
flags many of them; reading catches the rest.

| Pattern | Example of the pattern | Fix |
|---|---|---|
| Universal opener | "Large language models have demonstrated remarkable capabilities across a wide range of tasks." | Open with the specific problem: what fails, for whom, and why it matters. |
| Significance by assertion | "This is a crucial and underexplored problem." | Show why it matters (a cost, a decision it enables) and let the reader judge. |
| Signposting with no content | "In this section, we delve into…", "Let us now turn to…", "It is worth noting that…" | Delete; start with the content. |
| Inflated verbs and nouns | leverage, harness, unlock, delve, underscore, showcase, pave the way, shed light on, a testament to, landscape, realm, tapestry, paradigm, holistic | Plain verbs: use, show, measure, find, estimate. |
| Triplets and balanced pairs for rhythm | "accurate, robust, and interpretable"; "not only X but also Y" | Keep only the members you can support. |
| Vague generality | "These findings have important implications for the community." | State one concrete implication or cut. |
| Restating as summary | "In summary, our results show…" after every subsection | Cut; the topic sentences already carry the argument. |
| Hedge stacking | "may potentially suggest a possible link" | One hedge where the uncertainty is. |
| Rhetorical questions as transitions | "But what drives this effect?" | State the question as the paragraph's aim, or just answer it. |
| Em-dash chains and colon reveals | "The answer is surprising: …" | Write the claim directly. |
| Empty contrast | "Unlike prior work, we take a principled approach." | Name the specific difference and why it matters. |
| List-ification | bullet lists for reasoning that needs connected prose | Prose for arguments; lists only for parallel items (contributions, criteria). |

Also avoid the opposite failure: prose so compressed that every sentence carries three numbers, two
parentheticals and an acronym. The earlier draft's results paragraphs lean this way. Move exact values to tables,
keep in the text the numbers the argument needs.

## 6. Notation and formalism

- Introduce a symbol only if it is used again, or if it removes ambiguity that words cannot. If the whole
  methodology can be followed with one equation, use one.
- Words and intuition first, then the symbol: "the probability that the model violates instruction i in prompt x,
  p_i(x)". Define every symbol in the sentence where it first appears.
- Keep the notation table in `references/project_science.md` §2 identical across text, figures and captions. When
  a new symbol is needed, add it there first.
- An equation earns its place when it defines an estimand a reader must compute or check (e.g. the noise
  correction, the encompassing regression). Pseudo-formalism (writing a procedure as math without adding
  precision) does not.
- Never introduce notation for an object used once; never reuse a symbol for two things.

## 7. Examples and intuition

- One concrete running example (a real prompt from the design, with its rules A, B, C …) can carry the whole
  methods section and the four contrasts. Introduce it once, early, and reuse it; do not invent a new example per
  paragraph.
- Use an example when the construction is combinatorial (subsets, orders, matched pairs) or when a quantity
  removes something (noise, between-ordering variance, shared task difficulty): show what would go wrong without it.
- Intuition before formal definition; formal definition before results that depend on it.
