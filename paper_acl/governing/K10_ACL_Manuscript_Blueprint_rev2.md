# K10 ACL manuscript — editorial and visual blueprint

**Revision 2 · 6 December 2026 · Figure 2 shows the original predictors first (author's instruction)**

> **Revision 3 (author, 6 Dec 2026, predictor pairs).** The paper progressively strengthens the conventional baseline. Part I starts from the original pair B2/H2 and shows what explicit structure (T) accounts for. Part II keeps B2+T/H2+T as its primary comparison (Fig 4B), because the task-related advantage is essentially unchanged by T; that transition is stated explicitly with compatible absolute advantage estimates on the task–instruction endpoint, and the B2/H2 task decomposition is kept in the appendix. Table 1 labels both comparisons explicitly (B2/H2, B2+T/H2+T). Table 2 shows, per effect, magnitude once and captured skill and advantage for both pairs on the same contrasts (task row: task–instruction endpoint; registered task contrast in prose and the registered table).

> Revision 2 changes only Section 5.1.1 (P2, P3), the Figure 2 specification and the corresponding appendix row. Panel B of Figure 2 now shows what the ORIGINAL predictors B2 and H2 capture; panel C shows the absolute advantage before (B2 vs H2) and after (B2+T vs H2+T) the full structure table. The B2+T / H2+T coverage display moves to the appendix. The original file in `~/Downloads` is unchanged.

Companion to `K10_ACL_Paper_Writing_Plan_Refined.md` and the current `help_me.pdf`. This is a proposed editorial specification, not a new experiment specification. It supersedes the older plan only in narrative order, exhibit priorities and design. The refined plan and current authoritative repository remain the scientific source of truth. Do not overwrite either original file. `K10_ACL_Visual_Storyboard.html` provides matching layout mockups; its charts are design references, not independently verified publication figures.

## 1. The story we are writing

**Central question:** What aspects of instruction-following behavior are better predicted by pre-generation hidden states than by conventional prompt representations?

**Central contribution:** Establish per-instruction probabilistic forecasting, then use matched interventions, two complementary statistical decompositions, cross-intervention transfer, and feature augmentation to identify behavioral information that accounts for portions of the hidden-state advantage. The paper is about understanding the advantage, not winning a leaderboard or demonstrating a causal mechanism.

The argument must proceed in this order:

1. Multi-instruction failure makes pre-generation, instruction-specific risk useful. Establish that hidden-state probes improve predictions relative to the tested text baseline (Evaluation 1).
2. Identify the contextual effects that both models are trying to forecast: position, appending, companion replacement, and task. Establish behavioral magnitude, skill, and incremental probe advantage (Evaluation 2 overview).
3. **Part I: change the instruction list.** Analyze position, appending, and companions together. Separate task-general and task-specific effects. Show real behavior, what each predictor captures, and where the gap resides. Investigate the task-general component: structural properties, ordered interactions, cross-intervention transfer, and explicit structural gap closure. Leave the task-specific thread open for Part II.
4. **Part II: change the task.** Hold the list fixed, remove general task/instruction difficulty, and separate context-averaged and context-dependent task–instruction effects. Show that the former accounts for roughly half of behavior but most of the probe edge. Explain the context-averaged advantage with natural response behavior and single-instruction compliance. Return to the task-specific thread via risk-adjusted positional sensitivity, emphasizing evidence and limits.
5. Determine whether the advantage requires the generating model's own representation, then assess independent validation. Conclude what is explained, what remains, and what cannot be inferred.

### Editorial non-negotiables

- Each result subsection has a question, motivation, controlled comparison, result, interpretation, limitation and transition. Do not present experiment chronology or a catalog of metrics.
- First show the behavior, then what the two predictors capture, then the difference. Do not make gap closure synonymous with behavioral importance.
- The two decompositions are the visual anchors. Each must begin with a compact conceptual split (Fig 2A / Fig 4A) before quantitative results (Fig 2B / Fig 4B). Preserve their parallel design, but explicitly distinguish what changes, what is fixed within a contrast, and what is averaged over. Neither is a causal mediation analysis. Figure 4C then explains the context-averaged advantage; it is not another decomposition of the real effect.
- The main paper contains four figures by default. Do not promote a supporting plot merely because it exists. Use compact tables/text for the overview and task-specific example. Do not combine unrelated charts into a crowded omnibus figure.
- Use the original registered B2/H2 comparison and the matched structure-augmented B2+T/H2+T comparison, noting the latter was adopted post hoc. Preserve all material evidence limitations and negative findings. Attention-based predictors in the wider registered family perform at least as well as H2 in the draft; acknowledge this near Evaluation 1, not only in limitations. Do not imply H2 is the best pre-generation predictor.
- No unapproved changes to analyses, model fits, weighting, frozen specs, or held-out access. Verify all numbers from authoritative saved outputs. If compatible decomposed behavioral/skill estimates are unavailable, flag the missing quantities for approval; do not silently manufacture them or mix estimands.

## 2. Main-paper structure and paragraph-by-paragraph writing brief

Use the hierarchy below in the source. Bold paragraph lead-ins are proposed for the reader-facing text where helpful, not a requirement to print all labels. Aim for paragraphs of 3–6 sentences, not one subsection per experiment.

### Abstract (working; finalize after controls)

Sequence: motivation → two objectives → controlled design and predictive result → ordered instruction relationships and transfer/closure → context-averaged task result and behavioral overlap → calibrated conclusion. Explicitly name multi-instruction prompts and probability forecasting. Use at most a few headline numbers, distinguish denominators, qualify quotation concentration and avoid implying generator-specific information before control results. Prefer per-instruction violation growth as motivation over all-instruction collapse alone. Do not finalize independent or cross-model claims until verified.

### 1 Introduction

**P1 — The problem: individual constraints fail.** Start with a concrete prompt (e.g., write a product description, under 100 words, with a title, no commas, exactly three bullets). Each instruction can succeed or fail. Multi-instruction compliance deteriorates; individual violation rates rise with instruction count. All-instruction success alone does not establish interference.

**P2 — Why predict before generation?** Post-generation checking/regeneration costs a generation and may arrive too late for irreversible actions. Motivate probabilistic individual forecasts, not deterministic promises or untested prevention claims.

**P3 — The scientific gap.** A representation may improve overall accuracy without capturing the same behavioral regularities. State the two objectives explicitly: can individual violations be predicted, and what accounts for the hidden-state advantage? Distinguish the tested sentence encoder from every possible text representation.

**P4 — Our approach.** Introduce the shared-pool design and four matched interventions. Explain why changing one property at a time lets us compare forecasts of behavioral changes rather than just absolute risk. Preview the two investigations in order: changing the list and changing the task.

**P5 — Contributions and results preview.** Summarize predictive gain, transferable ordered relationships, context-averaged concentration and diagnostic overlap, and the interpretive control. Do not duplicate every abstract percentage. Keep evidence qualifications proportionate.

### 2 Related Work

**P1 — Multi-instruction following and contextual effects.** Situate ManyIFEval/IFEval and motivate position, count, companion identity/order, and task through verified literature. Distinguish measuring behavior from predicting the effect of a change. Do not claim the original ManyIFEval lacked ten-instruction prompts.

**P2 — Pre-generation behavioral prediction and probing.** Discuss closest single-instruction and behavior forecasting work; explain what a linear probe measures, and why a matched conventional baseline is important. Correlation does not establish representational use or causality.

**P3 — Our distinction.** Per-instruction probabilities in multi-instruction prompts and a controlled explanatory investigation. Keep literature compact; verify each source, expand comparisons in appendix if necessary.

### 3 Dataset and Methodology

**3.1 Controlled adaptation of ManyIFEval**

P1 — Pools and list construction. Define 72 pools, three tasks and ten distinct instruction types per pool (drawn from 15). Shared lists across tasks; nested lists and balanced orderings, not all permutations. 50 training and 22 held-out pools with disjoint tasks. Verify the 375,000 training / 775,500 held-out prompt counts and distinguish original-chain vs expanded design. Five sampled responses per prompt for main K10; every instruction checked.

P2 — Four matched interventions. Refer to Figure 1. Move X, append C, replace B by D in its slot, or change task with exact list fixed. For the first three, retain target and task; for task, retain list. Define companions and note slot-fixed order contrasts differ from replacement contrasts.

**3.2 Predicting instruction violation probabilities**

P1 — Target and features. Define probability of violating instruction X given the whole prompt, measured through sampled outcomes. B2 uses frozen BGE-M3; H2 uses the generator's final prompt-token state at a TRAIN-selected layer. Same auxiliary features and instruction-type-specific ridge logistic heads, not necessarily same parameter counts. Define T and its post-hoc adoption. Other-state controls defined later.

P2 — Scoring and inference. Define observed/predicted matched shift; squared error and noise correction; pool bootstrap, hierarchical weights, NLL and within-type AUROC. Explain what normalized skill means (noise-adjusted improvement relative to zero-change reference, verify exact estimator); not percentage of responses predicted correctly. Derivations and evidence-status ledger in appendix. Main text distinguishes registered, later frozen on previously viewed pools, TRAIN-only, post-hoc.

### 4 Evaluation 1 — Predicting individual instruction violations

**P1 — Is there a predictive advantage?** Table 1 presents registered primary NLL, AUROC, and later within-type AUROC with paired uncertainty for both predictor pairs. Establish improvements across the three models. Include absolute metrics in text/appendix.

**P2 — Does it survive obvious explanations?** Within-type ranking rules out merely distinguishing easy and hard types, not all parameter/task effects. T attenuates but does not erase the advantage. Acknowledge attention-based registered comparison and that the question is relative to tested text representations. Transition: overall performance does not tell which contextual changes are better anticipated.

### 5 Evaluation 2 — Localizing the predictive advantage

**P1 — The four effects are substantial.** Explain actual matched changes, including mean append cost and last-vs-middle contrast, while distinguishing mean signed effects from RMS magnitudes. Task endpoint removes general task and instruction difficulty. Point to Table 2, not another figure. Report verified noise-adjusted RMS magnitudes (draft says roughly 14–22 pp across effects; verify exact values). Do not claim that task has the largest raw RMS: its registered endpoint differs and companion RMS may be larger.

**P2 — Neither predictor captures most of the variation.** Table 2 shows normalized skill and paired squared-error gains for all four factors; probes are ahead, but much remains uncaptured. Structure attenuates list-factor gaps but leaves the task gap essentially unchanged. Transition: group the list changes rather than explain four factors independently.

### 5.1 Part I — Instruction-list effects: instruction–instruction relationships

#### 5.1.1 Separating General and Task-Specific Instruction-List Effects

**P1 — General effects and task-specific sensitivity (Figure 2A).** Begin by deliberately introducing the split: for each matched position, append or companion replacement contrast, measure the change in the same target instruction’s violation probability while holding the task fixed. Repeat the same list contrast under the three tasks in the pool. Separate (i) the task-general effect, i.e., the change expected on average across tasks, from (ii) the task-specific effect, i.e., how that same list change varies with the underlying task. Show these as the two branches of Figure 2A before discussing any quantitative results. Use the compact hypothetical example +20, +15, −5 pp, mean +10 and deviations +10,+5,−15 if helpful in prose. Clarify that the actual corrected three-task estimator is population-oriented, not this exact sample split. Formal terms task-general/task-specific; “instruction-list averaged” would be misleading here because the average is over tasks, not over lists.

Suggested opening (adapt for concision): “A change to the instruction list can affect a target instruction in two ways: it can produce a general shift shared across tasks, or its effect can depend on the task being performed. Because we repeat each matched list contrast under the same three tasks, we can separate these components and ask how well each predictor captures them (Figure 2A).”

**P2 — What the original predictors capture (Figure 2B).** Describe real component magnitudes first (task-general and task-specific shares of each factor's real effect), then what the original text baseline B2 and the original probe H2 each capture of each component, on the common behavioral denominator, and what neither captures. This paragraph establishes the original predictive advantage: what H2 predicts that B2 misses, before any structural information is supplied. State the original task-general and task-specific advantages with intervals; Llama original-chain task-general position is inconclusive.

**P3 — The full structure table as an explanatory diagnostic (Figure 2C).** Give both predictors the full table T and compare the absolute advantage, by component, before (B2 vs H2, registered pair) and after (B2+T vs H2+T, post hoc). Discuss position separately from appending and companions: for position T removes most of the task-general advantage and leaves the task-specific advantage; for appending and companions T reduces the task-general advantage and a task-general advantage remains. Report which models support each statement; do not generalize the amount of reduction across factors or models. The coverage of B2+T and H2+T goes to the appendix, with its main finding (text+T forecasts about as much of task-general position as the probe) stated in the text.

**P4 — Next question.** Showing that the full table reduces the advantage is not the same as knowing which structural properties account for the reduction. That question motivates 5.1.2. Defer explaining the task-specific part until 5.2.3.

#### 5.1.2 Identifying a shared ordered instruction relationship

**P1 — Behavioral importance is not predictive advantage.** Contrast absolute slot, boundaries, neighbor identities, unordered companions and ordered companions. The registered-weight exploratory TRAIN analysis C2.32 reports slot accounts for 41/39/49% of task-general positional variation but essentially none of the advantage, whereas ordered companion types account for 64/63/72% of behavior and carry 48/57/64% of advantage. Verify numbers and estimator; overlapping properties are not additive. Briefly mention corresponding companion and append patterns, not separate sections.

**P2 — Relative order, not simply list membership.** Explain moving X changes which instructions lie on either side; appending adds an after-side companion; replacement changes identity on a fixed side. A fixed-slot reordering isolates order from absolute slot/count/membership. Use one verified numerical example in prose (Gemma-9B quotation target/title moves: observed −55 pp, B2 −9, H2 −48, B2+T −56, TRAIN); qualify effect-size selection and quotation concentration. Report the verified aggregate ordering skill in a sentence, not another plot. Current draft reports 22/18/27% text vs 84/85/92% probe; verify current registered-weight estimator before using (other versions differ). Strength–ordering relation and corrected R1–R6 results can be one sentence with appendix pointer if needed, not a main figure. Absolute advantage can grow with sensitivity without increasing relative skill.

**P3 — Hypothesis.** If these are shared, side-dependent behavioral relationships, an effect learned in one intervention should forecast another. This is a new test, not merely a restatement of correlation.

#### 5.1.3 Cross-intervention transfer and structural gap closure

**P1 — Does the relationship transfer?** Figure 3A. Learn target/appended-type effects on TRAIN; predict companion replacement on held-out pools by differencing learned after-side effects. Compare transfer to replacements before vs after X. Then learn position-derived order relationships and forecast companion replacements. Both S3 and S4 pass all three models under later frozen analysis (not pristine blind test). State exact paired gains/intervals. Behavioral transfer is independent of probe performance; no claim of one causal mechanism.

**P2 — Does explicit order recover the advantage?** Figure 3B. Give both B2 and H2 the same ordered-companion block. Define G = MSE_text − MSE_probe; closure = G_original − G_augmented. Establish both improve and text improves more where supported. Report 22–54% closure across supported factors, Llama position inconclusive; boundary and neighbor features recover additional portions, but remain overlapping and not additive. Full T vs targeted O and primary residual augmentation vs full refit must remain distinct. Report uncertainty and where appropriate the absolute gains, not percentages alone.

**P3 — Scope and transition.** Quotation drives much of closure, especially Gemma-9B; outside quotation evidence varies; no universal order mechanism. Mention 22/24 ordered statements supported, not all models/factors. Some task-general gap remains. T accounts for essentially none of task gap; switch the intervention to changing the task, not treating the entire task effect as the task-specific list remainder.

### 5.2 Part II — Task effects: task–instruction relationships

#### 5.2.1 Separating Context-Averaged and Context-Dependent Task Effects

**P1 — Isolate a particular task's effect on a particular instruction.** Exact lists across tasks; remove general task and instruction difficulty (actual double-centering, k≥2). Example: long explanation vs greeting for word limit. This differs from first decomposition, which changes lists and averages over tasks.

**P2 — Introduce the second conceptual split (Figure 4A), then localize the advantage (Figure 4B).** Having removed general task and instruction difficulty, explicitly decompose the remaining task–instruction effect into (i) a context-averaged effect — how the task affects the target instruction on average across lists (direct-effect intuition), and (ii) a context-dependent effect — how the task changes the target’s sensitivity to the list, including instruction count, target slot, companion identities and arrangement (indirect-effect intuition). Figure 4A must show these as two branches of the same task effect, not a sequential causal chain. A task that naturally elicits a longer answer may make a word limit harder on average; a task that naturally elicits a list may change how placement affects bullet-count compliance. These are illustrations of different components, not proven causal pathways. A mean over contexts can hide heterogeneity; do not say invariant in every list. Figure 4B then displays actual effect, both predictors' captured shares, and advantage.

Suggested opening (adapt for concision): “We now reverse the perspective: instead of asking how list changes behave across tasks, we ask how changing the task affects an instruction across lists. The task may make a particular instruction harder or easier on average, or it may change how that instruction responds to its surrounding constraints. We separate these context-averaged and context-dependent components (Figure 4A).”

**Quantitative finding (continue P2 or a short separate paragraph).** Half of behavior vs 60/80/79% of augmented advantage is the headline (Llama interval crosses 50% slightly). Briefly mention companion identity is largest context-dependent component if confirmed; full five-part breakdown appendix.

**P3 — Next question.** Why can hidden states anticipate average task–instruction compatibility better? Most of gap is there, but most of actual behavior remains uncaptured by both. This motivates two behavioral references, not another unrelated experiment.

#### 5.2.2 Explaining the context-averaged advantage

**P1 — Natural response behavior versus single-instruction compliance.** Explain instruction-free generations (natural length, organization and target-specific propensity) versus same task with only the target instruction. A response may naturally have three bullets, or may successfully adapt when asked even if it would not normally do so. They are distinct but not assumed independent; single-instruction compliance is not a pure measure of adaptability. Use a short hypothetical example, no additional figure. Verify actual reference sample counts for saved endpoint (draft reports 20 instruction-free and plan reports five single-instruction; newer runs may differ).

**P2 — How much of the advantage overlaps with these references?** Figure 4C. Supply both predictors the same diagnostic information. Natural block jointly, then incremental single-instruction compliance, then remainder. Corrected shares 33/54/46% natural +23/14/28% incremental = 56/68/74% total; original frozen Llama failed (−24%, wide interval), Gemmas supported. The post-hoc correction is visible in figure caption and prose, original outcomes not replaced. Include a sentence that single-instruction compliance alone is strongest individually in draft, natural length little; detailed individual bars and reliability appendix. Diagnostic features require extra generations, not deployable prompt-only inputs.

**P3 — What remains.** One-quarter to nearly half remains unexplained in the corrected context-averaged gap; overlapping predictive information is not proof the model encodes or uses a property. Transition to the other component.

#### 5.2.3 When the task changes contextual sensitivity

**P1 — Return to the task-specific thread.** List effects vary across tasks, and task effects vary across lists; related but not interchangeable estimands. Explicitly return to the purple branch of Fig 2A and connect it to the purple branch of Fig 4A: both concern contextual modulation, from different contrast directions and with potentially different weighting. Do not equate the two component estimates or imply the entire task effect is the task-specific remainder of Part I. Different starting violation risks can generate different probability shifts even at equal odds shifts. Explain the observed-risk diagnostic. Report verified frozen sensitivity component with intervals and which models replicate; distinguish it from Figure 2's decomposition (different weights/endpoints). No stack of incompatible components.

**P2 — Interpretable case: bullet-count placement.** Natural list-like vs prose-like tasks show different placement patterns. Cite appendix curve and measured failure modes, distinguish TRAIN pattern from later held-out risk-adjusted slope (Gemmas supported, Llama inconclusive). Organization accounts for some positional advantage; no comparably consistent account for appending/companions. Do not claim full reversal or all failure modes replicated. Text only by default. End: behavioral explanations are partial and do not establish generator specificity.

### 6 Cross-model representation control

**P1 — Is the advantage specific to the generating model?** Labels remain target model's violation probabilities; alternative LLM hidden states for same prompt; compare matched heads and original/augmented feature sets. Separate benefit of LLM representation from own-state incremental benefit.

**P2 — Result and qualification.** Use verified frozen held-out results only; no claim until complete. Compact Table 3, block A, or a short numeric paragraph if clearer. Discuss model size/family and limited pairings. This constrains interpretation of both explanatory investigations, not a third main story.

### 7 Independent validation

**P1 — Does the account generalize?** Explain second dataset's verified design and what it independently tests. Distinguish K10 task interaction from designed difficulty steps.

**P2 — Results and limitations.** Table 3 block B (or text if more readable). Report completed frozen tests, including failures. Until then explicit working-draft placeholder; no invented entries. Do not use TRAIN-only results as confirmation.

### 8 Discussion and Conclusion

One or two short paragraphs: (i) pre-generation prediction is feasible relative to the tested baseline; (ii) ordered relationships and average task–instruction compatibility provide partial behavioral accounts; (iii) task-specific sensitivity and unexplained variation remain; (iv) cross-model/independent results qualify interpretation. Prediction is not prevention, augmentation is predictive overlap not mechanism. No new results here.

Limitations and ethics: model/task/instruction coverage, checker limitations, five samples/noise, baseline capacity and attention comparator, evidence timing, heterogeneous effects, scaling failure, diagnostic generations, interpretation, untested interventions. Keep material caveats in their result paragraphs too. Verify applicable ACL limits separately.

## 3. Binding figure and table inventory

Default **four figures, three compact tables**. Table 3 may become prose or two small tables if endpoints cannot be clearly presented in one; do not force incompatible quantities onto common scales. Use 2-column ACL template; widths below are approximate and must be checked against actual template.

| Exhibit | Where | Reader question | Target footprint |
|---|---|---|---|
| Fig 1 — Controlled design | §3.1 | How do we isolate changes? | Full width, ~37–43 mm excluding caption |
| Table 1 — Individual forecasting | §4 | Is there an advantage? | Compact, ~35–40 mm |
| Table 2 — Contextual effects | §5 | How large are effects and how well forecast? | Compact full width, ~25–35 mm |
| Fig 2 — Instruction-list decomposition | §5.1.1 | Where does the list advantage reside? | Full width, ~65–85 mm including schematic; hero figure |
| Fig 3 — Ordered relationships: transfer and closure | §5.1.3 | Does a shared relationship transfer and explain the advantage? | Full width, ~45–55 mm |
| Fig 4 — Task decomposition and behavioral overlap | §5.2.1–2 | Where is the task advantage and how much is accounted for? | Full width, ~65–80 mm including schematic; hero figure |
| Table 3 — Interpretation and validation | §6–7 | Own state? Independent generalization? | Reserved compact table, conditional |

### Figure 1 — Controlled dataset and interventions

Use three horizontal regions (approximately 24/52/24%): left pool (three tasks × shared ordered lists, k=1…10; nested chains and balanced orders), center 2×2 matched contrast schematic, right predictor inputs and split. Highlight X with dark teal fill, edited companion with outline/hatch; all other tokens gray. Four compact labels: Move X; Append C; Replace companion; Change task. Include 5 responses, per-instruction checking and train/holdout pool counts. Do not show decorative architecture diagrams or LLM logos. Caption: illustrative lists, common features, only intended change varies; full construction appendix. Use typography >= ~7.5–8 pt at final size.

### Table 1 — Individual violation forecasting

Columns metric, Llama, Gemma-2B, Gemma-9B. Two labeled blocks B2→H2 and B2+T→H2+T. Rows NLL reduction (primary), AUROC gain, within-type AUROC gain. Paired intervals, source status in caption/row markers. Keep absolute scores in prose or appendix; avoid another AUROC graphic. Current draft Table 1 is a good starting point.

### Table 2 — Contextual effect overview

Rows Position, Appending, Companions, Task (task–instruction endpoint). Three model groups; within each group display RMS (pp), normalized skill B2+T→H2+T (%), and paired gain (×10⁻³) if readable. If too wide, retain RMS and skill in table, report paired gains in a compact second block or text/appendix with uncertainty. Do not cram intervals into illegible cells; primary uncertainty for key claims must remain visible in text/table. Explicitly state original registered comparison supports all four and show full paired table in appendix. Do not compare raw MSE across different endpoints as though identical.

### Figure 2 — Where the instruction-list advantage resides (decomposition 1)

**Core requirement:** teach the decomposition visually, then show the actual decomposed effect and both predictors' decomposed captured shares, not only split advantage. Match Fig 4A–B's visual grammar.

**A. Conceptual decomposition (required).** A compact, full-width strip across the top, targeting roughly 10–15% of figure height (adjust for readable type). Use one neutral source box “Change the instruction list” with a small subtitle “Position · Appending · Companions; same target and task within each contrast”. Split using simple fork lines (no causal arrows) to two boxes: teal “Task-general” / “Average list effect across tasks”; violet “Task-specific” / “Variation of the list effect across tasks”. A small qualifier beneath the source or fork: “Repeat the same list contrast across tasks”. Keep the labels in the graphic; explain the hypothetical numerical example in prose rather than adding a separate panel. Do not imply that the task-general component is averaged over instruction lists. The diagram is conceptual, not a plot of measured effects.

**B. Original behavioral decomposition and predictive coverage (required).** Three equal columns (Position, Appending, Companions), each with Llama, Gemma-2B, Gemma-9B. Within each model group, three bars on one denominator, the factor's total real squared effect (100%):

1. Real effect: task-general vs task-specific.
2. Text (B2) captures: task-general and task-specific amounts captured; remainder light gray.
3. Probe (H2) captures: same scale.

Teal task-general, violet task-specific, gray not captured. Negative capture drawn left of zero (hatched), never clipped. Intervals for the segments in an appendix table. This panel shows the ORIGINAL registered pair, so the advantage is visible before structure is supplied.

**C. What happens when explicit structural information is provided (required).** Same three columns. For each model two rows (task-general, task-specific); on a common absolute scale (×10⁻³, zero line): open mark = original advantage B2 vs H2; filled mark = structure-augmented advantage B2+T vs H2+T; a connector between them; 95% paired pool-bootstrap intervals on both. The reader should see which components shrink when T is supplied and which remain. No percentages of closure here (those belong to the targeted test of Fig 3B).

**Appendix.** The full coverage display of B for B2+T and H2+T, and the table of all component estimates with intervals.

Source: corrected three-task split on held-out original chains with corrected weights (`explain_l1_test_reweighted.csv`); segment intervals from the authorized scoring-only rerun. Caption identifies denominator, estimator, split, both comparisons and their status (registered pair; post-hoc augmentation; post-hoc weight correction; appending and companions secondary).

### Figure 3 — Ordered instruction relationships: transfer and gap closure

Exactly two panels, not the current five-panel figure. Place one simple example of fixed-slot relative order in the surrounding prose rather than a third quantitative panel.

**A. Cross-intervention transfer.** On left ~45% width: two mini-subpanels sharing model order. A1: after-side vs before-side append-derived replacement transfer, diverging grouped horizontal bars with zero line. Label paired after-minus-before difference and 95% CI (not marginal intervals inferred from the paired CI). A2: position-derived order table → companion swap gain, three points with 95% CIs, same ×10⁻³ units but different endpoint. Small label TRAIN learned → held-out evaluated. Raw A1 anchors Llama 7.0/3.1; G2 15.9/0.5; G9 7.5/−5.9; S3 paired differences 3.98 [2.71,5.34], 15.4 [11.6,19.9], 13.4 [11.0,16.3]; S4 .63 [.23,1.13], 1.80 [1.38,2.29], 1.43 [1.11,1.79]. Verify saved S3/S4 tables. Do not imply A is a probe comparison.

**B. Targeted ordered-companion gap closure.** Right ~55% width: three model columns or grouped rows, Position/Appending/Companions. Plot percent closure with 95% CIs on common axis, Llama position labeled inconclusive (no denominator/percent). Llama app 40 [30,53], comp 22 [15,38]; G2 pos 51 [36,62], app 26 [18,34], comp 29 [23,38]; G9 pos 52 [34,73], app 54 [45,70], comp 29 [21,42]. Use an open circle or label for inconclusive. Mark quotation concentration with a short annotation under panel or caption, not unsupported per-factor partition. State absolute closure and inference in text/appendix (primary absolute CIs required); do not stack stand-alone overlapping features. Full T, neighbor/boundary extra effects in text and appendix table. Caption defines G, notes later frozen on previously accessed pools, same original comparison, both improve where closure supported.

### Figure 4 — Where the task advantage resides and what accounts for it (decomposition 2)

Three labeled panels, but only two quantitative chart groups. A is a compact full-width concept strip (~10–15% height, readability first); B and C sit side by side (~60/40 width) or vertically if necessary. Match Figure 2's visual grammar. Prefer a binary context-averaged/context-dependent display; detailed count/slot/companion/arrangement breakdown appendix. No additional individual-property panel.

**A. Conceptual decomposition (required).** Match Fig 2A’s footprint, typography and fork structure. Neutral source box “Change the underlying task” with subtitle “Same target and exact instruction list; remove general task and instruction difficulty”. Fork into teal “Context-averaged” / “Average task effect across lists (direct intuition)” and violet “Context-dependent” / “Task effect varies with count, position, companions, arrangement (indirect intuition)”. Use branch lines, not a causal mediation diagram. Include the qualifier “Statistical components, not causal pathways” in or immediately beneath the strip. In text, explain that the latter means the task changes the influence of the surrounding list on the target; it is not limited to pairwise rule–rule effects. Do not label the average as invariant across all contexts. No new standalone visual.

**B. Task–instruction decomposition.** Three models; four rows real effect, text+T captured, probe+T captured, advantage. Real behavior normalized 100%; captures same denominator; advantage own 100% only if positive and meaningful, explicitly separate and show absolute paired gap/interval in label or text. Values from manuscript Figure 4 (rounded, verify): real context-averaged 50/49/54%; text captured total 14/11/12% with 12/10/10% context-averaged; probe total 28/20/28% with 20/17/23% context-averaged; context-averaged share of advantage 60 [48,69]/80 [69,91]/79 [73,85]%. Show uncertainty, not false exactitude. If any signed component, adapt axis. Headline: about half of behavior, most of advantage. Teal and violet now mean context-averaged and context-dependent, explicitly different from Fig 2's estimand.

**C. Sequential diagnostic overlap.** One horizontal stacked bar per model, using natural-properties block (teal-dark or blue), incremental single-instruction compliance (ochre), unexplained (light gray). Corrected shares 33/23/44; 54/14/32; 46/28/26. Total explained interval from corrected source; show separately original frozen joint outcomes in a small aligned annotation: Llama −24% [−191,57], G2 76% [54,103], G9 104% [68,181] as shown in draft. Do not force frozen negative/>100 values into a stack. Label corrected bars prominently as post-hoc scaling correction; frozen failure remains. Caption: generation-assisted references, sequential conditional overlap not causal or independent. Individual natural length/organization/propensity/compliance plots appendix; strongest standalone findings prose. Use one model order across B/C. Clearly label that C explains the context-averaged *probe advantage* (teal component of B’s final row), not the total task effect; a tiny textual connector or subtitle is enough. Do not imply the sequential shares are causal or independently additive feature contributions.

### Table 3 — Interpretation and independent validation (reserved)

Two clearly labeled blocks, not a joint score. A: target vs alternative LLM representation on overall and priority contextual endpoints; report own-state incremental advantage and uncertainty with matched T if verified. B: independent dataset's frozen primary outcomes, ordering evidence, difficulty hypothesis, all failures. Full rows and specifications appendix. No fabricated results; leave draft blanks explicitly labeled pending. If data are extensive or fundamentally dissimilar, use short prose for one block and a separate compact table for the other rather than shrinking.

## 4. Move out of the main paper (do not delete)

| Current draft exhibit | Destination |
|---|---|
| Fig 1 design | Keep, simplify |
| Fig 2A/B four-factor magnitude and skill | Convert to Table 2; full chart appendix |
| Fig 2C gap-only list decomposition | Becomes Fig 2C (original vs structure-augmented advantage by component); coverage of B2+T / H2+T in appendix |
| Fig 3A examples, 3B ordering skill, 3C behavioral relevance | Prose anchors + appendix; no main plot |
| Fig 3D closure, 3E transfer | Rebuild as Fig 3; add position→companion test |
| Fig 4 five-part task decomposition | Rebuild Fig 4B binary main, introduced by Fig 4A conceptual strip; five-part detailed appendix |
| Fig 5A individual behavioral properties | Appendix + one sentence in main |
| Fig 5B sequential overlap | Fig 4C with frozen/corrected distinction |
| Fig 6 task-dependent bullet-count curves | Appendix; two main paragraphs with verified estimates and example |

Appendix sequence: A dataset/checkers/coverage; B predictors and all registered results (including attention), calibration/dimensions; C contrast estimators/weights/noise/uncertainty; D decomposed list effects and all order/transfer/closure evidence (including strength/ordering, quotation exclusions, full refits); E detailed task decomposition and behavioral references including scaling correction; F task-specific position/risk/failure modes and negative append/companion results; G cross-model and independent validation. Adjust lettering to match final TeX. Each appendix figure gets a claim and evidence status, not a dumping ground.

## 5. Visual design system

- Editorial appearance: restrained academic figures, white background, dark labels, thin light-gray guides, no rounded cards in publication (storyboard cards are for review only). Export vector PDF/SVG as supported; no screenshots or rasterized text. Use same font as manuscript or compatible font with readable final-size labels, ~8–9 pt axes/legend and ~9–10 pt headings. Caption body template default.
- Fixed model order: Llama, Gemma-2B, Gemma-9B. Factor order: Position, Appending, Companions, Task. Direct labels where possible. Common x scales for comparable quantities; signed zeros and honest units. No rainbow or gratuitous color.
- Palette: task-general/context-averaged #137C73; task-specific/context-dependent #7653A5; unaccounted #DDE1E5; text predictor #7B8794; probe #137C73; incremental single-instruction compliance #C28B32; ink #202733; guides #D9DDE2. In Fig 3 after-side teal / before-side violet with direct labels and different outline/hatch if needed. Use distinct legends per estimand; check grayscale/color-vision legibility.
- Uncertainty: 95% pool-bootstrap intervals on inference-bearing estimates; paired intervals for paired differences; don't invent marginal intervals. Mark inconclusive and undefined ratios. If intervals can't fit on a stacked component, adjacent point/interval strip or caption/table carries them. Never crop negative values, or force shares into nonnegative stacks. Captured shares are noise-adjusted predictive skill, not fraction of individual outputs classified correctly.
- Captions: first sentence answers question; remaining sentences specify split, estimator, predictor pair, units, denominator, uncertainty and evidence status. Caption should be interpretable without body text. Main figure panel labels: Fig 2 A/B/C (A conceptual decomposition; B actual behavioral effects and predictive coverage of the original B2/H2 pair; C decomposition of the predictive advantage before and after adding T; approved by the author, 6 Dec 2026), Fig 3 A/B, Fig 4 A/B/C. Fig 2A and Fig 4A are matched conceptual strips, not additional figures.
- Sizing: full-width figures around 170–180 mm depending on template; use actual ACL column dimensions. No tiny labels to hit page budget. Prioritize two decomposition heroes, then transfer/closure; move optional panels before reducing type. A single figure should have no more than two major quantitative groups (Fig 1 schematic exceptions). Fig 4’s A/B/C is intentional: A is a short concept strip and B/C are the only quantitative groups. Keep the four-figure limit. If page fit is tight, compress supporting text or move optional panels to appendix; do not remove either conceptual split or shrink it beyond readability.

## 6. Page budget and placement (working eight-page target)

| Block | Pages incl. exhibits |
|---|---:|
| Abstract + intro + related work | 1.40 |
| Data/methodology + Fig 1 | 1.15 |
| Eval 1 + Table 1 | 0.45 |
| Eval 2 overview + Table 2 | 0.45 |
| Part I + Figs 2/3 | 1.75 |
| Part II + Fig 4 | 1.80 |
| Cross-model | 0.35 |
| Independent validation | 0.45 |
| Discussion | 0.20 |
| Total | 8.00 |

Suggested page rhythm (not forced page breaks): p1 opening; p2 design and predictors; p3 tables/overview then first decomposition motivation; p4 Fig 2 and shared structural explanation; p5 Fig 3 and transition to task; p6 Fig 4 and task explanation; p7 task-specific thread and interpretation control; p8 independent validation and conclusion. If float placements move, preserve figure order and proximity to first substantive mention. Verify actual venue requirements; do not claim this is a verified ACL submission limit. Reserve space for unfinished results, not extra K10 charts.

## 7. Approval and implementation workflow

1. Author reviews this structure and storyboard; adjust hierarchy before writing. Keep existing refined plan's scientific source mappings and frozen evidence.
2. Claude reads current repo documentation, claims ledger, authoritative tables and writing/figure skills. Verify claim-to-source mapping and report unavailable Fig 2 component estimates, mismatched estimates (including task-specific positioning weights) or updated controls. Do not launch experiments or access sealed data. The manuscript and planning anchors are not the repository.
3. Generate only the four main figures and compact tables from saved outputs; complete figure data manifest with source file, model, split, comparison, estimator, weighting, units, uncertainty, evidence status, and exact script. Use storyboard as layout specification, not plotting data.
4. Draft in approved order; preserve explicit transitions and paragraph questions. Move secondary plots to appendix. Reconcile main-text claims with figure data. Keep attention comparison and caveats visible. Report every registered test, including failures, in correct evidence tier.
5. Compile actual ACL draft; inspect pages at normal size. Check that a reader can explain both decompositions from Fig 2A and Fig 4A without appendix: what is changed, what is held fixed, what is averaged over, what the residual component means, and why the two purple components are related but not identical. Check that Fig 2B and Fig 4B distinguish behavior, captured skill and gap, and that Fig 4C’s denominator is specifically the context-averaged gap. Check why transfer matters and what augmentation establishes. Check legibility, uncertainty, float proximity, labels and eight-page target; preserve independent-validation space. Return draft, TeX, figures, claim ledger and outstanding issues for author review. No silent redesign or changes to frozen analyses.

**Sources consulted for this editorial blueprint:** `K10_ACL_Paper_Writing_Plan_Refined.md` (editorial hierarchy, §§3–12 and source/traceability instructions), `help_me.pdf` pp. 1–9 (current manuscript and Figures 1–6), and the author's clarified intended narrative. No direct access to the live repository or saved numerical tables in this review. All numerical anchors in this document and the storyboard are provisional pending source verification. The four-figure allocation, use of Table 2, section numbering and page footprints are editorial recommendations for approval.
