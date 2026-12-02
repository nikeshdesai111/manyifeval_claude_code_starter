"""Review step 10 (2026-12-02): put the redesigned paper figures into the results page cards (v35 -> v36+).

Each old figure is replaced by its redesigned counterpart in the card that holds its tests; figures with no old
counterpart are inserted beside their tests. Every figure, and the two proposed main tables, is tagged with its proposed
paper label and placement, read from paper_figures_v2/figure_registry.py (the single source of truth). Also fixes the
N3 wording (slot vs arrangement are comparable magnitudes, not the same estimand), rewords two paragraphs that
described removed figures, and adds a figure-to-test overview. No result numbers in the page text change.
Applies once on top of the archived v35 page; refuses to run twice.

Figures come from paper_figures_v2/outputs (built by paper_figures_v2/build_all.py) and are copied to
page/figures/v36/.
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "paper_figures_v2"))
from figure_registry import FIGURES, TABLES  # noqa: E402

PAGE = HERE / "page" / "index.html"
SRC = HERE / "paper_figures_v2" / "outputs"
DST = HERE / "page" / "figures" / "v36"
MARK = "<!-- figures v36 -->"

s = PAGE.read_text()
assert MARK not in s, "insert_figures_v2.py already applied"
L = {k: v[0] for k, v in FIGURES.items()}
NARROW = {"companions", "task_families"}

CAP = {
    "design": "Each of 72 pools pairs three tasks with ten verifiable rules; a prompt is one task plus an ordered subset of k = 1–10 rules, answered 5 times per model and scored by deterministic verifiers. Four matched contrasts each change one thing: (A) the target's slot, (B) adding a rule, scoring the rules already there, (C) one companion rule, (D) the task. Before generation, text baselines (B1 = S+P, B2 = S+P+R; open markers in later figures) and hidden-state probes (H1 = S+H, H2 = S+R+H; filled) predict each rule's risk. Fitted on 50 pools, reported on the 22 test pools.",
    "failure": "(A) Per-rule violation rate by k. (B) Responses that follow every rule (dots) and the share predicted if each rule failed independently at its own rate (line; from the other four responses of each prompt); they differ by at most 0.14 pts averaged over k, so the collapse is per-rule risks multiplying. (C) Change from alone (k = 1) to among 10 rules per type, same exact rules; filled = significant after BH across 45 type × model tests. 35 of 45 estimates are positive and 13 significant: open means the interval still includes 0 (some types have 6–8 pools), not \"unaffected\". Thin lines: median over types. A, B: pool bootstrap; C: delete-one-pool jackknife-t.",
    "factor_sizes": "Noise-adjusted RMS change in a rule's violation probability when only its slot changes (sampling noise and the variation between orderings within a slot removed), when one companion is swapped, or when the same ordered rules go with another of the pool's tasks; common axis. Vertical lines: median over the 15 types (position 6.7 / 10.5 / 7.6, companion 13.9 / 18.3 / 14.2, task 24.9 / 32.1 / 27.6 pts). Filled: size detectably above 0 (jackknife-t, BH across 45 tests). The ordering of the three is shown as magnitudes, not tested.",
    "position": "(A) Risk at each slot minus the context mean, k = 10. (B) Last minus middle by k, and pooled over k = 3–10 (+1.7 / +2.1 / +1.3 pts; sign-flip permutation, Holm across models). (C) Last minus middle per type, pooled over k; filled = significant after BH across 45 tests (23 of 45; 35 of 45 positive). Thin lines: median over types. A, B: pool bootstrap; C: jackknife-t.",
    "slot_profiles": "Risk at each slot minus the mean over all slots, every k, test pools, 95% pool-bootstrap bands. The last-slot rise appears at every k; Gemma-9B also has a first-slot excess from k = 5.",
    "last_mid_type_k": f"Last minus middle slots by type and k (pts). Dot: pointwise 95% pool-bootstrap interval excludes 0 (not adjusted; the adjusted per-type tests are in {L['position']}C). Types with 6–8 pools are noisy.",
    "strict_curve": f"Rules appended at the end (the first k rules keep their order). Solid with band: the other rules already there (21 of 21 step × model intervals above 0); dashed: the rule that was last before the append; dotted grey: all rules already there. 9 → 10 cannot be measured this way. Descriptive: it mixes in the end-of-list effect; the position-balanced measure and its shape test are {L['increasing_k']}.",
    "increasing_k": "Change in a rule's risk when one rule is added (k → k + 1), averaged over orderings that put it in a middle slot. Solid with band: test; dashed: training pools. Mean cost 1.8 / 2.4 / 1.4 pts per added rule; trend +0.20 pts per step for Llama and −0.14 for Gemma-2B (both Holm-significant), no clear trend for Gemma-9B. All 42 step × model × split intervals are above 0.",
    "companions": "The 10 target–companion cells significant with the same sign in all three models on test (additive model, effect vs the median companion; BH within model over cells with ≥ 6 pools). Filled: also significant in all three on the training pools (7 of 10). Pool bootstrap with the model refitted in each resample.",
    "companion_heatmaps": "Every target × companion cell, effect vs the median companion (pts). Dot: BH q < 0.05 within the model. Dark grey: not tested (fewer than 6 pools, the same type, or never in the same prompt). Colour scale capped at ±20 pts; a few cells reach 52 pts.",
    "task": "(A) One unselected test pool (the first by ID, g03), Llama: each line is one rule's violation rate under the pool's three tasks; the lines cross instead of running parallel. (B) All pools, k ≥ 3: noise-corrected SD of the task effect shared by a configuration's rules (square: 8.2 / 9.8 / 8.2 pts) and of the rule-specific part (circle: 18.9 / 22.0 / 21.1 pts). B: pool bootstrap.",
    "task_families": "Each family's task minus the pool's other two tasks, same exact rule configurations (pts). Filled: pointwise 95% pool-bootstrap interval excludes 0 (6 of 18). Grey band: ±2 pts equivalence margin, which no family is shown to meet. Family is confounded with the particular task texts, so this is descriptive.",
    "predictors": "(A) NLL reduction per response–rule outcome when the hidden state replaces (#1, #2) or is added to (#5, #6) the text embeddings; #2 B2 → H2 is primary (0.033 / 0.032 / 0.035 nats); pre-specified, read pointwise. (B) Share of B2's noise-free error on the matched shifts removed by H2. (C) Encompassing β: weight on H2's predicted shift with B2's in the same regression, same type and B2-predicted risk (0 = adds nothing, 1 = full-size). (D) Noise-free variance explained, B2 (open) → H2 (filled). B–D exploratory. Predictive evidence, not causal.",
    "where_probe_wins": "Share of B2's noise-free error removed by H2 within subsets of each contrast, and the paired difference between subsets. Strong companion pairs and high-interaction task types were chosen on the training pools. The early (2→3…5→6) and late (5→6…8→9) steps share 5→6, as specified. Pool bootstrap, pointwise.",
    "order_choice": "(A) Fall in the per-rule violation rate versus a random ordering when the ordering with the lowest predicted risk is chosen by B2 (open) or H2 (filled); grey bar: leave-one-response-out oracle. Share of the oracle gain 44 → 63% / 54 → 70% / 49 → 60%. (B) Paired H2 − B2 gain by k; dashed: training pools. Pool bootstrap, pointwise.",
    "ordering_beyond_slot": "(A) Noise-adjusted RMS change when only the rule's slot changes (square: 11.2 / 12.9 / 11.1 pts) and when only the other rules' order changes with the target's slot fixed (circle: 13.3 / 16.5 / 16.5 pts), k ≥ 3. The slot size weights rule types equally and the arrangement size weights contexts equally: comparable magnitudes, not a formal test. (B) Noise-free variance explained by B2 (open) and H2 (filled) within cells of the same type, k, slot and B2-predicted risk; slot shifts from matched pairs (k = 3–7).",
}
assert set(CAP) == set(FIGURES), set(CAP) ^ set(FIGURES)
TEST = {"design": "—", "failure": "Pool bootstrap; N2 independence; per-type jackknife-t + BH",
        "factor_sizes": "Per-type RMS sizes, jackknife-t + BH (sizes pre-specified)",
        "position": "Sign-flip permutation, Holm; per-type jackknife-t + BH", "task": "Variance split (noise-corrected)",
        "predictors": "Evaluation 1 pre-specified; error cut, encompassing β, R²true (exploratory)",
        "order_choice": "Exact off-policy over observed orderings; leave-one-response-out oracle",
        "last_mid_type_k": "Pointwise, descriptive", "slot_profiles": "Descriptive",
        "ordering_beyond_slot": "Noise-adjusted RMS; encompassing R²true", "strict_curve": "Descriptive",
        "increasing_k": "Frozen shape test, Holm", "companions": "Additive model, BH within model",
        "companion_heatmaps": "Additive model, BH within model", "task_families": "Pointwise; TOST ±2 pts",
        "where_probe_wins": "Error cut by subset, pointwise",
        "table1": "Per-factor sizes and type counts (jackknife-t + BH)", "table2": "Evaluation 1, pre-specified"}


def tag(label, place, extra=""):
    if place == "main":
        return f'<span class="figtag main">Proposed: main text · {label}{extra}</span>'
    return f'<span class="figtag app">Proposed: appendix · {label}{extra}</span>'


def fig(stem):
    label, place, title, _ = FIGURES[stem]
    cls = ' class="v36 narrow"' if stem in NARROW else ' class="v36"'
    return (f'<figure id="{stem}"{cls}>{tag(label, place)}<img src="figures/v36/{stem}.png" alt="{label}: {title}. {CAP[stem][:160]}" loading="lazy">'
            f'<figcaption><b>{label}. {title}.</b> {CAP[stem]} <span class="figfile">File: paper_figures_v2/outputs/{stem}.pdf</span></figcaption></figure>')


def ref(stem, panel=""):
    return f'<a href="#{stem}">{L[stem]}{panel}</a>'


def pointer(text):
    return f'<p class="note figpointer">{text}</p>'


def replace_once(old, new):
    global s
    n = s.count(old)
    assert n == 1, f"expected one match, found {n}: {old[:90]!r}"
    s = s.replace(old, new)


def figure_block(src):
    m = list(re.finditer(r'<figure><img src="figures/' + re.escape(src) + r'"[^>]*>.*?</figure>', s, re.S))
    assert len(m) == 1, f"{src}: {len(m)} figure blocks"
    return m[0].group(0)


# ----------------------------------------------------------------- swaps inside the cards
replace_once(figure_block("f0_failure_by_k.png"), fig("failure"))
replace_once(figure_block("A_slot_curves.png"), fig("position"))
replace_once(figure_block("A_last_mid_type_k_heat.png"), fig("last_mid_type_k"))
replace_once(figure_block("A_pos2_ends.png"), fig("slot_profiles"))
replace_once(figure_block("A_position_sensitivity_sig.png"),
             pointer(f"Per-type position sizes are panel A of {ref('factor_sizes')} (with the verdict), on a common axis with the companion and task sizes."))
replace_once(figure_block("B_load_curve.png"), fig("strict_curve"))
replace_once(figure_block("B_subset_curve.png"), fig("increasing_k"))
replace_once(figure_block("C_companion_sensitivity_sig.png"),
             pointer(f"Per-type companion sizes are panel B of {ref('factor_sizes')} (with the verdict)."))
heat = s[s.index('<figure><img src="figures/C_heat_llama.png"'):]
heat = heat[:heat.index('<figure><img src="figures/C_heat_gemma9b.png"')]
heat += figure_block("C_heat_gemma9b.png")
replace_once(heat, fig("companion_heatmaps"))
replace_once('Bold = significant within the model (bootstrap p, Benjamini–Hochberg over cells with ≥ 6 pools). Grey cell = fewer than 6 pools. Blank = the two rules never appear together (exclusive families). Colours clipped at ±25 pts; numbers are exact.',
             'Dot = significant within the model (bootstrap p, Benjamini–Hochberg over cells with ≥ 6 pools). Dark grey = not tested (fewer than 6 pools, the same type, or the two rules never appear together). Colours capped at ±20 pts; exact values for the robust cells are in the table above.')
replace_once(figure_block("D_task_dots.png"), fig("task"))
replace_once(figure_block("D_task_sensitivity_family.png"),
             pointer(f"Per-type task sizes are panel C of {ref('factor_sizes')} (with the verdict); the family differences are below.") + fig("task_families"))
replace_once(figure_block("D_task_distribution.png"), "")

# ----------------------------------------------------------------- figures beside tests that had none
c = s.index("<h3>Which companion pairs matter in every model?</h3>")
i = s.index("</table></div>", c) + len("</table></div>")
s = s[:i] + fig("companions") + s[i:]

replace_once("<h2>Can a probe tell which rules will break?</h2>", "<h2>Can a probe tell which rules will break?</h2>" + fig("predictors"))
m = s.index('<section id="more"')
end_pred = s.rindex("</div></section>", 0, m)
s = s[:end_pred] + fig("where_probe_wins") + s[end_pred:]


def end_of_box_before(h3):
    j = s.index(h3)
    return s.rindex('</div><div class="keybox', 0, j)


k = end_of_box_before("<h3>N3. The order")
s = s[:k] + fig("order_choice") + s[k:]
k = end_of_box_before("<h3>N2. Do failures")
s = s[:k] + fig("ordering_beyond_slot") + s[k:]
k = end_of_box_before("<h3>N4.")
s = s[:k] + pointer(f"The independence prediction is drawn against the observed all-followed shares in panel B of {ref('failure')}.") + s[k:]

replace_once('This is why a forecast has to be per rule and per prompt.</div>\n</div></div></section>',
             'This is why a forecast has to be per rule and per prompt.</div>\n' + fig("factor_sizes") + '</div></div></section>')

# ----------------------------------------------------------------- the two proposed main tables
v = s.index('<section id="verdict"')
t = s.index('<div class="scroll"><table class="verdict">', v)
s = s[:t] + f'<div class="tabtag">{tag(TABLES["table1"][0], "main", " (condensed: size and type-count columns; the Which rules column becomes text)")}</div>' + s[t:]
p = s.index("Predictor (test)")
t = s.rindex('<div class="scroll">', 0, p)
s = s[:t] + f'<div class="tabtag">{tag(TABLES["table2"][0], "main")}</div>' + s[t:]

# ----------------------------------------------------------------- N3 wording
replace_once("That is somewhat larger than moving the rule itself between slots, measured the same way (all types pooled, k ≥ 3, sampling and ordering noise removed): 11.2 / 12.9 / 11.1 pts, with non-overlapping 95% intervals in every model (a formal",
             "That is somewhat larger than moving the rule itself between slots, also a noise-adjusted RMS (all types pooled, k ≥ 3, sampling and ordering noise removed): 11.2 / 12.9 / 11.1 pts. The two are comparable magnitudes rather than the same estimand (the slot size weights rule types equally, the arrangement size weights contexts equally); their 95% intervals do not overlap in any model (a formal")

# ----------------------------------------------------------------- rounding: text truncated 17.5 / 19.5 / 18.9 (table B061)
replace_once("the probe still removes 17% / 19% / 19% of the baseline's noise-free error",
             "the probe still removes 17.5% / 19.5% / 18.9% of the baseline's noise-free error")

# ----------------------------------------------------------------- text that described removed figures
replace_once("Each line is one exact rule (same wording, parameters and companions); its three dots are its violation rate under each of its pool's three tasks, averaged over the same rule configurations, so only the task differs.",
             f"Compare each exact rule (same wording, parameters and companions) under its pool's three tasks, averaged over the same rule configurations, so only the task differs; {L['task']}A shows one pool.")
replace_once("Each dot is one exact rule (same wording and parameters) under one task, averaged over every test prompt that contains it. A wide spread inside a type means",
             "Take each exact rule (same wording and parameters) under each of its pool's tasks, averaged over every test prompt that contains it. A wide spread inside a type means")

# ----------------------------------------------------------------- figure plan section (after the verdict)
order = list(FIGURES)
rows = "".join(f'<tr><td>{L[k]}</td><td><a href="#{k}">{FIGURES[k][2]}</a></td><td>{"<b>Main text</b>" if FIGURES[k][1] == "main" else "Appendix"}</td>'
               f"<td>{FIGURES[k][3]}</td><td>{TEST[k]}</td><td><code>{k}</code></td></tr>" for k in order)
rows += "".join(f'<tr><td>{v[0]}</td><td>{v[2]}</td><td><b>Main text</b></td><td>{v[3]}</td><td>{TEST[t]}</td><td>—</td></tr>' for t, v in TABLES.items())
plan = f"""<section id="figplan"><div class="wrap"><h2>Paper figures and tables (proposed placement)</h2>
<p>The redesigned figures sit in the cards beside the tests they show, each tagged with its proposed paper label. The proposed main text follows the story: violations grow with k ({ref('failure')}) → what moves a rule's risk and by how much (Table 1, {ref('factor_sizes')}), led by position ({ref('position')}) and task ({ref('task')}) → the model's own state predicts it ({ref('predictors')}, Table 2) → and that is useful for choosing the rule order ({ref('order_choice')}). The cost of adding a rule is stated in the text, with its figure in the appendix ({ref('increasing_k')}). The full reasoning for every block is in the placement audit. Placement is a proposal; FIGURE_PLAN.md decides.</p>
{fig("design")}
<div class="scroll"><table class="figplan"><thead><tr><th>Label</th><th>Title</th><th>Proposed</th><th>Card</th><th>Tests shown</th><th>File stem</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">Figures are built by <code>paper_figures_v2/build_all.py</code> from the same saved tables as the cards (NeurIPS widths, PDF + PNG); labels come from <code>paper_figures_v2/figure_registry.py</code>. Markers: in predictor figures open = text baseline, filled = hidden-state probe; elsewhere filled = significant after the stated correction. Models: Llama orange, Gemma-2B light blue, Gemma-9B dark blue (checked under colour-vision simulation).</p>
</div></section>
"""
s = s.replace('<section id="k">', plan + '<section id="k">', 1)
replace_once('<a href="#verdict">Verdict</a>', '<a href="#verdict">Verdict</a><a href="#figplan">Paper figures</a>')

# ----------------------------------------------------------------- style + marker
css = ("<style>figure.v36{padding:14px}figure.v36 img{width:100%;max-width:900px;margin:0 auto}"
       "figure.v36.narrow img{max-width:640px}"
       ".figtag{display:inline-block;font-size:11.5px;font-weight:600;letter-spacing:.02em;padding:4px 8px;border-radius:4px;margin-bottom:10px}"
       ".figtag.main{background:#1F4E8C;color:#fff}.figtag.app{border:1px solid #C3C8D0;color:#4B5260;background:#fff}"
       ".tabtag{margin:10px 0 6px}.figfile{display:block;margin-top:4px;font-size:11px;color:#6B7280}"
       "figure.v36 figcaption{color:#3A3F47}p.figpointer{border-left:3px solid var(--line);padding-left:10px}"
       "table.figplan td{white-space:normal}</style>")
i = s.index("</style>") + len("</style>")
s = s[:i] + css + MARK + s[i:]

# ----------------------------------------------------------------- checks and write
for old in ["f0_failure_by_k", "A_slot_curves", "A_last_mid_type_k_heat", "A_pos2_ends", "A_position_sensitivity_sig",
            "B_load_curve.png", "B_subset_curve", "C_companion_sensitivity_sig", "C_heat_", "D_task_dots",
            "D_task_sensitivity_family", "D_task_distribution"]:
    assert f'src="figures/{old}' not in s, f"old figure still referenced: {old}"
for k in FIGURES:
    assert s.count(f'<figure id="{k}"') == 1, k
assert not re.search(r"\bMain \d", re.sub(r"<[^>]+>", " ", s)), "stale 'Main N' label"
if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True)
for k in FIGURES:
    shutil.copy2(SRC / f"{k}.png", DST / f"{k}.png")
PAGE.write_text(s)
print("page written:", len(FIGURES), "figures,", len(TABLES), "table tags")
