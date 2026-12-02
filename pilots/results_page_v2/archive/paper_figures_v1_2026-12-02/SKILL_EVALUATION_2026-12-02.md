# Evaluation of three figure skills for the K10 paper (2026-12-02)

Downloaded (shallow clones, nothing installed or executed) into the session scratchpad:

| Skill | Source | Commit | Size |
|---|---|---|---|
| Orchestra Research, `academic-plotting` | Orchestra-Research/AI-Research-SKILLs, `20-ml-paper-writing/academic-plotting` | 773a529 (2026-06-15) | 68 KB, 4 Markdown files, no code |
| Paper Figure | bigohofone/paper-figure-skill | c814b23 (2026-11-14) | 41 MB repo; the skill itself is `skills/paper-figure/` (SKILL.md, DESIGN.md, ~2.5k lines of Python helpers, 13 chart references, Inter font) |
| K-Dense `scientific-visualization` | K-Dense-AI/scientific-agent-skills, `skills/scientific-visualization` | 4c84072 (2026-11-30) | 228 KB: SKILL.md, 5 references, 7 CLI scripts, 3 mplstyles, palettes |

## 1. Safety review

| | Finding | Risk | What to do |
|---|---|---|---|
| Orchestra | Diagram workflow sends a 100–300-line description of the figure (our method, labels, layout) to Google's Gemini image API with a user API key. No shipped code. | Medium (data leaves the machine; outputs are raster and non-reproducible) | Do not use Workflow 1. Data-chart guidance is plain text, safe. |
| Paper Figure | **The repo's `.claude/settings.json` installs a PostToolUse hook that runs `rebuild.sh` after every Edit/Write: `pkill -f python …`, `uv run --with matplotlib … pymupdf` (package downloads), and `examples/papers/build.py`, which downloads arXiv sources/PDFs and compiles them with `tectonic`.** It only fires if this repo is opened as a Claude project, but it would act on every edit. `examples/run-isolated.sh` launches headless `claude -p --permission-mode acceptEdits`. Both are the author's development tooling. | High if the whole repo is installed; none for `skills/paper-figure/` alone | Take only `skills/paper-figure/` (or our own rewrite). Never copy `.claude/` or `examples/`. |
| Paper Figure skill code | `assets/paper/*.py`: matplotlib/numpy/scipy/yaml only; `yaml.safe_load`; registers the bundled Inter font; no network, subprocess or file deletion. Its SKILL.md asks the agent to ask before installing packages. | Low | Fine to read and to vendor after review, pinned. |
| K-Dense | CLIs are network-free, refuse overwrite, write atomically (`chmod 600` temp files), use `importlib` only to load their own palette file. **SKILL.md instructs the agent to add the authors' paper to the user's manuscript references and to fetch arXiv to do so.** Recommends `uv run --with …` package pins (installs packages). | Low (code); the self-citation instruction is inappropriate | Strip the citation section; run CLIs only after an explicit OK to install pinned packages. |

No prompt-injection text, credential handling or obfuscated code was found in any of the three skills.

## 2. Each skill against what our paper needs

Our figures are mostly: three models compared on equal terms; probe (H2) vs matched baseline (B2) inside each model;
estimates with pool-bootstrap or jackknife-t intervals; significance after BH shown by fill; per-type small multiples
with 15 rule types; train replication beside test; pre-specified vs exploratory status; one design schematic.

### Orchestra `academic-plotting`
Strengths
- Clear split between diagrams and data charts; a simple chart-by-data-shape table; venue width table (NeurIPS 5.5 in).
- Diagram discipline worth borrowing: specify every box, label and arrow exactly before drawing; a TikZ alternative
  for deterministic, LaTeX-native diagrams.
- Always export PDF + PNG; save the generating script.

Weaknesses for us
- Diagrams by generative image model: raster, irreproducible (three attempts, pick one), misspelled labels, and data
  sent to an external API. Fails our "fully reproducible, code-generated" requirement.
- Style defaults are wrong at NeurIPS size: Times 10 pt with 8.5 pt legends overflows a 5.5 in multi-panel figure.
- "Ocean Dusk" palette is called colour-blind safe but its gold/sand/coral are close in lightness.
- Uncertainty is mean ± std bands with no guidance on interval type, unit of replication or multiplicity; grouped bars
  with value labels on every bar encourage clutter.
- No checks of any kind. Thin, example-level guidance.

### Paper Figure (bigohofone)
Strengths
- The most complete design system: every colour, font size, line weight, marker size and spacing as tokens in one
  `DESIGN.md`; a token edit restyles every figure. The right model for our FIGURE_DESIGN.md.
- Print-first typography (7 pt text, 5 pt numeric ticks, one family), fixed panel heights in inches (XS–XL, SQ), venue
  widths including NeurIPS half / 1.5 / full text width.
- Workflow that fits rigorous papers: plan the one takeaway first, print and **assert** the number it rests on,
  compute every number on the plot from data (never type it), write the caption from the script's own numbers.
- "One channel per variable" and "a series keeps colour, marker and name in every figure": exactly our consistency need.
- Automated layout checker (`finalize_figure`): overlapping or cut-off text, text or legends over data, narrow panels,
  grayscale look-alike series, wrong font; `pdffonts` check for embedded TrueType.
- Good chart references, including the forest plot (horizontal error bars, reference line at 0 for differences).
- Aesthetics: clean, restrained, modern; the redrawn paper figures look like strong ML papers.

Weaknesses for us
- Built around "ours (red) vs grey baselines". Our main figures compare three models on equal terms and a predictor
  pair inside each model; the colour rules would need rewriting (model = hue, predictor = fill / marker).
- Tableau 10 has poor lightness separation (it says so itself); our current blue/teal/purple is also close in L*.
- Very opinionated layout: forbids `width_ratios`, `subplots_adjust`, bold, panel titles in some cases, and lets its
  own engine place legends. Our long rule-type labels needed explicit width ratios; adopting the engine means
  rewriting our figures around it and trusting ~2.5k lines of third-party code.
- Uncertainty guidance is thin: "±1 std over seeds" or "95% CI over seeds"; nothing on cluster bootstraps,
  jackknife intervals, multiplicity or how to encode significance.
- Its checker is not sufficient: the shipped error-bar example has the reference line running through two value labels.
- Transparent backgrounds by default (fine in LaTeX, risky elsewhere).

### K-Dense `scientific-visualization`
Strengths
- The strongest scientific-integrity rules: name the interval (SD, SE, CI, bootstrap, posterior) and the unit of
  replication; compute intervals on the independent unit (subject-level bootstrap; row-wise CIs do not account for
  dependence) — directly our pool-level resampling; no silent interpolation across gaps; honest baselines; common
  limits across compared panels; diverging maps only with a meaningful centre; dual-axis warnings; significance stars
  are not uncertainty and need the test and multiplicity named.
- Provenance: keep raw data, transformation record and output separate; an exporter that writes a manifest
  (sources, transformations, uncertainty definition, seeds) and preserves exact physical size (no `bbox_inches="tight"`).
- Useful audits: WCAG contrast and grayscale L* separation for a palette; file metadata (size, DPI, fonts, alpha).
- Clean engineering: network-free CLIs, pinned versions, no overwrite.

Weaknesses for us
- Oriented to journals and biomedical imaging (Nature/Cell profiles, image integrity, TIFF), not ML-conference figures.
- No design system, no type scale at conference size, no chart selection by scientific question, almost nothing on
  diagrams.
- Heavy optional stack (Plotly, Kaleido/Chrome) we do not need.
- Self-citation instruction (see Safety).

## 3. What none of them covers (our gaps)
- Encoding controlled comparisons: plot the paired difference (or the encompassing coefficient) with its interval and
  a zero line, rather than two bars to compare by eye.
- Multiplicity on the figure: a fixed convention for "significant after BH / Holm" vs pointwise, stated in every caption.
- Replication shown with the estimate: test and train side by side with one visual grammar (solid/filled = test,
  dashed/open = train).
- Pre-specified vs exploratory status of each panel.
- Notation consistency between figures, captions and text: B1, B2, H1, H2, "pts", k, comparison numbers.
- One rule-type order and one model order across every figure and table.

## 4. Proposal for a unified project skill (for discussion, not decided)
- **Base: Paper Figure's architecture.** A token `FIGURE_DESIGN.md` (colours, type scale, line weights, panel sizes,
  widths), the plan → assert-the-takeaway → caption-from-script workflow, computed numbers only, a post-render
  checklist including `pdffonts`. Rewrite its colour logic for equal-terms models plus predictor pairs.
- **Integrity layer: K-Dense's guardrails,** specialised to our statistics: interval type and resampling unit in every
  caption, BH/Holm convention, honest baselines, common limits across compared panels, provenance manifest per figure.
  Reuse (pinned) its palette audit for colour checks.
- **From Orchestra:** the chart-selection table idea (rewritten as "scientific question → chart"), the exact
  box/arrow specification habit, and TikZ or matplotlib for diagrams. Drop Gemini.
- **Leave out:** Gemini diagrams, Tableau "ours = red", Plotly/Kaleido, self-citation, all of Paper Figure's dev tooling.
- **Checks we add:** our own collision pass is still visual (render at print size and look), plus automated font,
  size and palette checks.

## 5. Decisions to make together before writing FIGURE_DESIGN.md
1. Typeface: sans (Inter / DejaVu, as now) or a serif matching the NeurIPS body text (Times).
2. Palette: keep blue / teal / purple for the three models, or move to an Okabe-Ito subset with better lightness
   separation; how B2 vs H2 is encoded (open vs filled, light vs dark).
3. Significance on figures: fill (current), or explicit markers, and which correction each figure uses.
4. Whether to vendor Paper Figure's layout engine (stricter, automated) or keep our own simpler helpers plus checks.
5. Diagram tool: matplotlib (as Figure 1 now) or TikZ in the LaTeX source.
