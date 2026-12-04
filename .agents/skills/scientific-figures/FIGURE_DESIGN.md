---
# Design tokens: the single source of truth. assets/figkit.py reads this block; change a token here and every figure follows.
version: 1
venue:
  name: NeurIPS
  text_width_in: 5.5
  half_width_in: 2.65          # two figures side by side with a 0.2 in gap
  three_quarter_width_in: 4.1
  max_height_in: 7.5
panel_height_in:               # height of one panel's data area, fixed in inches so ticks per inch stay constant
  xs: 0.95
  s: 1.35
  m: 1.75
  l: 2.25
typography:
  family: [Arial, Liberation Sans, DejaVu Sans]   # Arial on macOS; Liberation Sans is metric-compatible on Linux
  base_pt: 7.0                 # axis labels, legend, annotations, panel titles
  tick_pt: 6.0                 # numeric and categorical tick labels
  small_pt: 5.5                # minimum allowed anywhere (dense value labels, footnotes inside panels)
  panel_label_pt: 8.0          # A, B, C
  panel_label_weight: bold
  title_weight: bold           # panel titles only; nothing else bold
colors:
  models:                      # family = hue, size = lightness; audited: worst ΔE00 36 across protan/deutan/tritan, ΔL* ≥ 18
    llama: "#D55E00"           # vermillion (Okabe-Ito)
    gemma2b: "#7FB8E6"         # light blue
    gemma9b: "#1F4E8C"         # navy
  models_text:                 # darker variants for text and hairlines in a model's colour (contrast ≥ 4.5:1 on white)
    llama: "#A84A00"
    gemma2b: "#2F6FA8"
    gemma9b: "#1F4E8C"
  ink: "#1A1A1A"               # text, axes, error bars when not model-coloured
  muted: "#6B7280"             # secondary text, reference annotations
  grid: "#E5E7EB"
  reference: "#6B7280"         # zero / chance / no-change lines (dashed)
  highlight: "#B45309"         # sparing emphasis on one element the caption names
  not_significant_fill: "#FFFFFF"   # open markers = not significant after the stated correction
  sequential: Blues            # magnitudes (matplotlib colormap name); start the scale at a meaningful floor
  diverging: RdBu_r            # signed effects; centre fixed at 0 (TwoSlopeNorm); colourbar always labelled
predictors:                    # within a model, predictors keep the model hue and differ by fill and marker
  B1: {marker: "s", fill: open}
  B2: {marker: "o", fill: open}
  H1: {marker: "s", fill: filled}
  H2: {marker: "o", fill: filled}
splits:
  test: {linestyle: "-", alpha: 1.0}
  train: {linestyle: "--", alpha: 0.85}
lines:
  data_pt: 1.1
  thin_pt: 0.6                 # error bars, reference lines, axes
  axes_pt: 0.6
  marker_size_pt: 3.2
  band_alpha: 0.18
spacing:
  model_offset: 0.22           # vertical/horizontal dodge between models within a category
  panel_gap_in: 0.28
export:
  formats: [pdf, png]
  png_dpi: 300
  pdf_fonttype: 42
  background: white
---

# Figure design: K10 paper visual identity

This file fixes how figures look so that every figure in the paper reads as one system. It does not fix what a
figure shows; that is decided figure by figure (`SKILL.md` workflow, `FIGURE_PLAN.md`). When a convention here would
make a specific finding harder to see, break it for that figure and record why in the figure script's docstring.

## 1. Dimensions
- Design at printed size. NeurIPS is single-column: full width 5.5 in, half 2.65 in (two side by side), 4.1 in for a
  wide-but-not-full figure. Never design large and scale down.
- Panel data-area height comes from `panel_height_in` (xs–l). Choose by what must be resolved vertically: S default;
  M when the finding is a difference in y; L for 15-row per-type panels.
- Rows of panels share heights; panels the reader compares share axes and limits.
- A main-text figure fits in about one third of a page (≈ 2.6 in tall) unless the plan approves more.

## 2. Typography
- One sans family (Arial; Liberation Sans on Linux). Sizes at print scale: 7 pt text, 6 pt ticks, 5.5 pt minimum,
  8 pt bold panel letters. Bold only for panel letters and panel titles.
- Axis labels: quantity then unit — "Violation change (pts)", "Noise-free variance explained (%)". Unitless rates
  and coefficients carry no parentheses ("β (H2 given B2)").
- Numeric ticks: plain, shortest form (0, 0.5, 1), true minus sign, never rotated. Category labels horizontal; if they
  do not fit, swap axes (horizontal dot plot) rather than rotate.
- Math in labels uses the paper's notation exactly (see §7) via mathtext.

## 3. Colour
**Model identity** is the only categorical colour family in results figures: Llama vermillion, Gemma-2B light blue,
Gemma-9B navy. Family is hue (Gemma = blue), size is lightness (2B light, 9B dark), so the encoding is meaningful
and survives grayscale (every pair ≥ 18 L* apart) and all three simulated colour-vision deficiencies
(worst CIEDE2000 = 36; `scripts/palette_audit.py`).

> **Change from the current figures.** The earlier blue/teal/purple set fails: Llama blue and Gemma-9B purple are
> indistinguishable under deuteranopia (ΔE00 = 0.5) and in grayscale (ΔL* = 2.7). Keeping it would make model
> comparisons unreadable for roughly 1 in 20 male readers and in black-and-white print.

- Text or hairlines in a model's colour use `models_text` (Gemma-2B light blue is too pale for text: 2.1:1).
- Everything that is not a model (references, grids, annotations) is neutral grey/ink. Use `highlight` at most once
  per figure, for the element the caption names.
- Continuous quantities: sequential `Blues` for magnitudes starting at a meaningful floor (chance, zero); diverging
  `RdBu_r` for signed effects with the centre fixed at zero. Never rainbow. Always a labelled colourbar unless every
  cell carries its value.
- Colour is never the only cue for something the reader must distinguish: pair it with marker, line style, position
  or a direct label.

## 4. Marks and their meanings (fixed across the paper)
| Meaning | Encoding |
|---|---|
| Model | hue (above) |
| Predictor within a model | B (text baseline) open marker, H (hidden-state probe) filled; circle for the "2" variants, square for the "1" variants |
| Significant after the stated correction vs not | filled vs open marker (for single-estimate dot plots); the caption names the correction |
| Test vs train | solid line / filled band vs dashed line / no band |
| Reference (zero, chance, random ordering, no-change) | thin dashed grey line, labelled directly or in the caption |
| Uncertainty | interval bar or band in the series colour; bands at 18% opacity |
| Category order | the paper's fixed rule-type order (parameter-free types first, separated by a thin dashed rule), models in the order Llama, Gemma-2B, Gemma-9B |

Line weights: data 1.1 pt, error bars and references 0.6 pt, axes 0.6 pt. Markers 3.2 pt with a white edge.
Remove top and right spines; keep light horizontal (or vertical, for horizontal dot plots) grid lines only when they
help reading values.

## 5. Layout, legends, annotation
- Prefer direct labels (text next to the line or point it names) over legends. When a legend is needed: one per
  figure, above the panels in one row, ordered like the data.
- Panel letters A, B, C (8 pt bold) at the top-left of each panel; captions refer to them.
- Panel titles state what the panel answers in a few words ("Last vs middle"), not the variable names.
- Annotate the takeaway number on the figure only when it is the reported result and fits without covering data;
  otherwise put it in the caption.
- No figure titles (the caption names the figure). No 3D, no dual y-axes (use aligned panels), no pie charts for
  comparisons, no rotated category labels.

## 6. Diagrams
- Matplotlib (consistency with data figures, fully scripted) or TikZ (when the diagram lives in the LaTeX source).
  No generative images.
- Same family, sizes and colour meanings as data figures; model colours appear in a diagram only when the diagram
  refers to a model. See `references/diagrams.md`.

## 7. Notation (identical in figures, captions and text)
| Concept | Write |
|---|---|
| Predictors | B1, B2, H1, H2 (upright, no subscripts); comparisons "#2 B2 → H2" only where numbered comparisons are used |
| Number of rules | *k* (italic) |
| Violation probability units | pts (percentage points) |
| Encompassing coefficient | β (H2 given B2) |
| Noise-free variance explained | R²_true in text, "noise-free variance explained (%)" on axes |
| Models | Llama-3.1-8B, Gemma-2-2B, Gemma-2-9B (short: Llama, Gemma-2B, Gemma-9B when space is tight, consistently within a figure) |
| Factors | Position, Increasing *k*, Companion, Task (capitalised as names of the four contrasts) |

## 8. Export
- PDF (vector, TrueType fonts embedded: `pdf.fonttype = 42`) for the paper; PNG at 300 dpi for review and the web.
- White background (not transparent). Exact printed width: build at the target width and check the exported size
  (`scripts/check_figure.py`); `bbox_inches="tight"` is allowed only if the checked width still equals the target.
- File names: `fig<N>_<slug>.pdf/png` for main text, `figA<N>_<slug>` for the appendix; one script per figure with
  the caption draft as its docstring.
