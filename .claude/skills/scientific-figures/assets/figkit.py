"""figkit: style, identity and a few flexible helpers for K10 paper figures.

Tokens come from ../FIGURE_DESIGN.md (YAML front matter); nothing visual is hard-coded here. Helpers are thin and
optional: use plain Matplotlib whenever a figure needs something they do not do.

    import sys; sys.path.insert(0, "<skill>/assets")
    import figkit as fk
    fk.apply_style()
    fig, axes = fk.new_figure("full", ncols=3, height="s", width_ratios=[1, 1, 1.3])
    fk.dot_ci(ax, est, lo, hi, y, model="llama", filled=True)
    fk.save(fig, "outputs/fig5_probes")      # PDF + PNG, white background, then runs the checks
"""
from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml

SKILL = Path(__file__).resolve().parents[1]
T = yaml.safe_load((SKILL / "FIGURE_DESIGN.md").read_text().split("---")[1])

PT = 1 / 72  # inches per point
MODELS = ["llama", "gemma2b", "gemma9b"]
MODEL_LABEL = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
MODEL_SHORT = {"llama": "Llama", "gemma2b": "Gemma-2B", "gemma9b": "Gemma-9B"}
FIXED_TYPES = ["change_case:english_capital", "change_case:english_lowercase", "detectable_format:title",
               "punctuation:no_comma", "startend:quotation"]
FACTORS = {"position": "Position", "append": "Increasing $k$", "companion": "Companion", "task": "Task"}
C = T["colors"]
WIDTH = {"full": T["venue"]["text_width_in"], "half": T["venue"]["half_width_in"],
         "three_quarter": T["venue"]["three_quarter_width_in"]}


def apply_style():
    ty, ln = T["typography"], T["lines"]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ty["family"], "mathtext.fontset": "custom",
        "mathtext.rm": ty["family"][0], "mathtext.it": f"{ty['family'][0]}:italic", "mathtext.bf": f"{ty['family'][0]}:bold", "mathtext.cal": ty["family"][0], "mathtext.sf": ty["family"][0],
        "font.size": ty["base_pt"], "axes.labelsize": ty["base_pt"], "axes.titlesize": ty["base_pt"],
        "axes.titleweight": ty["title_weight"], "axes.titlelocation": "left", "legend.fontsize": ty["base_pt"],
        "xtick.labelsize": ty["tick_pt"], "ytick.labelsize": ty["tick_pt"],
        "axes.linewidth": ln["axes_pt"], "xtick.major.width": ln["axes_pt"], "ytick.major.width": ln["axes_pt"],
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "lines.linewidth": ln["data_pt"], "lines.markersize": ln["marker_size_pt"], "lines.markeredgewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"],
        "text.color": C["ink"], "xtick.color": C["ink"], "ytick.color": C["ink"],
        "axes.grid": False, "grid.color": C["grid"], "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.columnspacing": 1.2, "legend.handletextpad": 0.4,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": T["export"]["png_dpi"],
        "pdf.fonttype": T["export"]["pdf_fonttype"], "ps.fonttype": 42, "axes.unicode_minus": True,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    })


# ---------------------------------------------------------------- identity
def model_color(model, text=False):
    return C["models_text" if text else "models"][model]


def predictor_style(pred, model):
    """Marker style for a predictor within a model: B open, H filled, '1' square, '2' circle."""
    p = T["predictors"][pred]
    col = model_color(model)
    return dict(marker=p["marker"], color=col, markerfacecolor=col if p["fill"] == "filled" else "white",
                markeredgecolor=col if p["fill"] == "filled" else model_color(model, text=True))


def split_style(split):
    return dict(T["splits"][split])


def type_order(types):
    ts = sorted(set(types))
    return [t for t in FIXED_TYPES if t in ts] + [t for t in ts if t not in FIXED_TYPES]


def short_type(t):
    return t.split(":")[-1].replace("_", " ")


# ---------------------------------------------------------------- figure and panels
def new_figure(width="full", nrows=1, ncols=1, height="s", width_ratios=None, height_ratios=None, extra_h_in=0.55, **kw):
    """Figure at the printed width. Height = rows × panel height (token) + room for labels/legend (extra_h_in)."""
    w = WIDTH.get(width, width) if isinstance(width, str) else float(width)
    ph = T["panel_height_in"][height] if isinstance(height, str) else float(height)
    h = nrows * ph + extra_h_in + (nrows - 1) * T["spacing"]["panel_gap_in"]
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), squeeze=False,
                             gridspec_kw=dict(width_ratios=width_ratios, height_ratios=height_ratios), **kw)
    return fig, (axes[0, 0] if nrows == ncols == 1 else axes.ravel() if 1 in (nrows, ncols) else axes)


def panel_label(ax, letter, x=-0.02, y=1.02):
    ty = T["typography"]
    ax.text(x, y, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=ty["panel_label_pt"],
            fontweight=ty["panel_label_weight"])


def ref_line(ax, value, orient="v", label=None, label_pos=0.98):
    kw = dict(color=C["reference"], linestyle=(0, (3, 2)), linewidth=T["lines"]["thin_pt"], zorder=0.5)
    (ax.axvline if orient == "v" else ax.axhline)(value, **kw)
    if label:
        if orient == "v":
            ax.text(value, label_pos, f" {label}", transform=ax.get_xaxis_transform(), color=C["muted"],
                    fontsize=T["typography"]["small_pt"], ha="left", va="top")
        else:
            ax.text(label_pos, value, f"{label} ", transform=ax.get_yaxis_transform(), color=C["muted"],
                    fontsize=T["typography"]["small_pt"], ha="right", va="bottom")


def dot_ci(ax, est, lo, hi, pos, model=None, color=None, filled=True, marker="o", orient="h", ms=None, zorder=3, label=None):
    """One estimate with its interval. orient='h': estimate on x, category at y=pos (forest plot)."""
    col = color or model_color(model)
    edge = col if filled else (model_color(model, text=True) if model else col)
    ms = ms or T["lines"]["marker_size_pt"]
    kw = dict(fmt=marker, color=col, ms=ms, mfc=col if filled else "white", mec=edge, mew=0.7 if not filled else 0.5,
              elinewidth=T["lines"]["thin_pt"] + 0.2, capsize=0, zorder=zorder, label=label)
    if orient == "h":
        return ax.errorbar(est, pos, xerr=[[est - lo], [hi - est]], **kw)
    return ax.errorbar(pos, est, yerr=[[est - lo], [hi - est]], **kw)


def forest(ax, rows, value="est", lo="lo", hi="hi", by="model", sig=None, order=None, offset=None, null=0.0, labels=None):
    """Horizontal dot plot: one row per category in `order`, one dodged dot per `by` value (models by default).
    rows: DataFrame with columns category, by, est, lo, hi (+ optional bool column `sig` for filled/open)."""
    order = order or list(dict.fromkeys(rows["category"]))
    groups = [g for g in MODELS if g in set(rows[by])] if by == "model" else list(dict.fromkeys(rows[by]))
    off = offset if offset is not None else T["spacing"]["model_offset"]
    for gi, g in enumerate(groups):
        d = rows[rows[by] == g].set_index("category").reindex(order)
        for yi, (_, r) in enumerate(d.iterrows()):
            if np.isnan(r[value]):
                continue
            filled = True if sig is None else bool(r[sig])
            dot_ci(ax, r[value], r[lo], r[hi], yi + (gi - (len(groups) - 1) / 2) * off,
                   model=g if by == "model" else None, filled=filled)
    if null is not None:
        ref_line(ax, null, "v")
    ax.set_yticks(range(len(order)), labels or order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    return order


def band(ax, x, y, lo, hi, model=None, color=None, split="test", label=None, marker="o"):
    col = color or model_color(model)
    s = split_style(split)
    if split == "test":
        ax.fill_between(x, lo, hi, color=col, alpha=T["lines"]["band_alpha"], lw=0)
    ax.plot(x, y, color=col, linestyle=s["linestyle"], alpha=s["alpha"], marker=marker if split == "test" else None, label=label)


def model_legend(fig_or_ax, models=MODELS, short=False, extra=None, **kw):
    """Model legend. On a figure: one row above the panels, inside the canvas (constrained layout 'outside upper
    center'), so the exported page keeps its exact width. extra: list of (handle, label) appended after the models,
    e.g. filled/open marker keys."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=model_color(m), marker="o", lw=1.1, ms=3.2) for m in models]
    names = [(MODEL_SHORT if short else MODEL_LABEL)[m] for m in models]
    for hh, ll in (extra or []):
        h.append(hh); names.append(ll)
    if hasattr(fig_or_ax, "add_subplot"):
        kw.setdefault("loc", "outside upper center")
        return fig_or_ax.legend(h, names, ncol=len(h), **kw)
    return fig_or_ax.legend(h, names, **kw)


def sig_keys(label_sig="significant", label_ns="not significant"):
    """Proxy handles for filled (significant) vs open (not significant) markers."""
    from matplotlib.lines import Line2D
    return [(Line2D([], [], marker="o", lw=0, ms=3.2, color=C["ink"]), label_sig),
            (Line2D([], [], marker="o", lw=0, ms=3.2, mfc="white", mec=C["ink"], mew=0.7), label_ns)]


# ---------------------------------------------------------------- checks and export
def check_figure(fig, min_pt=None, tight=True):
    """Mechanical checks on a drawn figure: text too small, overlapping text, and (when not saving with a tight
    bounding box) text outside the figure. Still inspect the PNG at print size: these checks cannot judge meaning."""
    min_pt = min_pt or T["typography"]["small_pt"]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    hidden = set()  # tick labels matplotlib keeps but does not draw (their tick lies outside the axis limits)
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo_, hi_ = min(lim), max(lim)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo_ - 1e-9 <= tick.get_loc() <= hi_ + 1e-9):
                    hidden.update({id(tick.label1), id(tick.label2)})
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    problems = []
    boxes = []
    for t in texts:
        if t.get_fontsize() < min_pt - 1e-6:
            problems.append(f"text below {min_pt} pt: {t.get_text()[:30]!r} ({t.get_fontsize():.1f} pt)")
        bb = t.get_window_extent(r)
        if not tight and (bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1):
            problems.append(f"text outside figure: {t.get_text()[:30]!r}")
        boxes.append((t, bb))
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            ov = max(0, min(b1.x1, b2.x1) - max(b1.x0, b2.x0)) * max(0, min(b1.y1, b2.y1) - max(b1.y0, b2.y0))
            if ov > 0.15 * min(b1.width * b1.height, b2.width * b2.height):
                problems.append(f"overlapping text: {t1.get_text()[:25]!r} / {t2.get_text()[:25]!r}")
    return problems


def save(fig, stem, check=True, tight=False):
    """Export PDF + PNG with white background. tight=True trims whitespace; the checker then verifies printed width."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if check:
        for p in check_figure(fig, tight=tight):
            warnings.warn(p)
    target_w = fig.get_figwidth()
    for ext in T["export"]["formats"]:
        fig.savefig(stem.with_suffix(f".{ext}"), bbox_inches="tight" if tight else None, pad_inches=0.015)
    return {"target_width_in": target_w, "files": [str(stem.with_suffix(f".{e}")) for e in T["export"]["formats"]]}
