"""Shared loader for the paper's figure scripts. Reads saved tables only, through the research master's resolver.

Run every figure script from the repository root with .venv-paper/bin/python.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_master"))
sys.path.insert(0, str(ROOT / ".claude/skills/acl-paper-authoring/scripts"))
import acl_figure as af  # noqa: E402
import build_lib as B  # noqa: E402

fk = af.fk
GENS = B.GENS
OUT = ROOT / "paper_acl/latex/figures"
_, _CLAIMS = B.load()
_BY = {c["id"]: c for c in _CLAIMS}
INK, MUTED = fk.C["ink"], fk.C["muted"]
TEXT_GREY = "#8A8F98"      # text baseline
DODGE = 0.24


def val(cid, i, scale=1.0):
    """{model: (est, lo, hi)} for value i of claim cid, as resolved from its saved table."""
    v = _BY[cid]["values"][i]
    return {g: tuple(None if x is None else x * scale for x in t) for g, t in B.resolve(v).items()}


def rows_by_model(ax, items, labels, filled=None, ms=None, group_gap=0.0):
    """Forest rows: items = list of {model: (est, lo, hi)}; one y row per item, models dodged within the row."""
    n = len(items)
    for r, it in enumerate(items):
        y0 = n - 1 - r
        for j, g in enumerate(GENS):
            est, lo, hi = it[g]
            f = True if filled is None else filled[r]
            fk.dot_ci(ax, est, lo if lo is not None else est, hi if hi is not None else est, y0 + (1 - j) * DODGE, model=g, filled=f, ms=ms)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels[::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis="y", length=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    return af.save(fig, str(OUT / name))


def clean(ax, axis="x"):
    """House look of the earlier paper figures: light guide lines along the value axis, nothing else added."""
    ax.grid(axis=axis, color=fk.C["grid"], lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def model_rows(ax, items, labels, before=None, step=0.26):
    """One row per item, one marker per model. items: {model: (est, lo, hi)} drawn filled with its interval.
    before (optional, same shape): drawn open without an interval and joined to the estimate by a grey line."""
    n = len(items)
    for r, it in enumerate(items):
        for j, g in enumerate(GENS):
            y = r + (j - 1) * step
            e, lo, hi = it[g]
            if before is not None:
                b = before[r][g][0]
                ax.plot([b, e], [y, y], color="#C9CCD6", lw=1.6, solid_capstyle="round", zorder=1)
                ax.plot([b], [y], marker=MARK[g], ms=fk.T["lines"]["marker_size_pt"], mfc="white",
                        mec=fk.model_color(g, text=True), mew=1.0, zorder=2)
            fk.dot_ci(ax, e, lo, hi, y, model=g, marker=MARK[g])
    ax.set_yticks(range(n), labels)
    ax.set_ylim(n - 0.45, -0.55)
    ax.tick_params(axis="y", length=0)
    clean(ax)


MARK = {"llama": "o", "gemma2b": "s", "gemma9b": "D"}   # shape as well as colour, so models survive greyscale


def legend(fig, extra=None):
    """Model legend with each model's marker shape, above the panels."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=fk.model_color(g), marker=MARK[g], lw=1.1, ms=3.6) for g in GENS]
    names = [fk.MODEL_SHORT[g] for g in GENS]
    for hh, ll in (extra or []):
        h.append(hh); names.append(ll)
    return fig.legend(h, names, ncol=len(h), loc="outside upper center", frameon=False, handletextpad=0.3, columnspacing=1.1)


# ---------------------------------------------------------------- stacked-bar language of the K10 master results
import pandas as pd  # noqa: E402

COL = {"text": "#7d8797", "probe": "#0b6e6e", "none": "#e9ecef", "ink": "#1b2430", "mute": "#5c6675",
       "avg": "#1f3a5f", "dep": "#b9812c", "count": "#4f7cac", "slot": "#86bcc4", "companions": "#d9a441",
       "arrangement": "#c8553d", "light_avg": "#8693ab", "light_dep": "#d8b98a"}
P = ROOT / "pilots/results_page_v2/tables"
BF = ROOT / "pilots/behaviour_factors/tables"


def row(file, **where):
    """One row of a saved table -> (est, lo, hi). Raises unless exactly one row matches."""
    d = pd.read_csv(file) if not isinstance(file, pd.DataFrame) else file
    for c, v in where.items():
        d = d[d[c].astype(str) == str(v)]
    assert len(d) == 1, (file if not isinstance(file, pd.DataFrame) else "frame", where, len(d))
    r = d.iloc[0]
    return float(r.est), float(r.lo), float(r.hi)


def seg(ax, y, x0, w, color, h=0.62, label=None, light=True, fs=7, hatch=None, min_label=None):
    """One segment of a stacked horizontal bar, with an optional centred label when it is wide enough."""
    ax.barh(y, w, left=x0, height=h, color=color, edgecolor="white", linewidth=0.4, hatch=hatch, zorder=2)
    if label is not None and (min_label is None or abs(w) >= min_label):
        ax.text(x0 + w / 2, y, label, ha="center", va="center", fontsize=fs, color="#dfe3ea" if light else COL["ink"], zorder=3)
    return x0 + w


def bare(ax, xlim, xticks=None, pct=False):
    """Axis furniture of the stacked charts: no frame, light value guides, ticks at the bottom only."""
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(*xlim)
    if xticks is not None:
        ax.set_xticks(xticks, [f"{t:g}%" for t in xticks] if pct else [f"{t:g}" for t in xticks])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=fk.C["grid"], lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def key(fig, items, **kw):
    """Legend of colour patches above the panels. items: (colour, label) or (colour, label, hatch)."""
    from matplotlib.patches import Patch
    h = [Patch(facecolor=i[0], edgecolor="white" if len(i) < 3 else COL["ink"], hatch=i[2] if len(i) > 2 else None, linewidth=0.3) for i in items]
    return fig.legend(h, [i[1] for i in items], loc="outside upper center", ncol=kw.pop("ncol", len(items)), frameon=False,
                      handlelength=1.0, handleheight=0.9, handletextpad=0.4, columnspacing=1.2, **kw)
