"""Shared visual language of the four main figures (blueprint section 5, storyboard).

Teal = the component averaged over the other factor (task-general in Fig. 2, context-averaged in Fig. 4);
violet = the component that varies with it (task-specific, context-dependent); grey = not captured.
Reads saved tables only.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".claude/skills/acl-paper-authoring/scripts"))
import acl_figure as af  # noqa: E402

fk = af.fk
plt.rcParams["figure.constrained_layout.use"] = False      # the main figures place their axes explicitly
GENS = ["llama", "gemma2b", "gemma9b"]
NAME = {"llama": "Llama", "gemma2b": "Gemma-2B", "gemma9b": "Gemma-9B"}
PAL = {"gen": "#075653", "spec": "#7653A5", "none": "#DDE1E5", "text": "#566371", "probe": "#075653",
       "natural": "#365E8D", "incr": "#C28B32", "ink": "#202733", "guide": "#D9DDE2", "mute": "#596574",
       "on": "#F5FAF9", "gen_bg": "#E9F4F2", "spec_bg": "#F0EBF7", "src_bg": "#F1F3F5"}
P = ROOT / "pilots/results_page_v2/tables"
BF = ROOT / "pilots/behaviour_factors/tables"
DER = ROOT / "paper_acl/derived/tables"
OUT = ROOT / "paper_acl/latex/figures"
FS, FS_S, FS_H = 8.0, 7.0, 9.0
_cache = {}


def table(path):
    if path not in _cache:
        _cache[path] = pd.read_csv(path)
    return _cache[path]


def row(path, **where):
    """(est, lo, hi) of exactly one row of a saved table."""
    d = table(path)
    for c, v in where.items():
        d = d[d[c].astype(str) == str(v)]
    assert len(d) == 1, (path, where, len(d))
    r = d.iloc[0]
    return float(r.est), float(r.lo), float(r.hi)


def bare(ax, guides=True):
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(PAL["mute"]); ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="y", length=0, labelsize=FS)
    ax.tick_params(axis="x", length=2, labelsize=FS_S, colors=PAL["mute"], width=0.6)
    if guides:
        ax.grid(axis="x", color=PAL["guide"], lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def zero(ax):
    ax.axvline(0, color=PAL["ink"], lw=0.7, zorder=1)


def strip(ax, source, sub, top, top_sub, bot, bot_sub, note=None):
    """Conceptual split: one neutral source box forking (plain lines, no arrowheads) into two branch boxes."""
    ax.set_xlim(0, 100); ax.set_ylim(0, 10); ax.axis("off")
    ax.add_patch(Rectangle((0, 1.2), 36, 7.6, fc=PAL["src_bg"], ec=PAL["guide"], lw=0.6))
    ax.text(1.5, 7.2, source, fontsize=FS_H, fontweight="bold", color=PAL["ink"], va="center")
    ax.text(1.5, 3.4, sub, fontsize=FS_S, color=PAL["mute"], va="center", linespacing=1.25)
    ax.plot([36, 39.5, 39.5, 43], [5, 5, 7.6, 7.6], color=PAL["text"], lw=1.0, solid_capstyle="butt")
    ax.plot([39.5, 39.5, 43], [5, 2.4, 2.4], color=PAL["text"], lw=1.0, solid_capstyle="butt")
    for y, key, head, body in ((5.3, "gen", top, top_sub), (0.1, "spec", bot, bot_sub)):
        ax.add_patch(Rectangle((43, y), 57, 4.6, fc=PAL[key + "_bg"], ec="none"))
        ax.add_patch(Rectangle((43, y), 0.9, 4.6, fc=PAL[key], ec="none"))
        ax.text(45, y + 2.3, head, fontsize=FS_H, fontweight="bold", color=PAL[key], va="center")
        ax.text(65.5, y + 2.3, body, fontsize=FS_S, color=PAL["ink"], va="center", linespacing=1.2)
    if note:
        ax.text(1.5, -0.6, note, fontsize=FS_S, color=PAL["mute"], va="top", style="italic")


def panel_title(ax, letter, title, x=0.0, y=1.02, dx=0.045):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=PAL["ink"], va="bottom")
    ax.text(x + dx, y, title, transform=ax.transAxes, fontsize=FS_H, fontweight="bold", color=PAL["ink"], va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    return af.save(fig, str(OUT / name))
