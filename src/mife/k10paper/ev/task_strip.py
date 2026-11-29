"""Lead task figure: for each rule type, every exact rule's violation rate under each of its pool's 3 tasks
(averaged over all of that rule's prompts on TEST), with the 3 tasks of the same rule joined by a line.
Writes figures/e2_task_strip.png and tables/task_rule_rates.csv."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ...config import ROOT  # noqa: E402
from .. import kdata  # noqa: E402
from .common import GEN_LABEL, GENS, short_type  # noqa: E402
from .figures import BASE, GRID, INK2, MUTED, _save, _types  # noqa: E402
from .paths import EVAL_DIR, SPLIT  # noqa: E402

FAMC = {"ANALYTICAL": "#2563EB", "CREATIVE": "#C2410C", "INFO": "#0E9F8E", "PERSUASIVE": "#7C3AED",
        "PRACTICAL": "#B7791F", "TRANSFORM": "#BE185D"}


def run():
    fam = pd.read_csv(ROOT / "configs" / "task_families_v1.csv").set_index("task_key")["family"]
    rows = []
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT).merge(kdata.prompts(SPLIT)[["prompt_id", "group_id", "task_key"]], on="prompt_id")
        x = L.groupby(["group_id", "rule_id", "type_id", "task_key"]).agg(v=("v", "sum"), n=("n", "sum")).reset_index()
        x["rate"] = 100 * x.v / x.n
        x["family"] = x.task_key.map(fam)
        x["generator"] = gen
        rows.append(x)
    D = pd.concat(rows)
    D.to_csv(EVAL_DIR / "tables" / "task_rule_rates.csv", index=False)
    rng = D.groupby(["generator", "type_id", "rule_id"]).rate.agg(lambda r: r.max() - r.min()).rename("range").reset_index()
    types = _types(D)
    # order rows by median within-rule range (average over the two models), largest first
    order = rng.groupby("type_id").range.median().reindex(types).sort_values(ascending=True).index.tolist()
    fig, axes = plt.subplots(1, len(GENS), figsize=(7 * len(GENS), 7.4), constrained_layout=True, sharey=True)
    for ax, gen in zip(np.atleast_1d(axes), GENS):
        d = D[D.generator == gen]
        for yi, t in enumerate(order):
            s = d[d.type_id == t]
            rules = sorted(s.rule_id.unique())
            for j, rid in enumerate(rules):
                r = s[s.rule_id == rid].sort_values("rate")
                yy = yi + (j - (len(rules) - 1) / 2) * (0.7 / max(len(rules), 1))
                ax.plot([r.rate.min(), r.rate.max()], [yy, yy], color=BASE, lw=1.1, zorder=1)
                ax.scatter(r.rate, [yy] * len(r), s=16, c=[FAMC.get(f, "#888") for f in r.family], zorder=2, linewidths=0)
            med = rng[(rng.generator == gen) & (rng.type_id == t)].range.median()
            ax.text(101, yi, f"{med:.0f}", va="center", fontsize=8, color=INK2)
        ax.set_yticks(range(len(order)), [short_type(t) for t in order])
        ax.invert_yaxis()
        ax.set_xlim(-2, 100)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlabel("violation rate of that exact rule under one task (%)")
        ax.set_title(f"{'ABC'[GENS.index(gen)]}. {GEN_LABEL[gen]}", loc="left")
        ax.text(101, -1.0, "median\nrange", fontsize=7.5, color=MUTED, va="bottom")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f.title()) for f, c in FAMC.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.04),
               title="task family", title_fontsize=8.5)
    return _save(fig, "e2_task_strip"), rng


if __name__ == "__main__":
    p, rng = run()
    print(p)
    print(rng.groupby(["generator"]).range.median().round(1))
    print(rng.groupby(["type_id", "generator"]).range.median().unstack().round(0).sort_values("llama"))
