"""How much of the context-averaged effect and of the probe's context-averaged advantage the adaptation-required subset
holds (TRAIN, exploratory). Derived from the saved full and subset tables: share = (mean x cells) of the subset over
(mean x cells) of all cells. Point estimates only.
  .venv/bin/python pilots/results_page_v2/explain_adapt_shares.py
Writes tables/explain_adapt_subset_share_train[_tbl].csv
"""
from pathlib import Path
import pandas as pd
T = Path(__file__).resolve().parent / "tables"
for suf in ("_tbl", ""):
    full = pd.read_csv(T / f"explain_g_train_corrected{suf}.csv")
    rows = []
    for tag in ("adapt00", "adapt05", "adapt10", "adaptrest05"):
        p = T / f"explain_g_train_corrected{suf}_{tag}.csv"
        if not p.exists():
            continue
        sub = pd.read_csv(p)
        for g in ("llama", "gemma2b", "gemma9b"):
            def mass(d, q):
                r = d[(d.generator == g) & (d.component == "persistent") & (d.block == "none") & (d.quantity == q)].iloc[0]
                return r.est * r.n_cells, int(r.n_cells)
            (fs, nf), (ss, ns) = mass(full, "signal_x1e3"), mass(sub, "signal_x1e3")
            (fe, _), (se, _) = mass(full, "edge_x1e3"), mass(sub, "edge_x1e3")
            rows += [dict(split="train", generator=g, subset=tag, quantity="cells", est=ns), dict(split="train", generator=g, subset=tag, quantity="share_of_cells", est=ns / nf),
                     dict(split="train", generator=g, subset=tag, quantity="share_of_effect", est=ss / fs), dict(split="train", generator=g, subset=tag, quantity="share_of_advantage", est=se / fe)]
    pd.DataFrame(rows).to_csv(T / f"explain_adapt_subset_share_train{suf}.csv", index=False)
    print(suf or "(registered)", len(rows))
