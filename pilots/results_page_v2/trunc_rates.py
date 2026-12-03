"""Share of responses that hit the 2,048-token limit, per response and per response x rule check, overall and by k.

    for s in train test; do MIFE_K10_SPLIT=$s PYTHONPATH=src:pilots/results_page_v2 \
        .venv/bin/python pilots/results_page_v2/trunc_rates.py; done

Writes tables/trunc_rates_{split}.csv. Descriptive (no test). The completion pass's
`share_truncated_responses_pct` (tables/comp_trunc_*.csv) averages over response x rule rows, so prompts with more
rules count more; this table also gives the per-response share, which is what "share of responses" means.
"""
import os
from pathlib import Path

import pandas as pd

from completion_b import responses_full

HERE = Path(__file__).resolve().parent
split = os.environ.get("MIFE_K10_SPLIT", "train")
rows = []
for g in ("llama", "gemma2b", "gemma9b"):
    V = responses_full(g, split)
    R = V.drop_duplicates(["prompt_id", "sample_index"])
    rows.append(dict(split=split, generator=g, unit="response", k="all", pct=100 * R.hit_max_tokens.mean(), n=len(R)))
    rows.append(dict(split=split, generator=g, unit="response_x_rule", k="all", pct=100 * V.hit_max_tokens.mean(), n=len(V)))
    for k, d in R.groupby("k"):
        rows.append(dict(split=split, generator=g, unit="response", k=str(k), pct=100 * d.hit_max_tokens.mean(), n=len(d)))
out = pd.DataFrame(rows)
ref = pd.read_csv(HERE / "tables" / f"comp_trunc_{split}.csv").query("quantity == 'share_truncated_responses_pct'")
for g in ("llama", "gemma2b", "gemma9b"):  # the row-weighted share must equal the completion pass's saved value
    a = out[(out.generator == g) & (out.unit == "response_x_rule")].pct.iloc[0]
    assert abs(a - ref[ref.generator == g].est.iloc[0]) < 1e-9, g
out.to_csv(HERE / "tables" / f"trunc_rates_{split}.csv", index=False)
print(out[out.k.isin(["all", "1", "10"])].round(3).to_string(index=False))
