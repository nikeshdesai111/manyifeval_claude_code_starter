"""Rule verification for the difficulty main build (frozen checkers difficulty-checkers-v1; no outcome-based exclusions).

One row per response x included rule, in the schema of K10's pilots/high_k/code/verify.py adapted to the difficulty
build. Gemma responses are cut at the first "<end_of_turn>" (generation already stops there; the cut is a safety net
and is flagged per row). Raw generation shards are never modified.

TEST discipline: only TRAIN responses are read by default. TEST responses are read only with --split test, which is
for use after a TEST prespec is frozen and Nicky has said "go" (CLAUDE.md test-set discipline).

    PYTHONPATH=src:.pydeps python -m mife.difficulty.verifymain --steps gemma2b                     # main set, TRAIN
    PYTHONPATH=src:.pydeps python -m mife.difficulty.verifymain --steps llama --gens data/difficulty/main/betty_steps
    PYTHONPATH=src:.pydeps python -m mife.difficulty.verifymain --steps --test-expansion gemma9b --split test   # later

Inputs: <inputs>/prompts.parquet + prompt_rules.parquet (mainbuild); generations fetched from Betty to
<gens>/generations/<model>/shard_*.parquet (difficulty_main_stage.sh fetch). Output:
<gens>/verification/<model>_<split>.parquet and a summary JSON next to it (checker version, counts, file hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from . import checkers as C
from . import mainbuild as MB

EOT = "<end_of_turn>"
GEN_COLS = ["response_id", "prompt_id", "sample_index", "response_text", "n_output_tokens", "hit_max_tokens"]
_R: dict = {}
_META: dict = {}
_CUT: str | None = None


def default_gens(steps: bool, expansion: bool) -> str:
    base = "data/difficulty/main/" + ("betty_steps" if steps else "betty")
    return base + ("_testexp" if expansion else "")


def _init(rules: dict, meta: dict, cut: str | None) -> None:
    global _R, _META, _CUT
    _R, _META, _CUT = rules, meta, cut


def verify_frame(G: pd.DataFrame, rules: dict, meta: dict, cut: str | None) -> pd.DataFrame:
    """Check every included rule of every response in G (columns GEN_COLS). rules: prompt_id -> list of rule dicts
    sorted by position; meta: prompt_id -> prompt-level fields. Pure function (used by the tests)."""
    rows = []
    for g in G.itertuples(index=False):
        raw = g.response_text if isinstance(g.response_text, str) else ""
        text, cut_here = (raw.split(cut, 1)[0], cut in raw) if cut else (raw, False)
        m = meta[g.prompt_id]
        for r in rules[g.prompt_id]:
            res = C.check(r["type_id"], text, json.loads(r["kwargs_json"]))
            rows.append({"response_id": g.response_id, "prompt_id": g.prompt_id, "sample_index": int(g.sample_index),
                         "seed_id": m["seed_id"], "split": m["split"], "domain": m["domain"],
                         "task_type": m["task_type"], "task_id": m["task_id"], "mechanism": m["mechanism"],
                         "task_level": m["task_level"], "config_id": m["config_id"], "subset_id": m["subset_id"],
                         "chain_index": int(m["chain_index"]), "coa_row": int(m["coa_row"]), "k": int(r["k"]),
                         "position": int(r["position"]), "rule_id": r["rule_id"], "type_id": r["type_id"],
                         "category": r["category"], "level": r["level"], "passed": bool(res.passed),
                         "detail": res.detail, "n_output_tokens": int(g.n_output_tokens),
                         "hit_max_tokens": bool(g.hit_max_tokens), "empty_response": not text.strip(),
                         "eot_cut": bool(cut_here), "checker_version": C.CHECKER_VERSION})
    return pd.DataFrame(rows)


def _one(path: str) -> pd.DataFrame:
    G = pd.read_parquet(path, columns=GEN_COLS)
    G = G[G.prompt_id.isin(_META)]
    return verify_frame(G, _R, _META, _CUT)


def run(model: str, inputs: Path, gens: Path, split: str, workers: int = 8) -> dict:
    P = pd.read_parquet(inputs / "prompts.parquet")
    P = P[P.split == split]
    if P.empty:
        raise SystemExit(f"no {split} prompts in {inputs}")
    cols = ["prompt_id", "seed_id", "split", "domain", "task_type", "task_id", "mechanism", "task_level", "config_id",
            "subset_id", "chain_index", "coa_row"]
    meta = {r["prompt_id"]: r for r in P[cols].to_dict("records")}
    R = pd.read_parquet(inputs / "prompt_rules.parquet")
    R = R[R.prompt_id.isin(meta)].sort_values(["prompt_id", "position"])
    rules = {p: d.to_dict("records") for p, d in R.groupby("prompt_id", sort=False)}
    shards = sorted(str(p) for p in (gens / "generations" / model).glob("shard_*.parquet"))
    if not shards:
        raise SystemExit(f"no shards under {gens / 'generations' / model}")
    cut = EOT if model.startswith("gemma") else None
    with Pool(workers, initializer=_init, initargs=(rules, meta, cut)) as pool:
        parts = [d for d in pool.map(_one, shards) if len(d)]
    V = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if V.empty:
        raise SystemExit(f"no {split} responses found for {model}")
    dup = V.duplicated(["response_id", "position"]).sum()
    if dup:   # a (prompt, sample) generated twice (e.g. a resubmitted chunk): keep the first, report it
        V = V.drop_duplicates(["response_id", "position"]).reset_index(drop=True)
    out = gens / "verification"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{model}_{split}.parquet"
    V.to_parquet(f)
    n_resp = V.response_id.nunique()
    expected = len(meta) * MB.N_SAMPLES
    summ = {"model": model, "split": split, "inputs": str(inputs), "generations": str(gens),
            "checker_version": C.CHECKER_VERSION, "n_shards": len(shards), "n_responses": int(n_resp),
            "expected_responses": int(expected), "complete": bool(n_resp == expected), "n_rows": int(len(V)),
            "duplicates_dropped": int(dup), "violation_rate": round(float(1 - V.passed.mean()), 4),
            "empty_responses": int(V.drop_duplicates("response_id").empty_response.sum()),
            "hit_max_tokens": int(V.drop_duplicates("response_id").hit_max_tokens.sum()),
            "eot_cut": int(V.drop_duplicates("response_id").eot_cut.sum()),
            "verification_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            "prompts_sha256": hashlib.sha256((inputs / "prompts.parquet").read_bytes()).hexdigest()}
    if split == "train":   # TEST rates are not printed or summarised by type before the TEST prespec
        summ["violation_by_type"] = V.groupby("type_id").passed.apply(lambda s: round(float(1 - s.mean()), 4)).to_dict()
    (out / f"{model}_{split}_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("model", "split", "n_responses", "expected_responses", "complete",
                                           "n_rows", "duplicates_dropped", "empty_responses", "hit_max_tokens")}))
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["gemma2b", "llama", "gemma9b"])
    ap.add_argument("--steps", action="store_true", help="step-task rebuild inputs (inputs_steps*)")
    ap.add_argument("--test-expansion", action="store_true", help="the TEST all-subsets input set")
    ap.add_argument("--split", choices=["train", "test"], default="train",
                    help="test only after the TEST prespec is frozen and Nicky has said go")
    ap.add_argument("--gens", default=None, help="folder holding generations/<model>/ (default: the Betty fetch folder)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.steps:
        MB.use_steps()
    if a.test_expansion:
        MB.use_expansion()
        if a.split != "test":
            raise SystemExit("the expansion set is TEST only: pass --split test (only after the TEST prespec and 'go')")
    gens = MB.ROOT / (a.gens or default_gens(a.steps, a.test_expansion))
    run(a.model, MB.out_dir(False), gens, a.split, a.workers)


if __name__ == "__main__":
    main()
