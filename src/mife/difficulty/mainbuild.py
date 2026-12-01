"""Main difficulty-controlled build, variant (a) (docs/amendment_main_build_2026-11-29.md): the K10 structure
(pilots/high_k/PRESPEC.md, pilots/high_k/code/build.py) without K10's TEST all-subsets expansion.

Per seed group: 6 tasks (distractors / reasoning x easy / medium / hard, task_levels_v2b) share one 10-rule pool drawn
from rule_levels_final (10 of 12 types, <= 2 per category, >= 3 per level). Ten cyclic chains of a seeded 10-order give
nested prefixes k = 1..9, plus the full pool at k = 10; K10's orderings (k10/coa.py, copied unchanged from
pilots/high_k/code/coa.py, sha256 b21a2385...): k(k-1) per subset (1 at k = 1), 2,500 configurations per task.
Prompt text, rule-span alignment, tokenization (offsets, rule token spans, refuses truncation at 4,096 with 2,048 new
tokens), per-sample seeds, worklists and build_summary.json follow K10's schema, so K10's generate.py (difficulty copy
with --inputs-dir/--outputs-dir) and features.py run on them unchanged. TRAIN prompts come first in every worklist.

    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild split
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild design --tasks-dir data/difficulty/tasks_main
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild tokenize --model gemma2b   # then llama, gemma9b
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild check
Dry run on synthetic tasks (tests only; never staged): --dry-run writes data/difficulty/main_dryrun/.
Reads no response, label or feature.

TEST all-subsets expansion (added 2026-11-30 at Nicky's request, K10 parity; pilots/high_k/PRESPEC.md "TEST
expansion"): a SEPARATE input set, data/difficulty/main/inputs_testexp/, built only from the frozen main
inputs/pools.jsonl (same pools, chain orders and tasks; no sampling, no judge, no API spend). The frozen main inputs are
not touched. Each TEST pool gets every size-k subset the chains miss (k = 2..8: 35, 110, 200, 242, 200, 110, 35 = 932),
so with the chains all C(10, k) subsets exist at every k (1,023 per pool), with K10's adopted orderings (2k Williams rows;
--test-orderings full|one also available). 9,250 prompts per TEST task, 72 tasks = 666,000 prompts.

    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild expand                              # williams
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild tokenize --test-expansion --model gemma2b   # + llama, gemma9b
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild check --test-expansion
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import catalog as K
from . import checkers as C
from .capability import MODELS
from .k10 import coa as COA
from .sampler import PoolSampler, derive_seed, pair_coverage

ROOT = K.ROOT
VERSION = "difficulty-main-a-2026-11-30"
RUN_NAME = "difficulty_main_a_20261130"
SEED = 2026113001
N_POOL = 10
N_CHUNKS = 32
N_SAMPLES = 5
MAX_MODEL_LEN = 4096
MAX_NEW = 2048
EOT = "<end_of_turn>"
PROMPT_HEADER = "\n\nYour response should follow the instructions below:\n"   # = mife.source.PROMPT_HEADER (K10)
RULES_FINAL = K.CFG / "rule_levels_final.yaml"
RULES_FINAL_SHA = "be5727358792b23eed329f48f972e0be227700ea5d99ae54c2e4f0eb532be0f0"
TASK_KEYS = [(m, l) for m in ("distractors", "reasoning") for l in ("easy", "medium", "hard")]
N_TRAIN, N_TEST = 20, 12
COVERAGE_SEEDS = 400   # sampler seeds tried for pair coverage


INPUTS_NAME = "inputs"            # "inputs_testexp" after use_expansion()
MAIN_INPUTS_NAME = "inputs"       # the main input set that expand reads
EXP_INPUTS_NAME = "inputs_testexp"
EXP_VERSION = "difficulty-main-a-testexp-2026-11-30"
EXP_RUN_NAME = "difficulty_main_a_testexp_20261130"   # distinct run name -> distinct engine and sample seeds
EXP_CHUNKS = 45                   # 666,000 x 5 = 3,330,000 records -> 74,000 per chunk (main: 75,000)

# Step-task rebuild (docs/amendment_main_build_steps_2026-12-01.md): 3 code-controlled reasoning tasks per group at
# 2 / 12 / 20 dependent steps (steptasks.py), distractors removed; the frozen pools, split and chain orders of
# b317022 are reused unchanged (--reuse-pools). Own input sets, version, run names (so own sample seeds) and chunks.
STEP_TASK_KEYS = [("reasoning", "s02"), ("reasoning", "s12"), ("reasoning", "s20")]
STEPS = False


def use_steps() -> None:
    """Switch every stage to the step-task rebuild. Call before use_expansion()."""
    global TASK_KEYS, VERSION, RUN_NAME, INPUTS_NAME, MAIN_INPUTS_NAME, EXP_INPUTS_NAME, N_CHUNKS
    global EXP_VERSION, EXP_RUN_NAME, EXP_CHUNKS, STEPS
    STEPS = True
    TASK_KEYS = list(STEP_TASK_KEYS)
    VERSION, RUN_NAME = "difficulty-main-steps-2026-12-01", "difficulty_main_steps_20261201"
    INPUTS_NAME = MAIN_INPUTS_NAME = "inputs_steps"
    EXP_INPUTS_NAME = "inputs_steps_testexp"
    N_CHUNKS = 16                 # 240,000 x 5 = 1,200,000 records -> 75,000 per chunk (as the frozen build)
    EXP_VERSION, EXP_RUN_NAME = "difficulty-main-steps-testexp-2026-12-01", "difficulty_main_steps_testexp_20261201"
    EXP_CHUNKS = 23               # 333,000 x 5 = 1,665,000 records -> about 72,400 per chunk


def out_dir(dry: bool, name: str | None = None) -> Path:
    return ROOT / "data" / "difficulty" / ("main_dryrun" if dry else "main") / (name or INPUTS_NAME)


def use_expansion() -> None:
    """Switch tokenize/check to the TEST expansion input set (own version, run name and chunk count)."""
    global INPUTS_NAME, VERSION, RUN_NAME, N_CHUNKS
    INPUTS_NAME, VERSION, RUN_NAME, N_CHUNKS = EXP_INPUTS_NAME, EXP_VERSION, EXP_RUN_NAME, EXP_CHUNKS


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def fsha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def use_final_catalog() -> None:
    assert fsha(RULES_FINAL) == RULES_FINAL_SHA, "rule_levels_final.yaml changed"
    K.use_catalog(RULES_FINAL)


# ----------------------------------------------------------------------------------------------- seeds and split

def main_seeds() -> pd.DataFrame:
    S = pd.read_parquet(ROOT / "data" / "difficulty" / "seeds.parquet")
    m = S[(S.role == "seed") & (S.task_type != "comparison")].sort_values("seed_id")
    assert len(m) == 32 and m.groupby("domain").size().eq(4).all() and m.groupby("task_type").size().eq(8).all()
    return m[["seed_id", "domain", "task_type"]].reset_index(drop=True)


def make_split(seeds: pd.DataFrame, seed: int = SEED) -> dict[str, str]:
    """Domain-stratified 20 TRAIN / 12 TEST: 4 domains 3/1 and 4 domains 2/2, every task type 5/3. Seeded search."""
    rng = random.Random(derive_seed(seed, "split"))
    domains = sorted(seeds.domain.unique())
    for _ in range(100000):
        one = set(rng.sample(domains, 4))     # domains with a single TEST seed
        test = []
        for d in domains:
            ids = sorted(seeds[seeds.domain == d].seed_id)
            test += rng.sample(ids, 1 if d in one else 2)
        tt = seeds[seeds.seed_id.isin(test)].task_type.value_counts()
        if len(tt) == 4 and tt.eq(3).all():
            return {s: ("test" if s in test else "train") for s in seeds.seed_id}
    raise RuntimeError("no balanced split")


def split_stage(dry: bool) -> dict:
    seeds = main_seeds()
    split = make_split(seeds)
    df = seeds.assign(split=seeds.seed_id.map(split))
    out = out_dir(dry).parent
    out.mkdir(parents=True, exist_ok=True)
    rec = {"version": VERSION, "seed": SEED, "rule": "domain-stratified 20/12: 4 domains 3/1, 4 domains 2/2; each task "
           "type 5 TRAIN / 3 TEST; seeded rejection search", "split": split,
           "by_domain": {d: g.split.value_counts().to_dict() for d, g in df.groupby("domain")},
           "by_task_type": {t: g.split.value_counts().to_dict() for t, g in df.groupby("task_type")}}
    assert sum(v == "test" for v in split.values()) == N_TEST
    (out / "split.json").write_text(json.dumps(rec, indent=1))
    return rec


# ----------------------------------------------------------------------------------------------- tasks

def synthetic_tasks(seed_id: str) -> list[dict]:
    """Dry-run only: placeholder task texts (clearly synthetic; never used for generation)."""
    rng = random.Random(derive_seed("dryrun-task", seed_id))
    words = "plan budget order team week cost item store friend list check delay price note reply time".split()
    out = []
    for mech, lvl in TASK_KEYS:
        body = " ".join(rng.choice(words) for _ in range(236))
        out.append({"task_id": f"{seed_id}-{mech[:3]}-{lvl[:3] if lvl != 'medium' else 'med'}", "mechanism": mech,
                    "level": lvl, "task_text": f"SYNTHETIC DRY RUN {seed_id} {mech} {lvl}: {body}.", "accepted": True,
                    "synthetic": True})
    return out


def load_tasks(tasks_dir: Path | None, seed_id: str, dry: bool) -> list[dict]:
    if dry:
        return synthetic_tasks(seed_id)
    ts = json.loads((tasks_dir / seed_id / "tasks.json").read_text())
    bad = [t["task_id"] for t in ts if not t.get("accepted")]
    if bad:
        raise SystemExit(f"{seed_id}: tasks not accepted {bad}")
    got = sorted((t["mechanism"], t["level"]) for t in ts)
    assert got == sorted(TASK_KEYS), (seed_id, got)
    return sorted(ts, key=lambda t: TASK_KEYS.index((t["mechanism"], t["level"])))


# ----------------------------------------------------------------------------------------------- pools

def sample_pools(order: list[tuple[str, str]], task_texts: dict[str, list[str]], judge=None,
                 n_tries: int = COVERAGE_SEEDS, start: int = 0) -> tuple[list[dict], PoolSampler, int]:
    """First sampler seed (SEED + i) whose 32 pools meet the pair-coverage target (all 66 type pairs in >= 2 TEST and
    >= 1 TRAIN pools). The (optional) compatibility judge redraws a rejected pool inside the sampler, as in the plan;
    coverage is checked on the final pools."""
    for i in range(start, start + n_tries):
        s = PoolSampler(SEED + i)
        pools = [s.sample_pool(sid, sp, judge(sid) if judge else None, task_texts[sid]) for sid, sp in order]
        cov = pair_coverage(pools)
        if cov["n_failing"] == 0:
            return pools, s, SEED + i
    raise RuntimeError(f"no sampler seed in {n_tries} meets pair coverage")


# ----------------------------------------------------------------------------------------------- K10 configurations

def configurations(order: list[str]) -> list[dict]:
    """= pilots/high_k/code/build.py configurations(): 10 cyclic chains, prefixes k=1..9, plus the full pool at k=10."""
    n = len(order)
    subsets = [(c + 1, k, [order[(c + i) % n] for i in range(k)]) for c in range(n) for k in range(1, n)]
    subsets.append((0, n, list(order)))
    out = []
    for chain, k, sub in subsets:
        for row, sigma in enumerate(COA.coa_rows(k)):
            out.append({"chain_index": chain, "k": k, "subset": sub, "coa_row": row, "ordered": [sub[s] for s in sigma]})
    return out


def check_design(cfgs: list[dict], order: list[str]) -> None:
    """= pilots/high_k/code/build.py check_design() (row counts, position / adjacency / strength-two balance, nesting,
    each rule in exactly k of the 10 size-k subsets)."""
    from mife import design
    n = len(order)
    for k in range(1, 6):
        assert [tuple(r) for r in design.coa_template(k)] == COA.coa_rows(k)
    for k in range(1, n + 1):
        COA.check(COA.coa_rows(k), k)
    by = pd.DataFrame(cfgs)
    assert len(by) == sum(10 * len(COA.coa_rows(k)) for k in range(1, n)) + len(COA.coa_rows(n)) == 2500
    for (c, k), d in by.groupby(["chain_index", "k"]):
        assert len({tuple(x) for x in d.ordered}) == len(d) == len(COA.coa_rows(k))
        for p in range(k):
            assert pd.Series([x[p] for x in d.ordered]).value_counts().nunique() == 1
        if k > 1:
            adj = pd.Series([(x[i], x[i + 1]) for x in d.ordered for i in range(k - 1)]).value_counts()
            assert len(adj) == k * (k - 1) and adj.nunique() == 1
        if k in COA.EXACT and k > 1:
            for p1 in range(k):
                for p2 in range(k):
                    if p1 != p2:
                        cnt = pd.Series([(x[p1], x[p2]) for x in d.ordered]).value_counts()
                        assert len(cnt) == k * (k - 1) and cnt.eq(1).all(), (c, k, p1, p2)
    for c in range(1, n + 1):
        subs = [set(by[(by.chain_index == c) & (by.k == k)].subset.iloc[0]) for k in range(1, n)]
        assert all(a < b for a, b in zip(subs, subs[1:]))
    for k in range(1, n):
        cnt = pd.Series([r for s in by[(by.k == k) & (by.coa_row == 0)].subset for r in s]).value_counts()
        assert len(cnt) == n and cnt.eq(k).all(), (k, cnt)


def serialize(task: str, rule_texts: list[str]) -> tuple[str, list[tuple[int, int]]]:
    text = task + PROMPT_HEADER + "\n".join("- " + t for t in rule_texts)   # = mife.source.serialize_prompt
    pos = len(task) + len(PROMPT_HEADER)
    spans = []
    for j, t in enumerate(rule_texts):
        pos += (1 if j else 0) + 2
        spans.append((pos, pos + len(t)))
        pos += len(t)
    assert all(text[a:b] == t for (a, b), t in zip(spans, rule_texts)) and pos == len(text)
    return text, spans


# ----------------------------------------------------------------------------------------------- design stage

def design_stage(tasks_dir: Path | None, dry: bool, compat_judge=None, reuse_pools: Path | None = None) -> dict:
    """reuse_pools: a frozen pools.jsonl; its pools (rules, levels, split) are kept exactly and only the tasks change
    (2026-11-30 hard-reasoning rewrite). Same seeds, split, chain orders and COA rows by construction."""
    use_final_catalog()
    out = out_dir(dry)
    out.mkdir(parents=True, exist_ok=True)
    seeds = main_seeds()
    split = make_split(seeds)
    meta = seeds.set_index("seed_id")
    tasks = {sid: load_tasks(tasks_dir, sid, dry) for sid in seeds.seed_id}
    # pools are drawn TRAIN and TEST interleaved in a seeded order, so neither split gets the sampler's first picks
    rng = random.Random(derive_seed(SEED, "pool-order"))
    order = [(s, split[s]) for s in seeds.seed_id]
    rng.shuffle(order)
    texts = {s: [t["task_text"] for t in tasks[s]] for s in tasks}
    if reuse_pools:
        frozen = [json.loads(l) for l in reuse_pools.read_text().splitlines() if l.strip()]
        pools = [{k: p[k] for k in ("seed_id", "split", "rules", "level_mix", "attempts", "sampler_seed")} for p in frozen]
        assert {p["seed_id"]: p["split"] for p in pools} == split
        sampler, sampler_seed, compat_judge = PoolSampler(pools[0]["sampler_seed"]), pools[0]["sampler_seed"], None
    else:
        pools, sampler, sampler_seed = sample_pools(order, texts)   # coverage search without the judge (free)
    if compat_judge and not reuse_pools:   # then the judge on that sampler seed (and the next ones only if redraws break coverage)
        # pre-warm: judge the 32 first-attempt pools in parallel; the sequential pass below re-sends the identical
        # requests and gets them from the request cache, so only redraws cost time
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda p: compat_judge(p["seed_id"], prewarm=True)(p["rules"], 0), pools))
        pools, sampler, sampler_seed = sample_pools(order, texts, compat_judge, n_tries=20, start=sampler_seed - SEED)
    prompts, rules = [], []
    pool_rows = []
    for pool in sorted(pools, key=lambda p: p["seed_id"]):
        sid = pool["seed_id"]
        rs = [dict(r, rule_id=f"{sid}-r{j + 1:02d}", checker_id=f"{r['type_id']}@{C.CHECKER_VERSION}")
              for j, r in enumerate(pool["rules"])]
        assert len({r["type_id"] for r in rs}) == N_POOL
        rmap = {r["rule_id"]: r for r in rs}
        crng = random.Random(derive_seed(SEED, "chain", sid))
        corder = [r["rule_id"] for r in rs]
        crng.shuffle(corder)
        cfgs = configurations(corder)
        check_design(cfgs, corder)
        pool_rows.append({**pool, "rules": rs, "chain_order": corder, "domain": meta.loc[sid, "domain"],
                          "task_type": meta.loc[sid, "task_type"],
                          "tasks": [{k: t[k] for k in ("task_id", "mechanism", "level", "task_text")} for t in tasks[sid]]})
        for c in cfgs:
            cid = f"{sid}-c{c['chain_index']}-k{c['k']:02d}-o{c['coa_row']:02d}"
            texts = [rmap[r]["rule_text"] for r in c["ordered"]]
            for t in tasks[sid]:
                text, spans = serialize(t["task_text"], texts)
                pid = f"dm-{cid}-{t['mechanism'][:3]}-{t['level']}"
                prompts.append({"prompt_id": pid, "seed_id": sid, "group_id": sid, "split": split[sid],
                                "domain": meta.loc[sid, "domain"], "task_type": meta.loc[sid, "task_type"],
                                "task_id": t["task_id"], "mechanism": t["mechanism"], "task_level": t["level"],
                                "config_id": cid, "subset_id": f"{sid}-c{c['chain_index']}-k{c['k']:02d}",
                                "chain_index": c["chain_index"], "k": c["k"], "coa_row": c["coa_row"],
                                "ordered_rule_ids": c["ordered"],
                                "ordered_type_ids": [rmap[r]["type_id"] for r in c["ordered"]],
                                "ordered_levels": [rmap[r]["designed_difficulty"] for r in c["ordered"]],
                                "task_text": t["task_text"], "task_char_span": [0, len(t["task_text"])],
                                "prompt_text": text, "prompt_sha256": sha(text), "n_chars": len(text), "version": VERSION})
                for p, ((a, b), r) in enumerate(zip(spans, c["ordered"])):
                    rr = rmap[r]
                    rules.append({"prompt_id": pid, "position": p + 1, "k": c["k"], "rule_id": r, "type_id": rr["type_id"],
                                  "category": rr["category"], "level": rr["designed_difficulty"],
                                  "kwargs_json": json.dumps(rr["kwargs"], sort_keys=True), "rule_text": rr["rule_text"],
                                  "rule_instance_id": rr["rule_instance_id"], "checker_id": rr["checker_id"],
                                  "char_start": a, "char_end": b, "seed_id": sid, "split": split[sid],
                                  "task_id": t["task_id"], "version": VERSION})
    P, R = pd.DataFrame(prompts), pd.DataFrame(rules)
    assert P.prompt_id.is_unique and P.prompt_sha256.is_unique
    assert len(P) == 32 * len(TASK_KEYS) * 2500, len(P)
    P.to_parquet(out / "prompts.parquet")
    R.to_parquet(out / "prompt_rules.parquet")
    (out / "pools.jsonl").write_text("".join(json.dumps(p, default=str) + "\n" for p in pool_rows))
    (out / "sampler_log.json").write_text(json.dumps(sampler.log, default=str))
    if compat_judge:
        (out / "compat_log.json").write_text(json.dumps(compat_judge.logs, default=str))
    cov = pair_coverage(pools)
    tp = {s: Counter(r["type_id"] for p in pools if p["split"] == s for r in p["rules"]) for s in ("train", "test")}
    tl = Counter((r["type_id"], r["designed_difficulty"]) for p in pools if p["split"] == "test" for r in p["rules"])
    summary = {"version": VERSION, "run_name": RUN_NAME, "seed": SEED, "sampler_seed": sampler_seed, "dry_run": dry,
               "catalog_file": RULES_FINAL.name, "catalog_sha256": K.catalog_sha256(), "checker_version": C.CHECKER_VERSION,
               "coa_sha256": fsha(Path(COA.__file__)), "split": split, "n_prompts": len(P), "n_rule_rows": len(R),
               "prompts_per_k": P.k.value_counts().sort_index().to_dict(),
               "prompts_per_split": P.split.value_counts().to_dict(),
               "pair_coverage": cov, "pools_per_type": {s: dict(v) for s, v in tp.items()},
               "test_pools_per_type_level": {f"{a}|{b}": n for (a, b), n in sorted(tl.items())},
               "level_mix_per_pool": {p["seed_id"]: p["level_mix"] for p in pools},
               "compat_judge": compat_judge is not None, "reused_pools": str(reuse_pools) if reuse_pools else None,
               "task_keys": [list(k) for k in TASK_KEYS], "step_tasks": STEPS,
               "pool_attempts": {p["seed_id"]: p["attempts"] for p in pools},
               "prompts_sha256": fsha(out / "prompts.parquet"), "prompt_rules_sha256": fsha(out / "prompt_rules.parquet"),
               "pools_sha256": fsha(out / "pools.jsonl")}
    if not dry:
        summary["tasks_sha256"] = {s: fsha(tasks_dir / s / "tasks.json") for s in seeds.seed_id}
    (out / "design_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("sampler_seed", "n_prompts", "n_rule_rows", "prompts_per_split",
                                              "pair_coverage", "pools_per_type")}, default=str))
    return summary


# ----------------------------------------------------------------------------------------------- TEST expansion

def williams_rows(k: int) -> list[tuple[int, ...]]:
    """= pilots/high_k/code/build.py williams_rows() (Nicky 2026-11-26 18:59): 2k rows per subset with exact position
    balance (each rule twice per position) and exact immediate-neighbour balance (each ordered pair adjacent twice).
    Odd k: a Williams square plus its mirror; even k: plus its negated-label twin. k = 2, 3: the full COA."""
    if k <= 3:
        return [tuple(r) for r in COA.coa_rows(k)]
    base = [0]
    for j in range(1, k):
        base.append((j + 1) // 2 if j % 2 else (k - j // 2) % k)
    sq = [tuple((b + i) % k for b in base) for i in range(k)]
    twin = [tuple(r[::-1]) for r in sq] if k % 2 else [tuple((-b + i) % k for b in base) for i in range(k)]
    rows = sq + twin
    assert len(set(rows)) == 2 * k
    for p in range(k):
        assert sorted(r[p] for r in rows) == sorted(list(range(k)) * 2)
    adj = Counter((a, b) for r in rows for a, b in zip(r, r[1:]))
    assert len(adj) == k * (k - 1) and set(adj.values()) == {2}
    return rows


def test_expansion(order: list[str], mode: str = "williams") -> list[dict]:
    """= pilots/high_k/code/build.py test_expansion(): every size-k subset of the pool that no chain holds, k = 2..8
    (k = 1, 9, 10 are already complete). A new subset keeps chain-order rank as its base order; labels A..J follow the
    chain order. mode williams (K10's adopted choice): 2k rows; full: the k(k-1) COA rows; one: COA row 0."""
    import math
    n = len(order)
    chain_sets = {frozenset(order[(c + i) % n] for i in range(k)) for c in range(n) for k in range(1, n)}
    label = {r: "ABCDEFGHIJ"[i] for i, r in enumerate(order)}
    out = []
    for k in range(2, n - 1):
        new = [list(sub) for sub in itertools.combinations(order, k) if frozenset(sub) not in chain_sets]
        assert len(new) == math.comb(n, k) - n, (k, len(new))
        rows = {"full": COA.coa_rows(k), "one": COA.coa_rows(k)[:1], "williams": williams_rows(k)}[mode]
        for sub in new:
            lab = "".join(label[r] for r in sub)
            for row, sigma in enumerate(rows):
                out.append({"chain_index": -1, "k": k, "subset": sub, "coa_row": row, "ordered": [sub[s] for s in sigma],
                            "subset_label": lab, "is_original": False})
    return out


def expand_stage(dry: bool, mode: str = "williams") -> dict:
    """Build inputs_testexp/ from the frozen main pools.jsonl (TEST pools only). Same prompt schema as design_stage plus
    is_original / subset_label; the frozen main inputs are only read, and their checksums are verified first."""
    use_final_catalog()
    main = out_dir(dry, MAIN_INPUTS_NAME)
    D = json.loads((main / "design_summary.json").read_text())
    assert fsha(main / "pools.jsonl") == D["pools_sha256"], "frozen pools.jsonl changed"
    assert fsha(main / "prompts.parquet") == D["prompts_sha256"], "frozen prompts.parquet changed"
    pools = [json.loads(l) for l in (main / "pools.jsonl").read_text().splitlines() if l.strip()]
    tests = sorted((p for p in pools if p["split"] == "test"), key=lambda p: p["seed_id"])
    assert len(tests) == N_TEST, len(tests)
    use_expansion()
    out = out_dir(dry)
    out.mkdir(parents=True, exist_ok=True)
    prompts, rules = [], []
    for pool in tests:
        sid, order = pool["seed_id"], pool["chain_order"]
        rmap = {r["rule_id"]: r for r in pool["rules"]}
        assert sorted(order) == sorted(rmap) and len(order) == N_POOL
        cfgs = test_expansion(order, mode)
        chain = {frozenset(c["subset"]) for c in configurations(order)}
        assert len(chain | {frozenset(c["subset"]) for c in cfgs}) == 2 ** N_POOL - 1   # all 1,023 subsets
        for c in cfgs:
            subset_id = f"{sid}-s{c['subset_label']}-k{c['k']:02d}"
            cid = f"{subset_id}-o{c['coa_row']:02d}"
            texts = [rmap[r]["rule_text"] for r in c["ordered"]]
            for t in pool["tasks"]:
                text, spans = serialize(t["task_text"], texts)
                pid = f"dm-{cid}-{t['mechanism'][:3]}-{t['level']}"
                prompts.append({"prompt_id": pid, "seed_id": sid, "group_id": sid, "split": "test",
                                "domain": pool["domain"], "task_type": pool["task_type"],
                                "task_id": t["task_id"], "mechanism": t["mechanism"], "task_level": t["level"],
                                "config_id": cid, "subset_id": subset_id, "subset_label": c["subset_label"],
                                "is_original": False, "chain_index": -1, "k": c["k"], "coa_row": c["coa_row"],
                                "ordered_rule_ids": c["ordered"],
                                "ordered_type_ids": [rmap[r]["type_id"] for r in c["ordered"]],
                                "ordered_levels": [rmap[r]["designed_difficulty"] for r in c["ordered"]],
                                "task_text": t["task_text"], "task_char_span": [0, len(t["task_text"])],
                                "prompt_text": text, "prompt_sha256": sha(text), "n_chars": len(text), "version": VERSION})
                for p, ((a, b), r) in enumerate(zip(spans, c["ordered"])):
                    rr = rmap[r]
                    rules.append({"prompt_id": pid, "position": p + 1, "k": c["k"], "rule_id": r, "type_id": rr["type_id"],
                                  "category": rr["category"], "level": rr["designed_difficulty"],
                                  "kwargs_json": json.dumps(rr["kwargs"], sort_keys=True), "rule_text": rr["rule_text"],
                                  "rule_instance_id": rr["rule_instance_id"], "checker_id": rr["checker_id"],
                                  "char_start": a, "char_end": b, "seed_id": sid, "split": "test",
                                  "task_id": t["task_id"], "version": VERSION})
    P, R = pd.DataFrame(prompts), pd.DataFrame(rules)
    assert P.prompt_id.is_unique and P.prompt_sha256.is_unique
    M = pd.read_parquet(main / "prompts.parquet", columns=["prompt_id", "prompt_sha256"])
    assert not set(P.prompt_id) & set(M.prompt_id) and not set(P.prompt_sha256) & set(M.prompt_sha256)
    per_task = P.groupby("task_id").size()
    assert per_task.nunique() == 1, per_task.describe()
    P.to_parquet(out / "prompts.parquet")
    R.to_parquet(out / "prompt_rules.parquet")
    summary = {"version": VERSION, "run_name": RUN_NAME, "seed": SEED, "dry_run": dry, "test_orderings": mode,
               "source_inputs": str(main.relative_to(ROOT)), "source_pools_sha256": D["pools_sha256"],
               "source_prompts_sha256": D["prompts_sha256"], "source_version": D["version"],
               "catalog_file": RULES_FINAL.name, "catalog_sha256": K.catalog_sha256(), "checker_version": C.CHECKER_VERSION,
               "coa_sha256": fsha(Path(COA.__file__)), "split": D["split"], "test_seeds": [p["seed_id"] for p in tests],
               "n_prompts": len(P), "n_rule_rows": len(R), "prompts_per_task": int(per_task.iloc[0]),
               "prompts_per_k": P.k.value_counts().sort_index().to_dict(),
               "new_subsets_per_pool_by_k": P[P.task_id == P.task_id.iloc[0]].groupby("k").subset_id.nunique().to_dict(),
               "pair_coverage": D["pair_coverage"],
               "prompts_sha256": fsha(out / "prompts.parquet"), "prompt_rules_sha256": fsha(out / "prompt_rules.parquet")}
    (out / "design_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("n_prompts", "prompts_per_task", "prompts_per_k",
                                              "new_subsets_per_pool_by_k")}, default=str))
    return summary


# ----------------------------------------------------------------------------------------------- tokenize stage

def encode_with(tok, prompt_text: str, rule_char_spans, task_char_span) -> dict:
    """= pilots/high_k/code/build.py encode_with() (chat_template_kwargs {} for these three models, as in K10)."""
    msgs = [{"role": "user", "content": prompt_text}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    base = rendered.find(prompt_text)
    assert base >= 0 and rendered.find(prompt_text, base + 1) < 0, "user content not uniquely located"
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    def to_tokens(a, b):
        a, b = a + base, b + base
        idx = [i for i, (s0, e0) in enumerate(offs) if s0 < b and e0 > a and e0 > s0]
        assert idx, "empty token span"
        lo, hi = idx[0], idx[-1] + 1
        assert idx == list(range(lo, hi))
        outside = rendered[offs[lo][0]:a] + rendered[b:offs[hi - 1][1]]
        return lo, hi, bool(outside.strip())

    spans = [to_tokens(a, b) for a, b in rule_char_spans]
    for (l1, h1, _), (l2, h2, _) in zip(spans, spans[1:]):
        assert h1 <= l2, "rule token spans overlap"
    t = to_tokens(*task_char_span)
    return {"rendered": rendered, "input_ids": list(ids), "n_input_tokens": len(ids),
            "rule_token_spans": [[lo, hi] for lo, hi, _ in spans], "rule_span_straddles": [s for _, _, s in spans],
            "task_token_span": [t[0], t[1]]}


def tokenize_stage(model_key: str, dry: bool, limit_seeds: int | None = None, check_ref_every: int = 1) -> dict:
    from transformers import AutoTokenizer
    out = out_dir(dry)
    hf, rev = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(hf, revision=rev)
    P = pd.read_parquet(out / "prompts.parquet")
    R = pd.read_parquet(out / "prompt_rules.parquet", columns=["prompt_id", "position", "char_start", "char_end"])
    if limit_seeds:   # dry run speed-up only
        keep = sorted(P.seed_id.unique())[:limit_seeds]
        P = P[P.seed_id.isin(keep)]
    P = P.assign(_o=P.split.map({"train": 0, "test": 1})).sort_values(["_o", "prompt_id"]).drop(columns="_o")
    R = R[R.prompt_id.isin(set(P.prompt_id))].sort_values(["prompt_id", "position"])
    spans = R.groupby("prompt_id", sort=False)[["char_start", "char_end"]].apply(lambda d: list(zip(d.char_start, d.char_end)))
    rows = []
    for i, r in enumerate(P.itertuples()):
        e = encode_with(tok, r.prompt_text, spans[r.prompt_id], tuple(r.task_char_span))
        if i % check_ref_every == 0:   # as K10: every prompt
            ref = tok.apply_chat_template([{"role": "user", "content": r.prompt_text}], tokenize=True, add_generation_prompt=True)
            ref = ref if isinstance(ref, list) else ref["input_ids"]
            assert list(ref) == e["input_ids"], "offset tokenization differs from chat-template tokenization"
        rows.append({"prompt_id": r.prompt_id, "input_ids": e["input_ids"], "n_input_tokens": e["n_input_tokens"],
                     "rendered_sha256": sha(e["rendered"]), "rule_token_spans": e["rule_token_spans"],
                     "rule_span_straddles": e["rule_span_straddles"], "task_token_span": e["task_token_span"]})
    T = pd.DataFrame(rows)
    mx = int(T.n_input_tokens.max())
    if mx + MAX_NEW > MAX_MODEL_LEN:
        raise SystemExit(f"{model_key}: prompt of {mx} tokens + {MAX_NEW} new exceeds {MAX_MODEL_LEN}")
    T.to_parquet(out / f"tokenized_{model_key}.parquet")
    W = pd.DataFrame([{"prompt_id": p, "sample_index": s,
                       "seed": derive_seed("difficulty-main", RUN_NAME, model_key, p, s) % (1 << 31)}
                      for p in P.prompt_id for s in range(N_SAMPLES)])
    pos = {p: i for i, p in enumerate(P.prompt_id)}
    W["chunk"] = [pos[p] * N_CHUNKS // len(pos) for p in W.prompt_id]
    W.to_parquet(out / f"worklist_{model_key}.parquet")
    sp = P.set_index("prompt_id").split
    bs = out / "build_summary.json"
    summ = json.loads(bs.read_text()) if bs.exists() else {}
    psha = fsha(out / "prompts.parquet")
    if summ.get("prompts_sha256") not in (None, psha):
        raise SystemExit("prompts.parquet changed since another model was tokenized; retokenize all models")
    summ.update(version=VERSION, run_name=RUN_NAME, max_model_len=MAX_MODEL_LEN, n_chunks=N_CHUNKS,
                prompts_sha256=psha, n_samples=N_SAMPLES, catalog_file=RULES_FINAL.name, catalog_sha256=RULES_FINAL_SHA,
                checker_version=C.CHECKER_VERSION, dry_run=dry, limit_seeds=limit_seeds)
    extra = []
    if model_key.startswith("gemma"):   # Gemma stops at <end_of_turn> (pilot rule, Nicky 2026-11-27)
        eot = tok.convert_tokens_to_ids(EOT)
        assert eot == 107, eot
        extra = [int(eot)]
    summ.setdefault("models", {})[model_key] = {
        "hf_id": hf, "revision": rev, "chat_template_kwargs": {}, "n_samples": N_SAMPLES,
        "extra_stop_token_ids": extra, "extra_stop_tokens": [EOT] if extra else [],
        "decoding": {"temperature": 0.6, "top_p": 0.9, "top_k": 0, "min_p": 0.0, "max_new_tokens": MAX_NEW},  # = K10
        "chat_template_sha256": sha(tok.chat_template if isinstance(tok.chat_template, str) else str(tok.chat_template)),
        "n_prompts": len(P), "n_responses": len(W), "max_input_tokens": mx,
        "mean_input_tokens": round(float(T.n_input_tokens.mean()), 1),
        "max_input_tokens_by_k": T.assign(k=T.prompt_id.map(P.set_index("prompt_id").k)).groupby("k").n_input_tokens.max().to_dict(),
        "train_chunks": sorted(W[W.prompt_id.map(sp) == "train"].chunk.unique().tolist()),
        "responses_per_chunk": W.chunk.value_counts().agg(["min", "max"]).to_dict(),
        "worklist_sha256": fsha(out / f"worklist_{model_key}.parquet"),
        "tokenized_sha256": fsha(out / f"tokenized_{model_key}.parquet")}
    bs.write_text(json.dumps(summ, indent=1, default=str))
    s = summ["models"][model_key]
    print(json.dumps({k: s[k] for k in ("revision", "n_prompts", "n_responses", "max_input_tokens", "train_chunks",
                                        "responses_per_chunk")}, default=str))
    return s


# ----------------------------------------------------------------------------------------------- independent check

def check_stage(dry: bool) -> dict:
    """Independent recount of the frozen inputs before staging (the K10 matched/split checks, adapted)."""
    out = out_dir(dry)
    D = json.loads((out / "design_summary.json").read_text())
    B = json.loads((out / "build_summary.json").read_text())
    P = pd.read_parquet(out / "prompts.parquet", columns=["prompt_id", "seed_id", "split", "k", "chain_index", "coa_row",
                                                          "task_id", "ordered_type_ids", "ordered_levels"])
    res = {"prompts_sha256_ok": fsha(out / "prompts.parquet") == D["prompts_sha256"] == B["prompts_sha256"],
           "n_prompts": len(P), "seeds": P.seed_id.nunique(), "tasks": P.task_id.nunique(),
           "configs_per_task": P.groupby("task_id").size().agg(["min", "max"]).to_dict(),
           "split_seeds": P.groupby("split").seed_id.nunique().to_dict(),
           "pair_coverage": D["pair_coverage"]["n_failing"] == 0}
    lim = B.get("limit_seeds")
    for m, s in B["models"].items():
        W = pd.read_parquet(out / f"worklist_{m}.parquet")
        T = pd.read_parquet(out / f"tokenized_{m}.parquet", columns=["prompt_id", "n_input_tokens", "rule_token_spans"])
        tr = set(P[P.split == "train"].prompt_id)
        first_test = W[~W.prompt_id.isin(tr)].chunk.min() if (~W.prompt_id.isin(tr)).any() else None
        if not W.prompt_id.isin(tr).any():   # TEST-only input set (expansion): ordering holds vacuously
            first_test = None
        res[m] = {"worklist_sha_ok": fsha(out / f"worklist_{m}.parquet") == s["worklist_sha256"],
                  "tokenized_sha_ok": fsha(out / f"tokenized_{m}.parquet") == s["tokenized_sha256"],
                  "records": len(W), "expected_records": (len(P) if not lim else T.prompt_id.nunique()) * N_SAMPLES,
                  "unique_record_keys": not W.duplicated(["prompt_id", "sample_index"]).any(),
                  "all_prompts_tokenized": set(W.prompt_id) == set(T.prompt_id),
                  "spans_match_k": bool((T.rule_token_spans.map(len) == T.prompt_id.map(P.set_index("prompt_id").k)).all()),
                  "max_input_plus_new": int(T.n_input_tokens.max()) + MAX_NEW,
                  "train_before_test": bool(first_test is None or W[W.prompt_id.isin(tr)].chunk.max() <= first_test),
                  "chunks": int(W.chunk.nunique())}
    ok = res["prompts_sha256_ok"] and res["pair_coverage"] and all(
        all(v for k, v in res[m].items() if isinstance(v, bool)) and res[m]["records"] == res[m]["expected_records"]
        and res[m]["max_input_plus_new"] <= MAX_MODEL_LEN for m in B["models"])
    res["all_pass"] = bool(ok)
    (out / "check.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return res


def make_compat_judge(tasks_dir: Path, max_spend: float):
    """Per-seed wrapper of tasks.compat_judge (prompt p5, redraw on a valid fail), with the main-build roles."""
    import time
    from . import openrouter as OR
    from . import tasks as TK
    TK.configure_roles("openrouter_main.yaml")
    TK.configure_task_levels("v2m")
    OR.BUDGET.update(max_usd=max_spend, since=time.strftime("%Y-%m-%dT%H:%M:%S"), tag_prefix="p5:")
    logs: dict[str, list] = {}

    def for_seed(sid: str, prewarm: bool = False):
        six = json.loads((tasks_dir / sid / "tasks.json").read_text())
        log = [] if prewarm else logs.setdefault(sid, [])
        return lambda rules, attempt: TK.compat_judge(sid, rules, six, attempt, log)
    for_seed.logs = logs
    return for_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["split", "design", "expand", "tokenize", "check"])
    ap.add_argument("--test-expansion", action="store_true", help="tokenize/check the inputs_testexp set")
    ap.add_argument("--steps", action="store_true",
                    help="step-task rebuild (3 reasoning tasks at 2/12/20 steps; inputs_steps, inputs_steps_testexp)")
    ap.add_argument("--test-orderings", choices=["williams", "full", "one"], default="williams",
                    help="expand: orderings of the extra TEST subsets (K10 adopted williams)")
    ap.add_argument("--tasks-dir", default="data/difficulty/tasks_main")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reuse-pools", default=None, help="frozen pools.jsonl to keep (tasks change only)")
    ap.add_argument("--compat", action="store_true", help="pool compatibility judge (openrouter_main.yaml roles)")
    ap.add_argument("--max-spend", type=float, default=1.0, help="USD cap for the compatibility judge")
    ap.add_argument("--limit-seeds", type=int, default=None, help="dry run only: tokenize the first N seeds")
    a = ap.parse_args()
    if a.limit_seeds and not a.dry_run:
        raise SystemExit("--limit-seeds is for dry runs only")
    if a.steps:
        use_steps()
        if a.stage == "design" and not a.dry_run and not a.reuse_pools:
            raise SystemExit("--steps design keeps the frozen pools: pass --reuse-pools data/difficulty/main/inputs/pools.jsonl")
        if a.stage == "design" and a.compat:
            raise SystemExit("--steps reuses the frozen, already judged pools; --compat is not used")
    if a.test_expansion and a.stage in ("tokenize", "check"):
        use_expansion()
    if a.stage == "expand":
        expand_stage(a.dry_run, a.test_orderings)
    elif a.stage == "split":
        print(json.dumps(split_stage(a.dry_run), indent=1))
    elif a.stage == "design":
        design_stage(ROOT / a.tasks_dir, a.dry_run, make_compat_judge(ROOT / a.tasks_dir, a.max_spend) if a.compat else None,
                     ROOT / a.reuse_pools if a.reuse_pools else None)
    elif a.stage == "tokenize":
        tokenize_stage(a.model, a.dry_run, a.limit_seeds)
    else:
        sys.exit(0 if check_stage(a.dry_run)["all_pass"] else 1)


if __name__ == "__main__":
    main()
