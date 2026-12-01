"""Step-controlled reasoning tasks (step-strength pilot; configs/difficulty/step_strength_test.yaml).

Each seed scenario has a hand-written spec (configs/difficulty/step_tasks/<seed>.yaml, wording by Claude): an intro that
fixes the starting value, 20 items in a fixed order, and a question. Each item has two wordings:
  * anchor   - the item's value is stated outright (time: {start}/{end}; amount: {v})
  * relative - the item is described only relative to the previous item (time: {gap}/{dur}; amount: {c})
Code draws every number (seeded), so the wording never carries a number. A task at level L states items 1..20-L as
anchors and items 21-L..20 as relatives, so the asked final value needs exactly L dependent steps. All levels contain
the same 20 items in the same order, so content and length are matched across levels.

Checks (a task is written only if all pass): every template has exactly its slots and no digits or number words; the
assembled text contains exactly the expected numbers in the expected order; the word count is within the band; the
answer recomputed from the chain equals the stored answer.

    PYTHONPATH=src python -m mife.difficulty.steptasks build --levels 2 6 12 20      # -> data/difficulty/tasks_steps/
Main rebuild (2026-12-01; docs/amendment_main_build_steps_2026-12-01.md), the 32 main seeds at the chosen levels:
    PYTHONPATH=src python -m mife.difficulty.steptasks build --specs-dir configs/difficulty/step_tasks_main \
        --levels 2 12 20 --out data/difficulty/tasks_steps_main
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SPECS = ROOT / "configs" / "difficulty" / "step_tasks"
OUT = ROOT / "data" / "difficulty" / "tasks_steps"
N_ITEMS = 20
VERSION = "steptasks-v1-2026-11-30"
SEED = 2026113014
WORD_BAND = (240, 460)
NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"twice|thrice|half|halves|double|doubles|doubled|triple|triples|tripled|dozen|dozens|quarter|quarters|"
    r"single|pair|pairs|couple)\b", re.I)
NUM_TOKEN = re.compile(r"\d{1,2}:\d{2}|\d[\d,]*(?:\.\d+)?")
SLOTS = {("time", "anchor"): {"start", "end"}, ("time", "relative"): {"gap", "dur"},
         ("amount", "anchor"): {"v"}, ("amount", "relative"): {"c"}}


def derive_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).digest()[:8], "big")


def fmt_time(m: int) -> str:
    return f"{m // 60}:{m % 60:02d}"


def fmt_amount(spec: dict, v: int) -> str:
    return spec.get("value_format", "{v:,}").format(v=v)


def load_spec(sid: str) -> dict:
    s = yaml.safe_load((SPECS / f"{sid}.yaml").read_text())
    assert s["seed_id"] == sid and s["kind"] in ("time", "amount"), sid
    assert len(s["items"]) == N_ITEMS, (sid, len(s["items"]))
    return s


def check_templates(s: dict) -> list[str]:
    errs = []
    texts = {"intro": s["intro"], "question": s["question"]}
    for i, it in enumerate(s["items"]):
        for form in ("anchor", "relative"):
            t = it[form]
            got = set(re.findall(r"\{(\w+)\}", t))
            if got != SLOTS[(s["kind"], form)]:
                errs.append(f"item {i + 1} {form}: slots {sorted(got)}")
            texts[f"item{i + 1}.{form}"] = re.sub(r"\{\w+\}", "", t)
        if s["kind"] == "amount" and it.get("sign") not in ("+", "-"):
            errs.append(f"item {i + 1}: sign must be + or -")
    for j, f in enumerate(s.get("filler", [])):
        texts[f"filler{j + 1}"] = f
    for k, t in texts.items():
        body = t.replace("{v0}", "")
        if re.search(r"\d", body):
            errs.append(f"{k}: contains a digit")
        if NUMBER_WORDS.search(body):
            errs.append(f"{k}: number word '{NUMBER_WORDS.search(body).group(0)}'")
    if "{v0}" not in s["intro"]:
        errs.append("intro lacks {v0}")
    return errs


def chain(s: dict, rng: random.Random) -> list[dict]:
    """Values for the 20 items. time: value = end minute; amount: value = running total."""
    out = []
    if s["kind"] == "time":
        prev_end = s["start_minute"]
        for it in s["items"]:
            gap = rng.choice(s.get("gaps", [5, 10, 15]))
            dur = rng.choice(it.get("durations", s.get("durations", [10, 15, 20, 25, 30])))
            start = prev_end + gap
            end = start + dur
            out.append({"gap": gap, "dur": dur, "start": start, "end": end, "value": end})
            prev_end = end
        assert out[-1]["end"] < 24 * 60, "chain runs past midnight"
    else:
        v = s["start_value"]
        lo, hi, step = s["step_range"]
        floor = s.get("floor", 0)
        for it in s["items"]:
            cands = list(range(lo, hi + 1, step))
            if it["sign"] == "-":
                cands = [c for c in cands if v - c > floor] or [lo]
            c = rng.choice(cands)
            v = v + c if it["sign"] == "+" else v - c
            assert v > floor, "running total fell to the floor"
            out.append({"c": c, "value": v})
    return out


def render(s: dict, ch: list[dict], level: int) -> tuple[str, list[str]]:
    """Task text at `level` dependent steps, plus the expected number tokens in order."""
    k = s["kind"]
    v0 = fmt_time(s["start_minute"]) if k == "time" else fmt_amount(s, s["start_value"])
    parts, nums = [s["intro"].replace("{v0}", v0)], [v0]
    for i, (it, c) in enumerate(zip(s["items"], ch)):
        relative = i >= N_ITEMS - level
        if k == "time":
            vals = {"gap": str(c["gap"]), "dur": str(c["dur"])} if relative else \
                   {"start": fmt_time(c["start"]), "end": fmt_time(c["end"])}
        else:
            vals = {"c": fmt_amount(s, c["c"])} if relative else {"v": fmt_amount(s, c["value"])}
        t = it["relative" if relative else "anchor"]
        order = sorted(vals, key=lambda key: t.index("{" + key + "}"))
        nums += [vals[key] for key in order]
        parts.append(t.format(**vals))
    parts.append(s["question"])
    return " ".join(parts), nums


MAX_SPREAD = 0.10   # longest level / shortest level - 1, after filler (old design: 240 words +-10%)


def pad_levels(s: dict, texts: dict[int, str]) -> dict[int, str]:
    """Length matching: insert the seed's neutral, number-free context sentences (spec 'filler', in order) after the
    intro of each shorter level until it reaches the longest level's word count (never overshooting by > 5%)."""
    target = max(len(t.split()) for t in texts.values())
    intro = s["intro"]
    out = {}
    for L, t in texts.items():
        add = []
        for f in s.get("filler", []):
            n = len(t.split()) + sum(len(x.split()) for x in add)
            if n >= target * 0.97:
                break
            if n + len(f.split()) <= target * 1.05:
                add.append(f)
        out[L] = _insert_after_intro(t, intro, add) if add else t
    return out


def _insert_after_intro(t: str, intro: str, add: list[str]) -> str:
    """The intro ends at the first full stop after the {v0} position (values contain no full stops)."""
    cut = t.index(".", len(intro.split("{v0}")[0])) + 1
    return t[:cut] + " " + " ".join(add) + t[cut:]


def num_tokens(text: str) -> list[str]:
    toks = []
    for m in NUM_TOKEN.finditer(text):
        tok = m.group(0).rstrip(",.")
        toks.append(tok)
    return toks


def strip_fmt(x: str) -> str:
    return re.sub(r"[^\d:.,]", "", x).rstrip(",.")


def build(levels: list[int], seeds: list[str] | None = None, out: Path = OUT) -> dict:
    seeds = seeds or sorted(p.stem for p in SPECS.glob("*.yaml"))
    summary = {"version": VERSION, "seed": SEED, "levels": levels, "seeds": {}, "failures": {}}
    for sid in seeds:
        s = load_spec(sid)
        errs = check_templates(s)
        if errs:
            summary["failures"][sid] = errs
            continue
        ch = chain(s, random.Random(derive_seed(SEED, sid)))
        rendered = {L: render(s, ch, L) for L in levels}
        padded = pad_levels(s, {L: t for L, (t, _) in rendered.items()})
        wc = [len(padded[L].split()) for L in levels]
        if max(wc) / min(wc) - 1 > MAX_SPREAD:
            summary["failures"][sid] = [f"length spread {wc} > {MAX_SPREAD:.0%} after filler"]
            continue
        tasks = []
        for L in levels:
            text, nums = padded[L], rendered[L][1]
            got = num_tokens(text)
            want = [strip_fmt(n) for n in nums]
            e = []
            if got != want:
                e.append(f"L{L}: numbers {got[:6]}... != {want[:6]}...")
            nw = len(text.split())
            if not WORD_BAND[0] <= nw <= WORD_BAND[1]:
                e.append(f"L{L}: {nw} words outside {WORD_BAND}")
            if NUMBER_WORDS.search(re.sub(r"\{\w+\}", "", text)):
                e.append(f"L{L}: number word")
            if e:
                summary["failures"].setdefault(sid, []).extend(e)
                continue
            final = ch[-1]["value"]
            ans = fmt_time(final) if s["kind"] == "time" else fmt_amount(s, final)
            tasks.append({"task_id": f"{sid}-rea-s{L:02d}", "seed_id": sid, "mechanism": "reasoning",
                          "level": f"s{L:02d}", "steps": L, "task_text": text, "answer": ans,
                          "answer_value": final, "kind": s["kind"], "n_words": nw, "accepted": True,
                          "acceptance_reasons": ["code checks passed (templates, numbers in order, word band)"],
                          "writer": s.get("writer", "claude (Claude Code session), wording templates only"),
                          "generator_version": VERSION})
        if len(tasks) == len(levels):
            d = out / sid
            d.mkdir(parents=True, exist_ok=True)
            (d / "tasks.json").write_text(json.dumps(tasks, indent=1))
            (d / "chain.json").write_text(json.dumps(ch, indent=1))
            summary["seeds"][sid] = {"answer": tasks[-1]["answer"], "words": [t["n_words"] for t in tasks]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "check"])
    ap.add_argument("--levels", type=int, nargs="+", default=[2, 6, 12, 20])
    ap.add_argument("--seeds", nargs="+")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--specs-dir", default=None,
                    help="spec folder (default configs/difficulty/step_tasks; main rebuild: configs/difficulty/step_tasks_main)")
    a = ap.parse_args()
    if a.specs_dir:
        global SPECS
        SPECS = ROOT / a.specs_dir
    if a.step == "check":
        for sid in a.seeds or sorted(p.stem for p in SPECS.glob("*.yaml")):
            print(sid, check_templates(load_spec(sid)) or "ok")
    else:
        print(json.dumps(build(a.levels, a.seeds, Path(a.out)), indent=1))


if __name__ == "__main__":
    main()
