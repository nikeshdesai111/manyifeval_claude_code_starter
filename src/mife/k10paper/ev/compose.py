"""Side-by-side document: every table and figure of report/neurips_draft/paper.tex, in the paper's order and numbering,
each followed by its K10 version (results/k10_paper/paper/k10_*.tex). Writes results/k10_paper/paper/k10_vs_paper.tex;
compile with `tectonic -X compile k10_vs_paper.tex` in that folder.
Original numbers come from the paper's own aux file (compile it with --keep-intermediates; path in AUX)."""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from ...config import ROOT
from .paths import EVAL_DIR, SPLIT

PAPER_DIR = ROOT / "report" / "neurips_draft"
OUT = EVAL_DIR / "paper"
AUX = Path(os.environ.get("MIFE_PAPER_AUX", OUT / "orig_paper.aux"))
FLOAT = re.compile(r"\\begin\{(table|figure)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", re.S)


def floats(tex: str):
    out = []
    for m in FLOAT.finditer(tex):
        body = m.group(3)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        img = re.search(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", body)
        key = lab.group(1) if lab else ("img:" + Path(img.group(2)).stem if img else None)
        out.append({"kind": m.group(1), "key": key, "body": body, "img": img.group(2) if img else None})
    return out


def aux_numbers():
    nums = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", AUX.read_text()):
        nums[m.group(1)] = m.group(2)
    return nums


def k10_key(key: str) -> str:
    if key.startswith("img:"):
        return key
    return key + "-k10"


NOTES = {  # exhibits whose content does not depend on outcomes
    "tab:predictors": "Unchanged in K10 (same blocks, heads and comparisons). Block widths for Gemma-2-2B: H = 2,304 and "
                      "A = 26 layers $\\times$ 8 heads = 208 (Llama: 4,096 and 1,024).",
    "img:overview": "Unchanged in K10 apart from the numbers in the boxes (10-rule pools, $k=1..10$, 5 responses).",
    "tab:types": "The K10 version below counts groups per type for the 10-rule pools.",
}
UNNUMBERED_FIG = {"e1_A2_reliability": "7", "e1_A3_per_type_nll_heatmap": "8", "e2_posA_slot_curves": "9",
                  "e2_taskDB_type_family_heatmap": "10"}


def fix_refs(body: str, nums: dict) -> str:
    def r(m):
        lab = m.group(1)
        if lab.endswith("-k10"):
            return nums.get(lab[:-4], "?") + "\\,(K10)"
        return nums.get(lab, "?")
    body = re.sub(r"\\(?:eq)?ref\{([^}]*)\}", r, body)
    body = re.sub(r"\\label\{[^}]*\}", "", body)
    body = re.sub(r"\\cite[pt]?\{[^}]*\}", "[cit.]", body)
    body = body.replace("\\input{generated/", "\\input{" + os.path.relpath(PAPER_DIR, OUT) + "/generated/")
    return body


def preamble(tex: str) -> str:
    pre = tex[:tex.index(r"\begin{document}")]
    pre = re.sub(r"\\title\{.*?\}\n\n\\author\{.*?\n\}\n", "", pre, flags=re.S)
    pre = pre.replace(r"\usepackage[preprint]{neurips_2026}", r"\usepackage[preprint]{neurips_2026}" + "\n" + r"\usepackage{float}" + "\n" + r"\usepackage{caption}")
    return pre + "\\graphicspath{{" + os.path.relpath(PAPER_DIR, OUT) + "/}{./}}\n"


def build() -> Path:
    tex = (PAPER_DIR / "paper.tex").read_text()
    nums = aux_numbers()
    orig = floats(tex)
    k10 = {}
    for f in sorted(p for p in OUT.glob("k10_*.tex") if p.name != "k10_vs_paper.tex"):
        for x in floats(f.read_text()):
            k10.setdefault(x["key"], []).append(x)
    for d in ("figures_k10",):
        (OUT / d).mkdir(exist_ok=True)
    for png in (EVAL_DIR / "figures").glob("*.png"):
        shutil.copy(png, OUT / "figures_k10" / png.name)
    body = [preamble(tex), r"\begin{document}", TEST_INTRO if SPLIT == "test" else INTRO]
    used = set()
    for x in orig:
        key = x["key"]
        stem = key[4:] if key and key.startswith("img:") else None
        num = nums.get(key) or UNNUMBERED_FIG.get(stem, "?")
        kind = "Table" if x["kind"] == "table" else "Figure"
        cap = re.search(r"\\caption\{(.{0,90})", x["body"])
        short = re.sub(r"[\\{}$]|textbf|emph|texttt", "", cap.group(1)).split(". ")[0] if cap else ""
        if len(short) > 70:
            short = short[:70].rsplit(" ", 1)[0] + " ..."
        body.append(r"\clearpage" if x["kind"] == "figure" or len(x["body"]) > 2500 else r"\bigskip")
        body.append(r"\section*{" + f"{kind} {num}" + (f" --- {short}" if short else "") + "}")
        body.append(r"\noindent\textbf{Paper (original: held-out test groups, $k\le5$, Llama-3.1-8B and Qwen3-8B, 20 responses)}")
        cnt = "table" if x["kind"] == "table" else "figure"
        body.append(r"\renewcommand{\the" + cnt + "}{" + num + "}")
        body.append(r"\begin{" + x["kind"] + "}[H]" + fix_refs(x["body"], nums) + r"\end{" + x["kind"] + "}")
        note = NOTES.get(key) or (NOTES.get("img:overview") if key == "fig:overview" else None)
        if note:
            body.append(r"\noindent\textit{" + note + "}\n")
        kk = k10_key(key) if key else None
        if kk and stem:  # figure keyed by image file
            kk = "img:" + stem
        if key and key.startswith("fig:") and x["img"]:
            kk = "img:" + Path(x["img"]).stem
        cands = k10.get(kk, [])
        if key == "fig:pairs":
            cands = k10.get("fig:pairs-k10", [])
        if key == "tab:posA":
            cands = [y for v in k10.values() for y in v if "Pos-A (part" in y["body"]]
        if key == "tab:DA":
            cands = [y for v in k10.values() for y in v if "D-A, " in y["body"]]
        if key == "tab:posCs":
            cands = [y for v in k10.values() for y in v if "Pos-C (Panel B numbers), " in y["body"]]
        if not cands and x["img"] and (OUT / "figures_k10" / (Path(x["img"]).stem + ".png")).exists():
            b = x["body"].replace(x["img"], "figures_k10/" + Path(x["img"]).stem + ".png")
            b = b.replace("\\caption{", "\\caption{K10 version (" + K10_FIG_NOTE + "). Original caption: ", 1)
            cands = [{"kind": "figure", "body": b, "img": None}]
        if cands:
            body.append(r"\noindent\textbf{" + K10_HEAD + "}")
            for y in cands:
                used.add(id(y))
                body.append(r"\renewcommand{\the" + cnt + "}{" + num + r"\,(K10)}")
                b = y["body"]
                if y["img"]:
                    b = b.replace("{figures_k10/", "{figures_k10/").replace("{figures/test/", "{figures_k10/")
                body.append(r"\begin{" + y["kind"] + "}[H]" + fix_refs(b, nums) + r"\end{" + y["kind"] + "}")
        elif not note:
            body.append(r"\noindent\textit{No K10 version (see the notes at the start).}" + "\n")
    body.append(r"\end{document}")
    out = OUT / "k10_vs_paper.tex"
    out.write_text("\n".join(body) + "\n")
    return out


K10_HEAD = ("K10 (22 held-out test groups, $k=1..10$, Llama-3.1-8B and Gemma-2-2B, 5 responses)" if SPLIT == "test" else
            "K10 (50 training groups, $k=1..10$, Llama-3.1-8B and Gemma-2-2B, 5 responses; predictor scores are grouped-CV out-of-fold)")
K10_FIG_NOTE = ("22 held-out test groups, $k=1..10$, Llama-3.1-8B (blue) and Gemma-2-2B (green), 5 responses; observed "
                "outcomes; strata and $k$ ranges follow the K10 test design") if SPLIT == "test" else ("50 training groups, $k=1..10$, Llama-3.1-8B (blue) and Gemma-2-2B (green), 5 responses; observed "
                "outcomes; strata and $k$ ranges follow the K10 training design")


INTRO = r"""
\begin{center}{\Large\bfseries K10 re-run of every table and figure in\\[2pt]
``Will It Follow the Rules?'' (NeurIPS-format draft, 24 Nov 2026)}\\[6pt]
\normalsize Llama-3.1-8B-Instruct and Gemma-2-2B-it, $k=1..10$ rules per prompt, training groups only\end{center}

\paragraph{What this is.} Each table and figure of the paper appears in the paper's order with its number, first as
published and then rebuilt on the 10-rule (K10) main dataset (\texttt{pilots/high\_k/PRESPEC.md}). The K10 numbers come
from \texttt{results/k10\_paper/tables/}; the code is \texttt{src/mife/k10paper/}.

\paragraph{What changed.} (1) Rules per prompt: $k=1..10$ from 10-rule pools (6 frozen + 4 new rules per group), 2,500
ordered configurations per task. (2) Generators: Llama-3.1-8B-Instruct (same checkpoint) and Gemma-2-2B-it instead of
Qwen3-8B. (3) 5 verified responses per prompt instead of 20, so per-prompt rates are coarser and noise floors larger.
(4) Features from the same pass definition run on CUDA (Betty) instead of Apple MPS. (5) The orders at $k=6$ and $k=10$
are near-COAs (PRESPEC deviation).

\paragraph{Held-out test groups are not used.} The paper's results are held-out scores on the 22 S3 test groups. For K10
those groups' labels, features and predictions are sealed until a K10 test pre-specification is frozen and the project
owner says go. Every K10 number here therefore uses the 50 S3 training groups: Evaluation~1 and 2 score the grouped
5-fold cross-validation out-of-fold predictions at the CV-selected settings (each prediction comes from heads fitted on
the other 40 groups), and the bootstrap resamples the 50 training pools. Settings were selected on the same folds, so
these estimates may be optimistic; they are not held-out results and should not be read as replacing the paper's test
numbers. Because the training design has only the chain subsets (the all-subsets expansion exists only for the sealed
test groups), strict append contrasts exist only at $1\to2$ through $4\to5$, $7\to8$ and $8\to9$, and strict companion
replacements only at $k=2,3,5,6,7$.

\paragraph{Fitting.} The V2 recipe is copied unchanged (\texttt{src/mife/k10paper/recipe\_k10.yaml}, hash recorded before
selection): 15 per-type ridge-logistic heads, the same grids, tie rule, fallback, one boundary expansion, layer search
over five depths (Llama rows 8/12/16/24/33, Gemma-2B rows 7/10/13/20/27) and the incremental rule for comparisons 5--8.
"""


TEST_INTRO = r"""
\begin{center}{\Large\bfseries K10 re-run of every table and figure in\\[2pt]
``Will It Follow the Rules?'' (NeurIPS-format draft, 24 Nov 2026)}\\[6pt]
\normalsize Llama-3.1-8B-Instruct and Gemma-2-2B-it, $k=1..10$ rules per prompt, 22 held-out test groups\end{center}

\paragraph{What this is.} Each table and figure of the paper appears in the paper's order with its number, first as
published and then rebuilt on the 10-rule (K10) main dataset (\texttt{pilots/high\_k/PRESPEC.md}), scored on the same
22 held-out S3 test groups as the paper. Numbers come from \texttt{results/k10\_paper/test/tables/}; code is
\texttt{src/mife/k10paper/}. The test groups were opened on 2026-11-27 after the project owner's approval, under a
pre-specification frozen and hashed first (\texttt{results/k10\_paper/prespec/}).

\paragraph{What changed.} (1) $k=1..10$ rules per prompt from 10-rule pools (6 frozen + 4 new rules per group); the test
groups carry every subset of their pools (1,023 per pool, 11,750 ordered configurations per task). (2) Generators:
Llama-3.1-8B-Instruct (same checkpoint) and Gemma-2-2B-it instead of Qwen3-8B. (3) 5 verified responses per prompt
instead of 20, so per-prompt rates are coarser and noise floors larger. (4) Features from the same pass definition run
on CUDA instead of Apple MPS. (5) Near-COA orders at $k=6$ and $k=10$; the added test subsets use $2k$ Williams orders.

\paragraph{Fitting.} The paper's recipe is reused unchanged: the same penalty grids, five-depth layer search, tie rule,
fallback, boundary expansion and incremental rule for comparisons 5--8, selected by grouped 5-fold cross-validation on
the 50 training groups and refitted on all 50 before the test groups were opened. Chosen layers and penalties can
differ from the paper's; they are listed in the cross-validation table at the end.
"""


SUBS_FIG = [("$k=2..5$", "$k=2..10$"), ("$k = 2..5$", "$k=2..10$"), ("$k=1..5$", "$k=1..10$"), ("Llama and Qwen", "Llama and Gemma-2B"),
            ("3$\\to$4 and 4$\\to$5 cover only COA orders with an exact prefix.", ""),
            ("22 held-out groups", "22 held-out test groups"), ("COA-balanced", "order-balanced")]


def build_only() -> Path:
    """K10-only document: every exhibit of the paper, in the paper's order and numbering, with only the K10 version."""
    tex = (PAPER_DIR / "paper.tex").read_text()
    nums = aux_numbers()
    orig = floats(tex)
    k10 = {}
    for f in sorted(p for p in OUT.glob("k10_*.tex") if not p.name.startswith("k10_vs_paper") and p.name != "k10_results.tex"):
        for x in floats(f.read_text()):
            k10.setdefault(x["key"], []).append(x)
    (OUT / "figures_k10").mkdir(exist_ok=True)
    for png in (EVAL_DIR / "figures").glob("*.png"):
        shutil.copy(png, OUT / "figures_k10" / png.name)
    body = [preamble(tex), r"\begin{document}", ONLY_INTRO_TEST if SPLIT == "test" else ONLY_INTRO_TRAIN,
            __import__("mife.k10paper.ev.failure", fromlist=["x"]).latex(), r"\section*{Main results: can we predict which rules will break?}"]
    pending = []
    for x in orig:
        key = x["key"]
        if key == "fig:overview":
            body.append(r"\section*{Appendix}")
            continue
        stem = key[4:] if key and key.startswith("img:") else None
        num = nums.get(key) or UNNUMBERED_FIG.get(stem, "?")
        cnt = "table" if x["kind"] == "table" else "figure"
        kk = "img:" + stem if stem else (k10_key(key) if key else None)
        if key and key.startswith("fig:") and x["img"]:
            kk = "img:" + Path(x["img"]).stem
        cands = k10.get(kk, [])
        if key == "fig:pairs":
            cands = k10.get("fig:pairs-k10", [])
        if key == "tab:posA":
            cands = [y for v in k10.values() for y in v if "Pos-A (part" in y["body"]]
        if key == "tab:DA":
            cands = [y for v in k10.values() for y in v if "D-A, " in y["body"]]
        if key == "tab:posCs":
            cands = [y for v in k10.values() for y in v if "Pos-C (Panel B numbers), " in y["body"]]
        if key == "tab:predictors":
            b = x["body"].replace("Comparisons 5--8, which add a block to a fixed predictor, are defined in Appendix~\\ref{app:incremental}.",
                                  "Comparisons 5--8 (adding a block to a fixed predictor) are in the appendix. Block widths: "
                                  "H = 4,096 (Llama) and 2,304 (Gemma-2B); A = 1,024 (Llama, 32 layers $\\times$ 32 heads) and 208 "
                                  "(Gemma-2B, 26 $\\times$ 8); P = R = 1,024; S = 20.")
            cands = [{"kind": "table", "body": b, "img": None}]
        if not cands and x["img"] and (OUT / "figures_k10" / (Path(x["img"]).stem + ".png")).exists():
            b = x["body"].replace(x["img"], "figures_k10/" + Path(x["img"]).stem + ".png")
            for a_, b_ in SUBS_FIG:
                b = b.replace(a_, b_)
            if SPLIT != "test":
                b = b.replace("held-out test groups", "training groups").replace("held-out", "50 training groups")
            cands = [{"kind": "figure", "body": b, "img": None}]
        if not cands:
            pending.append(f"{'Table' if cnt == 'table' else 'Figure'} {num}")
            body.append(r"\noindent\textit{" + ("Table" if cnt == "table" else "Figure") + f" {num}: "
                        + "pending (needs the fitted predictors).}\n\n\\bigskip")
            continue
        for y in cands:
            body.append(r"\renewcommand{\the" + cnt + "}{" + num + "}")
            b = y["body"].replace("{figures/test/", "{figures_k10/")
            b = re.sub(r"\\caption\{K10\.? ?", r"\\caption{", b)
            b = fix_refs(b, nums).replace("\\,(K10)", "")
            b = re.sub(r"Llama\s+and\s+Qwen", "Llama and Gemma-2B", b)
            b = re.sub(r"\bQwen\b", "Gemma-2B", b)
            b = re.sub(r"\s*\bK10\b\.?", "", b)
            b = re.sub(r"\\caption\{\s*([a-z])", lambda m: "\\caption{" + m.group(1).upper(), b)
            body.append(r"\begin{" + y["kind"] + "}[H]" + b + r"\end{" + y["kind"] + "}")
    body.append(r"\end{document}")
    out = OUT / "k10_results.tex"
    out.write_text("\n".join(body) + "\n")
    print("pending:", pending)
    return out


_ONLY_COMMON = r"""
\paragraph{Data.} 72 groups of three ManyIFEval tasks; each group has a pool of 10 pairwise-compatible exact rules
(the largest compatible set of the 15 types). Prompts carry $k=1..10$ rules in balanced orders (exact
column-orthogonal arrays, near-balanced at $k=6$ and $k=10$). Each prompt was answered 5 times by each generator
(Llama-3.1-8B-Instruct and Gemma-2-2B-it, vLLM, BF16) and every rule in every response was checked by its official
verifier. The 50 training groups carry 10 nested rule chains (2,500 ordered configurations per task); the 22 test
groups carry every subset of their pools (11,750 per task).

\paragraph{Predictors.} Ridge-logistic heads, one per rule type, on the structure block S plus a prompt
representation: frozen BGE-M3 prompt embedding (B1), plus the exact rule's embedding (B2), the generator's
final-prompt-token hidden state (H1, H2) or its max attention to the rule's tokens over all layers and heads (A2).
Penalties and the hidden-state layer are chosen by grouped 5-fold cross-validation on the 50 training groups.
"""
ONLY_INTRO_TEST = (r"""
\begin{center}{\Large\bfseries Will It Follow the Rules? Results for up to 10 rules per prompt}\\[6pt]
\normalsize Llama-3.1-8B-Instruct and Gemma-2-2B-it, 22 held-out test groups\end{center}
""" + _ONLY_COMMON + r"""
\paragraph{Evaluation.} Heads are refitted on all 50 training groups and scored once on the 22 held-out test groups,
opened on 2026-11-27 under a pre-specification frozen and hashed beforehand. Intervals: paired 22-pool cluster
bootstrap (10,000 draws), pointwise. Table and figure numbers follow the paper draft's layout.
""")
ONLY_INTRO_TRAIN = (r"""
\begin{center}{\Large\bfseries Will It Follow the Rules? Results for up to 10 rules per prompt}\\[6pt]
\normalsize Llama-3.1-8B-Instruct and Gemma-2-2B-it, 50 training groups (cross-validated)\end{center}
""" + _ONLY_COMMON)


if __name__ == "__main__":
    print(build_only())
