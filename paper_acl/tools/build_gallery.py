#!/usr/bin/env python3
"""Proposal gallery (2026-12-07): the four proposed main figures and the two main tables typeset with the unmodified ACL
style at true publication size, with draft captions, for the author's approval. Nothing in paper_acl/latex is changed.
Output: paper_acl/figures_proposed/gallery/main.pdf, page PNGs and contact_sheet.png.

  .venv-paper/bin/python paper_acl/tools/build_gallery.py
"""
import re, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PA = ROOT / "paper_acl"
G = PA / "figures_proposed/gallery"
G.mkdir(parents=True, exist_ok=True)
for f in ("acl.sty", "acl_natbib.bst", "numbers.tex"):
    shutil.copy(PA / "latex" / f, G / f)

# compact Table 2 (proposal): original predictors only; the +T rows move to the appendix (Figure 2B and prose carry them)
src = (PA / "latex/tables/overview.tex").read_text().splitlines()
out = []
for ln in src:
    if re.match(r"\s*& \+T &", ln):
        continue
    ln = ln.replace(r"\begin{tabular}{@{}ll*{3}{rcr}@{}}", r"\begin{tabular}{@{}l*{3}{rcr}@{}}")
    ln = ln.replace(r" & & \multicolumn{3}{c}{Llama-3.1-8B}", r" & \multicolumn{3}{c}{Llama-3.1-8B}")
    ln = ln.replace(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}")
    ln = ln.replace("Effect & Pair &", "Effect &").replace(" & Original &", " &")
    out.append(ln)
(G / "overview_compact.tex").write_text("\n".join(out) + "\n")

CAP = {
 1: r"Controlled design. A pool has three tasks, and every ordered instruction list built from it is posed with all three. Each matched contrast changes one property and scores the same target instruction X in both prompts. Lists are illustrative (Appendix A).",
 2: r"Where the instruction-list advantage lies (22 held-out pools, original lists; equal-weight mean of the three models). \textbf{A}: the real effect of each list change and the parts forecast by the original predictors, each share taken within a model before averaging; whisker: 95\% interval of the total captured share. \textbf{B}: probe advantage on each part before and after both predictors receive the structure table T; bars through the points: 95\% intervals; grey: single models. All intervals resample pools jointly for the three models. Corrected split; model-level estimates and alternative estimators in Appendix D. [F]; weights, +T and averages [P].",
 3: r"Ordered relationships between instructions. \textbf{A}: behavior only, no predictor. Tables of how one instruction type affects another are learned on training pools from appending and from position moves, then used to forecast companion replacements on the 22 held-out pools; points: gain in squared error over the reference forecast, with 95\% pool-bootstrap intervals [F]. \textbf{B}: share of the original task-general advantage (B2 $\rightarrow$ H2) closed when both predictors receive ordered-companion features, and the share remaining; whisker: 95\% interval; $\dagger$: a reliable advantage and closure also without quotation targets [P].",
 4: r"Task--instruction relationships (22 held-out pools; both predictors with the structure table). \textbf{A}, top: the real effect and the parts each predictor forecasts, as an equal-weight mean of the three models; bottom, on a different denominator: the share of the probe's additional advantage that is context-averaged, per model (frozen statement for the original pair [F]; shown for +T [P]). \textbf{B}: share of the context-averaged advantage that disappears when both predictors receive natural-response properties and then single-instruction compliance; line: 95\% interval of the total. Scaling corrected after the frozen run, which failed on Llama [P] (Appendix G).",
}
FIG = {1: "fig1_design", 2: "fig2_list", 3: "fig3_transfer", 4: "fig4_task"}
body = []
for i in (1, 2, 3, 4):
    body.append(f"\\begin{{figure*}}[t]\n\\centering\n\\includegraphics[width=\\textwidth]{{../{FIG[i]}}}\n\\caption{{{CAP[i]}}}\n\\end{{figure*}}\n")
t1 = (PA / "latex/tables/eval1.tex").read_text()
tex = r"""\documentclass[11pt]{article}
\usepackage[preprint]{acl}
\usepackage{times}\usepackage{latexsym}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{microtype}
\usepackage{graphicx}\usepackage{amsmath,amssymb}\usepackage{booktabs}\usepackage{xcolor}
\title{Proposed main-text exhibits (true ACL size; draft captions)}
\author{}
\date{}
\begin{document}
\maketitle
""" + body[0] + body[1] + r"""
\begin{table}[t]
\centering\small
""" + t1 + r"""
\caption{Probe minus text baseline on the 22 held-out pools (unchanged from the current draft).}
\end{table}
\begin{table*}[t]
\centering\small
\input{overview_compact}
\caption{Proposed compact Table 2: the four controlled effects with the original predictors (full held-out design). RMS: noise-corrected root-mean-square shift (points). Captured: share (\%) forecast by the text baseline $\rightarrow$ the probe. Adv.: baseline minus probe squared error ($\times$0.001). The +T rows move to the appendix.}
\end{table*}
\noindent This page shows Figures 1 and 2 and the two tables; the next page shows Figures 3 and 4. Body text is omitted.
\clearpage
""" + body[2] + body[3] + r"""
\noindent Figures 3 and 4.
\end{document}
"""
(G / "main.tex").write_text(tex)
r = subprocess.run(["tectonic", "main.tex"], cwd=G, capture_output=True, text=True)
print(r.stderr[-600:] if r.returncode else "built gallery")
subprocess.run([str(ROOT / ".venv-paper/bin/python"), str(ROOT / ".claude/skills/acl-paper-authoring/scripts/render_pages.py"), str(G / "main.pdf"),
                "--out", str(G / "pages"), "--dpi", "150"], check=True)
