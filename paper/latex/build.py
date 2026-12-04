#!/usr/bin/env python3
"""Assemble the paper drafts into LaTeX and compile with tectonic.

Sources (single source of truth; edit those, not the generated .tex):
  abstract  -> paper/PAPER_STRATEGY.md section 8 (blockquote)
  sections  -> paper/drafts/sec1_introduction.md, sec2_related_work.md, sec3_4_methods.md, sec5_results.md,
               sec6_7_discussion_conclusion.md (only the text between the section heading and the notes)
  exhibits  -> exhibits.tex blocks below, inserted after named subsections
Run:  python3 paper/latex/build.py        (writes paper/latex/sections/*.tex, main.tex, main.pdf)
"""
import re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DRAFTS = PAPER / "drafts"
FIG = "../figures/outputs/"

SECTIONS = [  # file, start marker, end marker
    ("sec1_introduction.md", "## 1 Introduction", "## Section brief"),
    ("sec2_related_work.md", "## 2 Related work", "## Section brief"),
    ("sec3_4_methods.md", "## 3 Setup", "## Claim ledger"),
    ("sec5_results.md", "## 5 Results", "## Section brief"),
    ("sec6_7_discussion_conclusion.md", "## 6 Discussion", "## Section brief"),
]

EXHIBITS = {
    # inserted after the paragraph that ends the given subsection heading's first paragraph
    "1 Introduction": r"""
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{failure.pdf}
  \caption{\textbf{More instructions, more violations.} (A) Per-instruction violation rate by $k$. (B) Share of
  responses that follow every instruction (dots) and the share predicted if each instruction failed independently
  at its own rate (line). Test pools; 95\% pool-bootstrap intervals.}
  \label{fig:failure}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{design.pdf}
  \caption{\textbf{Design.} Each of 72 pools pairs three tasks with ten verifiable instructions; a prompt is a task
  plus $k=1$--$10$ ordered instructions, answered five times per model and scored by verifiers. Each contrast changes
  one thing. Text baselines (B1, B2) and hidden-state probes (H1, H2) forecast each instruction's violation
  probability before generation; fitted on 50 pools, evaluated once on 22 held-out pools.}
  \label{fig:design}
\end{figure}
""",

    "5.2 The probe ranks violations better than the text baselines": r"""
\begin{table}[t]
  \centering\small
  \caption{\textbf{Forecast quality on the 22 held-out pools.} Negative log-likelihood per response--instruction
  outcome (lower is better) and pooled AUROC. Paired differences with intervals are in the text and
  Appendix~D. Pre-specified.}
  \label{tab:levels}
  \begin{tabular}{lcccccc}
    \toprule
    & \multicolumn{2}{c}{Llama-3.1-8B} & \multicolumn{2}{c}{Gemma-2-2B} & \multicolumn{2}{c}{Gemma-2-9B} \\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
    Predictor & NLL & AUROC & NLL & AUROC & NLL & AUROC \\
    \midrule
    Structure only & 0.424 & 0.799 & 0.545 & 0.785 & 0.423 & 0.791 \\
    B1 = S+P       & 0.413 & 0.814 & 0.534 & 0.794 & 0.408 & 0.814 \\
    B2 = S+P+R     & 0.373 & 0.852 & 0.474 & 0.844 & 0.375 & 0.845 \\
    H1 = S+H       & 0.363 & 0.861 & 0.490 & 0.839 & 0.353 & 0.866 \\
    H2 = S+R+H     & 0.340 & 0.879 & 0.441 & 0.866 & 0.339 & 0.878 \\
    \bottomrule
  \end{tabular}
\end{table}
""",
    "5.3 Four factors move an instruction's risk, and the probe tracks the shifts": r"""
% Table 2 (factor sizes) removed 2026-12-03 to meet the page limit: every value is stated in Section 5.3 prose.
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{sizes_predictability.pdf}
  \caption{\textbf{How much of each factor's effect each predictor anticipates.} (A) Noise-free variance of the
  shifts in an instruction's risk under each controlled change that is explained by B2 (open) and H2 (filled),
  under the control of Section~4.4. (B) Paired gain H2$-$B2, 95\% percentile intervals from 10,000 bootstrap
  resamples of the 22 test pools. Exploratory, replicated on the training pools.}
  \label{fig:sizes}
\end{figure}
""",
    "5.4 The task effect is instruction-specific, and the probe captures it": r"""
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{task.pdf}
  \caption{\textbf{The task changes which instructions break.} (A) One unselected test pool (Llama): each line is
  one instruction's violation rate under the pool's three tasks (the three that vary most are coloured); the lines
  cross. (B) All pools, $k\ge 3$: noise-corrected standard deviation of the task effect shared by a list's
  instructions (squares) and specific to the instruction (circles). (C) Share of B2's noise-free error H2 removes
  on each. 95\% pool-bootstrap intervals; exploratory, replicated on the training pools.}
  \label{fig:task}
\end{figure}
""",
}


def body(fname, start, end):
    s = (DRAFTS / fname).read_text()
    i, j = s.index(start), s.index(end, s.index(start))
    return s[i:j]


def md_to_tex(md):
    md = md.replace("\n---\n", "\n")
    # headings: "## 3 Setup ..." -> "# Setup ...", "### 3.1 What ..." -> "## What ..." (keep a marker for exhibits)
    def head(m):
        level, num, title = m.group(1), m.group(2), m.group(3).strip()
        return ("#" if level == "##" else "##") + " " + title + " {#" + "sec" + num.replace(".", "-") + "}"
    md = re.sub(r"^(###?) (\d+(?:\.\d+)?) (.+)$", head, md, flags=re.M)
    md = md.replace("none.¹", "none.[^gemma]").replace("\n¹ ", "\n[^gemma]: ", 1)
    tex = subprocess.run(["pandoc", "-f", "markdown", "-t", "latex", "--wrap=preserve"], input=md,
                         capture_output=True, text=True, check=True).stdout
    # uncaptioned pandoc longtables (methods tables) must not consume table numbers
    tex = tex.replace("\\end{longtable}", "\\end{longtable}\n\\addtocounter{table}{-1}")
    return tex


def insert_exhibits(tex):
    for key, block in EXHIBITS.items():
        title = key.split(" ", 1)[1]
        pat = re.compile(r"(\\(?:sub)?section\{" + re.escape(title).replace("\\'", "'") + r"\}.*?\n\n.*?\n\n)", re.S)
        m = pat.search(tex)
        if not m:
            sys.exit(f"exhibit anchor not found: {key}")
        tex = tex[: m.end()] + block + "\n" + tex[m.end():]
    return tex


def appendix_tex():
    md = body("sec_appendix.md", "## A Design details", "## Ledger")
    md = md.replace("\n---\n", "\n")
    md = re.sub(r"^## ([A-H]) (.+)$", r"# \2", md, flags=re.M)
    tex = subprocess.run(["pandoc", "-f", "markdown", "-t", "latex", "--wrap=preserve"], input=md,
                         capture_output=True, text=True, check=True).stdout
    return tex.replace("\\textasciitilde{}", "~")


def main():
    (HERE / "sections").mkdir(exist_ok=True)
    # run natively: the system python3 may be an x86_64 build under Rosetta, whose children cannot load arm64 numpy
    r = subprocess.run(["arch", "-arm64", str(HERE.parents[1] / ".venv/bin/python"), str(HERE / "appendix_tables.py")],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit("appendix_tables.py failed:\n" + r.stderr[-2000:])
    (HERE / "sections" / "appendix.tex").write_text(appendix_tex())
    abstract = re.search(r"## 8\. Abstract.*?\n\n> (.+?)\n", (PAPER / "PAPER_STRATEGY.md").read_text(), re.S).group(1)
    text = "".join(md_to_tex(body(*s)) for s in SECTIONS)
    text = insert_exhibits(text)
    (HERE / "sections" / "body.tex").write_text(text)
    main_tex = r"""\documentclass{article}
\usepackage[preprint]{neurips_2026}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{hyperref}
\usepackage{url}
\usepackage{booktabs}
\usepackage{longtable,array,calc}
\usepackage{amsfonts,amsmath,amssymb}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{float}
\graphicspath{{""" + FIG + r"""}}
\usepackage{newunicodechar}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\newunicodechar{Δ}{\ensuremath{\Delta}}
\newunicodechar{≥}{\ensuremath{\geq}}
\newunicodechar{≤}{\ensuremath{\leq}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{×}{\ensuremath{\times}}
\newunicodechar{−}{\ensuremath{-}}
\newcommand{\figbox}[2]{\fbox{\parbox[c][#1][c]{\dimexpr\linewidth-2\fboxsep-2\fboxrule}{\centering\small\itshape #2}}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\hypersetup{colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black}

\title{[Working title] Forecasting Per-Instruction Violations from Pre-Generation Hidden States}
\author{Anonymous authors}

\begin{document}
\maketitle
\begin{abstract}
""" + abstract.replace("%", r"\%").replace("–", "--") + r"""
\end{abstract}

\input{sections/body.tex}

\bibliographystyle{plainnat}
\bibliography{../refs}

\clearpage
\appendix
\setcounter{table}{0}\renewcommand{\thetable}{A\arabic{table}}
\setcounter{figure}{0}\renewcommand{\thefigure}{A\arabic{figure}}
\input{sections/appendix.tex}
\end{document}
"""
    (HERE / "main.tex").write_text(main_tex)
    r = subprocess.run(["tectonic", "--keep-logs", "main.tex"], cwd=HERE, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode:
        sys.exit("tectonic failed")


if __name__ == "__main__":
    main()
