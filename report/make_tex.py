"""Writes report/Report.tex from the text in make_report.py (run: .venv-dr/bin/python report/make_tex.py)."""
import re, runpy, sys
sys.argv = ["x", "9.4"]
g = runpy.run_path("report/make_report.py")
def tx(s):
    s = s.replace("&nbsp;", " ")
    s = re.sub(r"<b>(.*?)</b>", r"\\textbf{\1}", s); s = re.sub(r"<i>(.*?)</i>", r"\\emph{\1}", s)
    for a, b in (("&", r"\&"), ("%", r"\%"), ("×", r"$\times$"), ("“", "``"), ("”", "''"), ("’", "'"), ("–", "--"), ("_", r"\_"), ("ö", r'\"o')): s = s.replace(a, b)
    return s.replace(r"\textbf{\&", r"\textbf{&")
R = g["REFS"]
T = g["TABLE"]
tex = r"""\documentclass[9pt,a4paper]{article}
\usepackage[margin=12mm,top=8mm,bottom=7mm]{geometry}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{microtype,url,enumitem,xcolor}
\usepackage[colorlinks=true,urlcolor=blue]{hyperref}
\usepackage{titlesec}\titleformat{\section}{\bfseries\color[HTML]{1b3a6b}}{}{0pt}{}\titlespacing*{\section}{0pt}{3pt}{1pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{1.5pt}\pagestyle{empty}\linespread{0.96}
\setlist{nosep,leftmargin=10pt}
\begin{document}
\begin{center}{\large\bfseries\color[HTML]{1b3a6b} %s}\\[1pt]{\small Abhinav Yadav, Garima Papnai $|$ Graphics course project, IISc}\end{center}
\section{Problem statement}
%s
\section{Related work}
{\footnotesize\begin{enumerate}[label={[\arabic*]},leftmargin=18pt]
%s
\end{enumerate}}
\section{Work completed}
\begin{itemize}
%s
\end{itemize}
\section{Results and evaluation}
%s

\begin{center}\small\begin{tabular}{|l|r|r|r|}\hline
%s
\end{tabular}\end{center}
%s

%s
\section{Discussion}
%s
\section{Responsibilities of team members}
%s
\end{document}
""" % (tx(g["TITLE"]), tx(g["PROBLEM"]), "\n".join(r"\item " + tx(r_) for r_ in R), "\n".join(r"\item " + tx(w) for w in g["WORK"]), tx(g["RES_TEXT"]),
       " \\\\ \\hline\n".join(" & ".join(tx(c) for c in row) for row in T) + r" \\ \hline", tx(g["RES_PATTERNS"]), tx(g["RES_EVAL"]), tx(g["DISC"]), tx(g["RESP"]))
open("report/Report.tex", "w").write(tex); print("tex written")
