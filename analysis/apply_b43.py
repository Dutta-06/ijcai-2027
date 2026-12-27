import json, re, statistics
T = json.load(open("b43_three_seed.json"))
FAM = [("mbv3_path", "MobileNetV3, PathMNIST"), ("mixer_eurosat", "MLP-Mixer, EuroSAT"), ("convnext_stl", "ConvNeXt-T, STL-10"), ("swin_tin", "Swin-T, Tiny-ImageNet"), ("maxvit_food", "MaxViT-T, Food-101")]
METH = ["ema", "noscale", "fixedm0.5", "fixedm0.8", "SK", "ours"]
def r1(x): return f"{x + 1e-9:.1f}"
SUP = {"U": r"\cU", "P": r"\cP", "D": r"\cC", "H": ""}
# ------------------------------------------------------------------ main text
b = open("paper/body.tex").read()
def rb(a, c, n=1):
    global b
    assert b.count(a) == n, (b.count(a), a[:80]); b = b.replace(a, c)
for f, name in FAM:
    means = {m: float(r1(T[f"{f}|{m}"]["mean"])) for m in METH}; best = max(means.values())
    cells = []
    for m in METH:
        c = T[f"{f}|{m}"]; v = r1(c["mean"]); core = (r"\textbf{%s}" % v) if means[m] == best else v
        cells.append(core + r"\sd{%s}" % r1(c["sd"]) + SUP[c["worst"]])
    gain = means["ours"] - means["ema"]
    new = f"{name}$^\\S$ & $16\\times$ & " + " & ".join(cells) + f" & $+{gain:.1f}$ \\\\"
    old = [l for l in b.split("\n") if l.startswith(name + r"$^\S$ & $16\times$")]; assert len(old) == 1
    b = b.replace(old[0], new)
rb(r"\newcommand{\cD}{$^{\infty}$}", r"\newcommand{\sd}[1]{{\tiny$\pm$#1}}\newcommand{\cD}{$^{\infty}$}")
rb(r"Rows not healthy & & 9 of 11 & 7 of 11 & \textbf{0 of 11} & 2 of 11 & 1 of 11 & \textbf{0 of 11} & \\", r"Rows not healthy & & 10 of 11 & 7 of 11 & \textbf{0 of 11} & 2 of 11 & 1 of 11 & \textbf{0 of 11} & \\")
rb(r"Largest shortfall from best & & 54.7 & 34.7 & 3.4 & 52.7 & 7.8 & \textbf{1.7} & \\", r"Largest shortfall from best & & 54.7 & 34.7 & 3.4 & 52.7 & 5.8 & \textbf{1.4} & \\")
rb(r"$^\S$DINO's schedules from base batch 64, 25 to 100 epochs.", r"$^\S$DINO's schedules from base batch 64, 25 to 100 epochs, three seeds, with the standard deviation after $\pm$.")
rb("stays within 1.7 points of the best method on every row", "stays within 1.4 points of the best method on every row")
rb("all twenty-three runs of our rule", "all twenty-eight runs of our rule")
rb("and is never more than 1.7 points behind.", "and is never more than 1.4 points behind.")
rb(r"Our rule is also stable across seeds, moving by 0.2 to 3.5 points where a fixed centre momentum of $0.8$ moves by 12.8 (Appendix~E).",
   r"Over three seeds its standard deviation is at most 1.8 points, against up to 7.2 for a fixed centre momentum of $0.8$ and 8.5 for the standard rule.")
rb("SK ends in uniform collapse on the satellite images, almost eight points below our rule,", "SK ends in uniform collapse on the satellite images in two of three seeds, almost six points below our rule,")
rb(r"and ten of the 12 \textsc{at risk} cells collapse.", r"and eleven of the 12 \textsc{at risk} cells collapse.")
open("paper/body.tex", "w").write(b)
# ------------------------------------------------------------------ supplement
s = open("paper/supplement.tex").read()
def rs(a, c, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, c)
SHORT = {"MobileNetV3, PathMNIST": "MobileNetV3, PathMNIST", "MLP-Mixer, EuroSAT": "MLP-Mixer, EuroSAT", "ConvNeXt-T, STL-10": "ConvNeXt-T, STL-10", "Swin-T, Tiny-ImageNet": "Swin-T, Tiny-IN", "MaxViT-T, Food-101": "MaxViT-T, Food-101"}
LAB = {"ema": "Standard", "noscale": "No scaling", "fixedm0.5": "Fixed $m=0.5$", "fixedm0.8": "Fixed $m=0.8$", "SK": "SK", "ours": "Ours"}
WORD = {"U": "uniform", "P": "partial", "D": "dominant"}
NUM = {1: "one seed", 2: "two seeds", 3: ""}
def note(labs):
    bad = [x for x in labs if x != "H"]
    if not bad: return ""
    parts = []
    for k in ("D", "U", "P"):
        n = labs.count(k)
        if n: parts.append(WORD[k] + (" in " + NUM[n] if n < 3 else ""))
    return " (" + ", ".join(parts) + ")"
i = s.index(r"\label{tab:mainfull}"); j = s.rfind(r"\begin{table", 0, i); k = s.index(r"\end{table", i)
L = s[j:k].split("\n")
for f, name in FAM:
    st = [n for n, l in enumerate(L) if l.startswith(SHORT[name] + r" & $16\times$ & Standard")]; assert len(st) == 1, (name, st)
    for off, m in enumerate(METH):
        l = L[st[0] + off]; c = l.split("&"); assert c[2].strip() == LAB[m], (c[2], LAB[m])
        cc = T[f"{f}|{m}"]
        c[4] = " " + r1(statistics.mean(cc["lin"])) + " "; c[5] = f" {min(cc['np'])} to {max(cc['np'])}{note(cc['lab'])} "; c[6] = r" 3 \\"
        L[st[0] + off] = "&".join(c)
s = s[:j] + "\n".join(L) + s[k:]
# three-seed table and the seed-spread paragraph
rows = []
for f, name in FAM:
    rows.append(SHORT[name] + " & " + " & ".join(f"${r1(T[f'{f}|{m}']['mean'])}\\pm{r1(T[f'{f}|{m}']['sd'])}$ {''.join(T[f'{f}|{m}']['lab'])}" for m in METH) + r" \\")
tab = (r"""\begin{table*}[t]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Backbone and data & Standard rule & No scaling & Fixed $m=0.5$ & Fixed $m=0.8$ & Sinkhorn--Knopp & Ours \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Nearest-neighbour accuracy in percent at $16\times$ on the five rows of Table~1 of the paper marked $^\S$, as mean and sample standard deviation over three seeds. The letters give the final state of each seed in order, H healthy, P partial and U uniform.}
\label{tab:threeseed}
\end{table*}

""")
i = s.index(r"\paragraph{Seed spread.}"); j = s.index("\n", i)
mx = T["mixer_eurosat|fixedm0.8"]["k"]
para = (r"\paragraph{Seed spread.} The five rows of Table~1 marked $^\S$ have three seeds for every method, and Table~\ref{tab:threeseed} gives the mean and standard deviation of their nearest-neighbour accuracy with the final state of each seed. "
        r"Our rule ends healthy in all fifteen runs with a standard deviation of at most $1.8$ points, and a fixed centre momentum of $0.5$ does so with at most $1.7$. "
        r"The standard rule ends partial or uniform in at least one seed on four of the five rows, with a standard deviation of up to $8.5$ points. A fixed centre momentum of $0.8$ reaches $7.2$ on MLP-Mixer, where its three seeds give $%s$, $%s$ and $%s\%%$. " % tuple(r1(x) for x in mx) +
        r"Our rule is the best method on MLP-Mixer and $0.1$ to $1.4$ points behind the best on the other four rows, behind a fixed centre momentum of $0.5$ on MobileNetV3 and ConvNeXt and behind Sinkhorn--Knopp on Swin and MaxViT. "
        r"On the other rows our rule gives $83.4$, $83.6$ and $83.5\%$ on CIFAR-10 at $32\times$ and $4.4$ and $4.6\%$ for ViT-B, against $30.1$, $30.1$ and $26.1\%$ and $1.8$ and $1.6\%$ for the standard rule, and the alternatives were run with one seed there, so differences of a point or less between methods on those rows are within the spread of seeds.")
s = s[:i] + tab + para + s[j:]
rs("The 464 runs include", "The 494 runs include")
rs(r"B37 & Second seeds of the alternatives for the five further families & 20 \\", "B37 & Second seeds of the alternatives for the five further families & 20 \\\\\nB43 & Third seeds of all six methods for the five further families & 30 \\\\")
rs(r"and ten of these 12 end collapsed, the two exceptions being the standard rule on ConvNeXt-T and MaxViT-T, where DINO's schedules lift $x$ above $X$ within four epochs.",
   r"and eleven of these 12 end collapsed in at least one seed, the exception being the standard rule on MaxViT-T, where DINO's schedules lift $x$ above $X$ within four epochs.")
open("paper/supplement.tex", "w").write(s)
print("applied")
