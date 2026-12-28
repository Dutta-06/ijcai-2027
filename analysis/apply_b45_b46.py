b = open("paper/body.tex").read()
def rb(a, c):
    global b
    assert b.count(a) == 1, (b.count(a), a[:80]); b = b.replace(a, c)
rb(r"ResNet-18, CIFAR-10 & $32\times$ & 28.8\cD & 48.8\cU & 82.8 & 30.8\cD & \textbf{83.5} & \textbf{83.5} & $+54.7$ \\",
   r"ResNet-18, CIFAR-10 & $32\times$ & 28.8\cD & 49.3\cU & 83.0 & 30.7\cD & \textbf{83.5} & \textbf{83.5} & $+54.7$ \\")
rb(r"Largest shortfall from best & & 54.7 & 34.7 & 3.4 & 52.7 & 5.8 & \textbf{1.4} & \\", r"Largest shortfall from best & & 54.7 & 34.2 & 3.4 & 52.8 & 5.8 & \textbf{1.4} & \\")
rb(r"so $0.8$ trains well at 16 times the batch and diverges at 32 times, and picking a safe value already needs our condition.",
   r"so $0.8$ trains well at 16 times the batch and diverges at 32 times, and $0.5$ holds at 32 times and collapses at the momenta of a 48-fold scale-up, where our rule stays healthy and 17 points ahead (Appendix~E). Picking a safe value already needs our condition.")
rb(r"At 8,192 the features' $\rho$ stays near $0.5$ over the 600 steps and the run stays uniform, as Theorem~\ref{thm:A} predicts (Appendix~E).",
   r"At 8,192 the run stays uniform, as Theorem~\ref{thm:A} predicts for its $\rho$ near $0.5$ (Appendix~E).")
open("paper/body.tex", "w").write(b)
s = open("paper/supplement.tex").read()
def rs(a, c):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, c)
rs(r" & & No scaling & 16.7 & 62.0 & 39 (uniform) & 2 \\", r" & & No scaling & 16.7 & 62.9 & 39 to 69 (uniform) & 3 \\")
rs(r" & & Fixed $m=0.5$ & 2.77 & 85.1 & 778 & 1 \\", r" & & Fixed $m=0.5$ & 2.77 & 85.4 & 778 to 904 & 3 \\")
rs(r" & & Fixed $m=0.8$ & 1.11 & 29.5 & 5 (diverged) & 1 \\", r" & & Fixed $m=0.8$ & 1.11 & 29.9 & 5 to 8 (diverged) & 3 \\")
rs(r"On the other rows our rule gives $83.4$, $83.6$ and $83.5\%$ on CIFAR-10 at $32\times$ and $4.4$ and $4.6\%$ for ViT-B, against $30.1$, $30.1$ and $26.1\%$ and $1.8$ and $1.6\%$ for the standard rule, and the alternatives were run with one seed there, so differences of a point or less between methods on those rows are within the spread of seeds.",
   r"On CIFAR-10 at $32\times$ every method has three seeds except Sinkhorn--Knopp, which has two, and every final state repeats across seeds. Our rule gives $83.4$, $83.6$ and $83.5\%$ (standard deviation $0.1$), a fixed centre momentum of $0.5$ gives $82.8$, $82.9$ and $83.4\%$ ($0.3$), and Sinkhorn--Knopp $83.2$ and $83.7\%$. The standard rule diverges in all three seeds with $30.1$, $30.1$ and $26.1\%$ ($2.3$), as does a fixed centre momentum of $0.8$ with $30.8$, $30.0$ and $31.3\%$ ($0.7$), and no scaling ends uniform with $49.3$, $48.2$ and $50.4\%$ ($1.1$). For ViT-B our rule gives $4.4$ and $4.6\%$ against $1.8$ and $1.6\%$ for the standard rule. The alternatives on the remaining rows were run with one seed, so differences of a point or less between methods on those rows are within the spread of seeds.")
rs("The 494 runs include", "The 517 runs include")
rs(r"B43 & Third seeds of all six methods for the five further families & 30 \\",
   "B43 & Third seeds of all six methods for the five further families & 30 \\\\\nB45 & Our rule, a fixed centre momentum of $0.5$, the standard rule and SK at the momenta of $48\\times$ to $128\\times$ scale-ups & 18 \\\\\nB46 & Further seeds of the alternatives on CIFAR-10 at $32\\times$ & 5 \\\\")
new = r"""\paragraph{Beyond the scales of Table 1.} A fixed centre momentum loses speed relative to the teacher as the scale-up grows, while our rule keeps pace. With ResNet-18 on CIFAR-10 under the recipe of the sweep of Table~\ref{tab:sweep} (batch 256, 20 epochs, constant $\beta=0.996^k$, $\tauT=0.04$), Table~\ref{tab:beyond} compares the two at the momenta of $48\times$ to $128\times$ scale-ups, where $x/x^\ast$ is $3.79$, $2.94$, $2.09$ and $1.66$ for our rule and $1.90$, $1.47$, $1.04$ and $0.83$ for a fixed centre momentum of $0.5$. At $48\times$ our rule is healthy, with 74 prototypes in use and a top share that never exceeds $0.28$, while the fixed centre momentum of $0.5$, healthy at $16\times$ and $32\times$, ends with five prototypes and $16.7$ points lower. Our rule stays ahead at every larger scale, by $4.4$, $6.0$ and $4.2$ points on average. From $64\times$ on both centring methods lose prototypes, our rule keeping 4 to 24 and the fixed momentum 3 to 17, which is the range beyond about $40\times$ where Lemma~\ref{lem:momentum} guarantees no centre momentum. Sinkhorn--Knopp stays healthy there with about 1{,}500 prototypes and $63\%$, so it is the method to use at such scales. The standard rule collapses in the first epochs and diverges within five at every scale. These runs change the momenta only, and $48\times$ and $64\times$ have one seed.

\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
Scale & Ours & Fixed $m=0.5$ & Standard & SK \\
\midrule
$48\times$ & 57.1 (74) & 40.4 (5) & 28.8 (5) & -- \\
$64\times$ & 49.3 (23) & 44.9 (17) & 32.9 (4) & 63.2 (1530) \\
$96\times$ & 41.8 (10, 22) & 35.8 (8, 5) & 30.7 (4) & -- \\
$128\times$ & 41.9 (24, 4) & 37.6 (3, 3) & 29.6 (4) & 63.1 (1523) \\
\bottomrule
\end{tabular}
\caption{Nearest-neighbour accuracy in percent, with the prototypes in use at the end in brackets, at the momenta of scale-ups beyond those of Table~1 of the paper (ResNet-18, CIFAR-10, the recipe of Table~\ref{tab:sweep}). Two prototype counts are two seeds, and the accuracy is then their mean. The standard rule is evaluated where it diverges. -- means not run. SK is Sinkhorn--Knopp normalisation.}
\label{tab:beyond}
\end{table}

"""
a = r"\paragraph{Real large batches.}"; assert s.count(a) == 1
s = s.replace(a, new + a)
open("paper/supplement.tex", "w").write(s)
print("applied")
