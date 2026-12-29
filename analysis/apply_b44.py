b = open("paper/body.tex").read()
def rb(a, c):
    global b
    assert b.count(a) == 1, (b.count(a), a[:80]); b = b.replace(a, c)
# Setup: the real 16k run is no longer untested
rb(r"This reproduces the momenta of DINO's recipe scaled by $k$ but not the gradient noise of batches of 16k or more. Scaling DINO's own base of 1,024 to 16k gives the same momenta, $\beta=0.938$ and $m=0.9$, and so the same $x=1.07\,x^\ast$. Batch size and noise act through the student's gain, which decides the outcome between $x^\ast$ and $X$, where the standard rule sits at 16 times, so a real 16k run remains untested.",
   r"Scaling DINO's own base of 1,024 to 16,384 gives the same momenta, $\beta=0.938$ and $m=0.9$, and so the same $x=1.07\,x^\ast$, and we run it on ImageNet-1k.")
# Table 1: new row after the ViT-B/8 row
rb(r"ViT-B/8, ImageNet-1k$^\P$ & $16\times$ & 0.3\cC & \nr & \nr & \nr & \nr & \textbf{2.0} & $+1.7$ \\",
   r"ViT-B/8, ImageNet-1k$^\P$ & $16\times$ & 0.3\cC & \nr & \nr & \nr & \nr & \textbf{2.0} & $+1.7$ \\" + "\n" +
   r"ViT-S/8, ImageNet-1k$^\|$ & $16\times$ & 0.5\cC & 1.0 & 1.4 & \nr & 1.6 & \textbf{1.9} & $+1.4$ \\")
rb(r"$^\P$5 epochs at $64\times64$ pixels, partly on other accelerators (Appendix~E).",
   r"$^\P$5 epochs at $64\times64$ pixels, partly on other accelerators (Appendix~E). $^\|$A real batch of 16,384 from DINO's base of 1,024, 20 epochs at $64\times64$ pixels.")
rb(r"$4.8\%$ (ViT-S/8) and $4.7\%$ (ViT-B/8), and the other rows have no base-batch run.", r"$4.8\%$ (ViT-S/8), $4.7\%$ (ViT-B/8) and $7.8\%$ ($^\|$), and the other rows have no base-batch run.")
# Results text
rb("all twenty-eight runs of our rule", "all thirty runs of our rule")
rb("more accurate than the standard rule on all twelve rows", "more accurate than the standard rule on all thirteen rows")
rb(r"Starting instead from a base batch of 256, a batch of 4,096 puts our rule 35 points above the standard rule on CIFAR-10, which collapses even at the unscaled learning rate (Appendix~E).",
   r"With a real batch of 16,384 from DINO's own base of 1,024 on ImageNet-1k, the standard rule collapses in both seeds, once onto a single prototype for the whole run, and ours stays healthy in both and is the most accurate method. From a base batch of 256, a batch of 4,096 puts our rule 35 points above the standard rule on CIFAR-10 (Appendix~E).")
rb("Our base batches lie below DINO's tuned 1,024.", "All but one of our base batches lie below DINO's tuned 1,024, and that run is short.")
open("paper/body.tex", "w").write(b)
# ---------------------------------------------------------------- supplement
s = open("paper/supplement.tex").read()
def rs(a, c):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, c)
rs(r"In our analysis the base batch enters only through the student's gain, by way of Adam's normaliser and the gradient noise, and $X$ is a worst case over that gain. What a real 16k batch may change is the learning around the loop, for example how fast the features develop, which our runs do not test.",
   r"In our analysis the base batch enters only through the student's gain, by way of Adam's normaliser and the gradient noise, and $X$ is a worst case over that gain. Table~\ref{tab:real16k} reports that scale-up with real batches on ImageNet-1k.")
rs(r"B46 & Further seeds of the alternatives on CIFAR-10 at $32\times$ & 5 \\", "B46 & Further seeds of the alternatives on CIFAR-10 at $32\\times$ & 5 \\\\\nB44 & Real batch of 16{,}384 from a base of 1{,}024, ImageNet-1k, six methods & 8 \\\\")
rs("The 517 runs include", "The 525 runs include")
rs(r" & & Ours & 8.7 & 4.8 & 294 to 304 & 2 \\" + "\n" + r"\midrule",
   r" & & Ours & 8.7 & 4.8 & 294 to 304 & 2 \\" + "\n" + r"\midrule" + "\n" +
   r"ViT-S/8, IN-1k, batch 16{,}384 & $16\times$ & Standard & 1.07 & 1.0 & 1 to 22 (dominant, partial) & 2 \\" + "\n" +
   r" & & No scaling & 16.7 & 2.4 & 451 & 1 \\" + "\n" + r" & & Fixed $m=0.5$ & 5.37 & 3.2 & 360 & 1 \\" + "\n" + r" & & SK & -- & 3.8 & 1499 & 1 \\" + "\n" +
   r" & & Ours & 8.7 & 4.3 & 425 to 436 & 2 \\" + "\n" + r"\midrule")
new = r"""\paragraph{A real batch of 16{,}384 from DINO's base.} DINO's defaults were tuned for a batch of 1{,}024. Table~\ref{tab:real16k} scales that base 16-fold with real batches, with ViT-S/8 on ImageNet-1k at $64\times64$ pixels for 20 epochs, constant schedules, $\tauT=0.04$ and the learning rate scaled with the square root of the batch. A step at 16{,}384 accumulates gradients over 128 chunks of 128 images, and the centre averages over the whole batch. The reference at 1{,}024 uses 671 prototypes, so the healthy cut-off is 268. The standard rule collapses in both seeds. One seed puts every image on a single prototype from the second epoch to the last, and the other uses between 8 and 31 prototypes throughout. Our rule is healthy in both seeds, with 425 and 436 prototypes and a top share that never exceeds $0.11$, and it is the most accurate method at this batch, at $1.9\%$ on average against $0.5\%$ for the standard rule, $1.6\%$ for Sinkhorn--Knopp, $1.4\%$ for a fixed centre momentum of $0.5$ and $1.0\%$ for no scaling. Every run at 16{,}384 is far below the reference, because in 20 epochs it takes 1{,}560 steps against 25{,}020, a cost of the short schedule that all methods share.

\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrl@{}}
\toprule
Method & Batch & $k$-NN & Linear & Prototypes & Final state \\
\midrule
Reference & 1{,}024 & 7.8 & 15.6 & 671 & healthy \\
Ours, seed 0 & 16{,}384 & 1.8 & 3.9 & 425 & healthy \\
Ours, seed 1 & 16{,}384 & 2.1 & 4.7 & 436 & healthy \\
Standard, seed 0 & 16{,}384 & 0.7 & 1.5 & 22 & partial \\
Standard, seed 1 & 16{,}384 & 0.2 & 0.4 & 1 & dominant \\
Fixed $m=0.5$ & 16{,}384 & 1.4 & 3.2 & 360 & healthy \\
SK & 16{,}384 & 1.6 & 3.8 & 1499 & healthy \\
No scaling & 16{,}384 & 1.0 & 2.4 & 451 & healthy \\
\bottomrule
\end{tabular}
\caption{A real batch of 16{,}384 scaled from DINO's base of 1{,}024, with ViT-S/8 on ImageNet-1k at $64\times64$ pixels for 20 epochs. Accuracies are in percent. SK is Sinkhorn--Knopp normalisation.}
\label{tab:real16k}
\end{table}

"""
a = r"\paragraph{Real large batches.}"; assert s.count(a) == 1
s = s.replace(a, new + a)
open("paper/supplement.tex", "w").write(s)
print("applied")
