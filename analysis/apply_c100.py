b = open("paper/body.tex").read()
def rb(a, c):
    global b
    assert b.count(a) == 1, (b.count(a), a[:80]); b = b.replace(a, c)
rb(r"ResNet-18, CIFAR-100 & $32\times$ & 9.8\cD & 14.0\cU & 38.9 & 7.7\cD & \textbf{42.3} & 41.1 & $+31.3$ \\",
   r"ResNet-18, CIFAR-100 & $32\times$ & 7.7\cD & 15.1\cU & 39.7 & 6.4\cD & \textbf{43.2} & 41.8 & $+34.1$ \\")
rb(r"Largest shortfall from best & & 54.7 & 34.2 & 3.4 & 52.8 & 5.8 & \textbf{1.4} & \\", r"Largest shortfall from best & & 54.7 & 34.2 & 3.5 & 52.8 & 5.8 & \textbf{1.4} & \\")
rb("1.1 to 31 points on the other rows.", "1.1 to 34 points on the other rows.")
rb("trails by up to 3.4 points,", "trails by up to 3.5 points,")
open("paper/body.tex", "w").write(b)
s = open("paper/supplement.tex").read()
def rs(a, c):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, c)
rs(r"R18, CIFAR-100 & $32\times$ & Standard & 0.55 & 12.6 & 1 (diverged) & 1 \\", r"R18, CIFAR-100 & $32\times$ & Standard & 0.55 & 8.8 & 1 to 4 (diverged) & 3 \\")
rs(r" & & No scaling & 16.7 & 28.0 & 48 (uniform) & 1 \\", r" & & No scaling & 16.7 & 28.8 & 48 to 86 (uniform) & 3 \\")
rs(r" & & Fixed $m=0.5$ & 2.77 & 50.7 & 819 & 1 \\", r" & & Fixed $m=0.5$ & 2.77 & 51.3 & 819 to 867 & 3 \\")
rs(r" & & Fixed $m=0.8$ & 1.11 & 9.5 & 4 (diverged) & 1 \\", r" & & Fixed $m=0.8$ & 1.11 & 5.8 & 4 to 8 (diverged) & 3 \\")
rs(r" & & SK & -- & 54.6 & 1468 & 1 \\", r" & & SK & -- & 55.2 & 1454 to 1468 & 3 \\")
rs(r" & & Ours & 5.3 & 53.4 & 854 & 1 \\", r" & & Ours & 5.3 & 53.6 & 854 to 987 & 3 \\")
rs(r" & & SK & -- & 86.2 & 1411 & 2 \\", r" & & SK & -- & 86.2 & 1418 & 3 \\")
rs("every method has three seeds except Sinkhorn--Knopp, which has two, and every final state repeats across seeds.", "every method has three seeds, and every final state repeats across seeds.")
rs(r"Sinkhorn--Knopp $83.2$ and $83.7\%$.", r"Sinkhorn--Knopp $83.2$, $83.7$ and $83.6\%$ ($0.3$).")
a = r"and no scaling ends uniform with $49.3$, $48.2$ and $50.4\%$ ($1.1$)."
rs(a, a + r" On CIFAR-100 at $32\times$ every method also has three seeds and every final state repeats. Our rule gives $41.1$, $40.3$ and $43.9\%$ ($1.9$), Sinkhorn--Knopp $42.3$, $44.2$ and $43.2\%$ ($0.9$) and a fixed centre momentum of $0.5$ $38.9$, $39.5$ and $40.6\%$ ($0.9$). The standard rule diverges with $9.8$, $4.9$ and $8.3\%$ ($2.5$), a fixed centre momentum of $0.8$ with $7.7$, $5.9$ and $5.7\%$ ($1.1$), and no scaling ends uniform with $14.0$, $14.1$ and $17.2\%$ ($1.8$).")
rs(r"B46 & Further seeds of the alternatives on CIFAR-10 at $32\times$ & 5 \\", r"B46 & Further seeds on CIFAR-10 and CIFAR-100 at $32\times$ & 18 \\")
rs("The 525 runs include", "The 538 runs include")
open("paper/supplement.tex", "w").write(s)
print("applied")
