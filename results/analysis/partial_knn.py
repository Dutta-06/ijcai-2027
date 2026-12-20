import runpy, io, contextlib, re, statistics as st
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py")
runs, D, final = G["runs"], G["D"], G["final"]
def group(n):
    for p in ("V_PD", "C_PD", "T_PD", "T_t0.06", "I_PD", "I_t0.06", "BS512"):
        if n.startswith(p): return p
    m = re.match(r"(K\d+)_", n)
    if m: return m[1]
    return "R18-C10"   # RB, PD, T4-6, L, F, W rounds are ResNet-18 on CIFAR-10
rows = []
for n, x, xs, ref, h, near, b in D:
    fe = final(runs[n]); k = runs[n].get("knn")
    lab = "H" if h else ("U" if fe["Hind"] > 0.8 else ("D" if fe["top"] >= 0.9 else "P"))
    rows.append((group(n), lab, k, near, b))
print("label counts", {l: sum(r[1] == l for r in rows) for l in "HPDU"})
tot_d = []; per = []
for g in sorted({r[0] for r in rows}):
    H = [r[2] for r in rows if r[0] == g and r[1] == "H" and r[2] is not None]
    P = [r[2] for r in rows if r[0] == g and r[1] == "P" and r[2] is not None]
    if H and P:
        d = st.mean(H) - st.mean(P); per.append((g, len(H), len(P), round(st.mean(H), 3), round(st.mean(P), 3), round(d, 3))); tot_d.append(d)
for p in per: print(p)
print("groups with both:", len(per), " healthy-minus-partial kNN, mean over groups", round(st.mean(tot_d), 3), " min", round(min(tot_d), 3), " max", round(max(tot_d), 3))
# near-boundary, slow-teacher ResNet-18/CIFAR-10 only
H = [r[2] for r in rows if r[0] == "R18-C10" and r[3] and (1 - r[4]) <= 0.03 and r[1] == "H"]
P = [r[2] for r in rows if r[0] == "R18-C10" and r[3] and (1 - r[4]) <= 0.03 and r[1] == "P"]
print("R18-C10 near-boundary slow teacher: H", len(H), round(st.mean(H), 3), " P", len(P), round(st.mean(P), 3))
