"""Run the released stability checker on every cell of Table 1 and compare its verdict with the cell's final state."""
import re, sys, collections
sys.path.insert(0, "/home/user/ijcai-2027/checker")
import stability_checker as sc
b = open(sys.argv[1]).read()
i = b.index(r"\begin{table*}"); j = b.index(r"\end{table*}", i)
cols = ["standard", "no scaling", "fixed .5", "fixed .8", "SK", "ours"]
STATE = {"D": "diverged", "C": "dominant", "P": "partial", "U": "uniform", "": "healthy"}
rows = []
for l in b[i:j].split("\n"):
    c = [x.strip() for x in l.split("&")]
    if len(c) < 9 or "times" not in c[1]: continue
    k = int(re.search(r"(\d+)\\times", c[1]).group(1)); cells = []
    for cell in c[2:8]:
        st = re.search(r"\\c([DCPU])", cell); cells.append(None if cell == r"\nr" or not re.search(r"\d", cell) else STATE[st.group(1) if st else ""])
    rows.append((re.sub(r"\$.*|\\textsuperscript.*", "", c[0]).strip(), k, cells))
def cfg_for(row, k, method):
    recipe = not row.startswith("ViT")            # CIFAR rows and the five further families use DINO's schedules; the ViT rows are constant
    ep = 100.0
    base = dict(tau_t=0.04, tau_s=0.1, beta=0.996, beta1=0.9, epochs=ep, batch_scale=float(k))
    if recipe: base.update(tau_t_end=0.07, warmup_epochs=0.3 * ep, beta_schedule="cosine")
    if method == "standard": return sc.Config(m=0.9, scale_rule="ema", **base)
    if method == "ours": return sc.Config(m=0.9, scale_rule="ema+centring", **base)
    if method == "no scaling": return sc.Config(m=0.9, scale_rule="none", **base)
    if method == "SK": return sc.Config(m=0.9, scale_rule="ema", normalizer="sinkhorn", **base)
    m = 0.5 if method == "fixed .5" else 0.8      # fixed centre momentum with the scaled teacher: pass the scaled beta directly
    base.update(beta=0.996 ** k, batch_scale=1.0); return sc.Config(m=m, scale_rule="none", **base)
tally = collections.defaultdict(list)
for name, k, cells in rows:
    line = []
    for method, state in zip(cols, cells):
        if state is None: line.append("--"); continue
        r = sc.check(cfg_for(name, k, method)); v = r.verdict.split(" ")[0] + (" RISK" if r.verdict.startswith("AT") else "")
        v = "STABLE" if v.startswith("STABLE") else v
        near = "near" in r.verdict
        tally[(v, "SK" if method == "SK" else "none" if method == "no scaling" else "centring")].append((name, method, state, round(r.x0 / r.xstar0, 2) if method != "SK" else None, r.crossover_epoch, near))
        line.append(f"{v[:6]}{'~' if near else ''}/{state[:4]}")
    print(f"{name[:28]:28s} {k:3d}x  " + "  ".join(f"{x:13s}" for x in line))
print()
for key in sorted(tally):
    L = tally[key]; cnt = collections.Counter(s for _, _, s, _, _, _ in L)
    print(key, len(L), dict(cnt))
print("\nAT RISK cells:")
for name, method, state, xr, cross, near in tally[("AT RISK", "centring")]: print(f"  {name[:28]:28s} {method:9s} x/x* {xr}  crossover epoch {cross and round(cross, 1)}  -> {state}")
print("near-band STABLE cells:", [(n[:14], m, s) for n, m, s, _, _, near in tally[("STABLE", "centring")] if near])
