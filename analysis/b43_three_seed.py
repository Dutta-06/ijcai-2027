"""Three-seed means and standard deviations for the five further families (Table 1 rows marked with the section sign)."""
import re, json, statistics as st, glob
FAM = ["mbv3_path", "mixer_eurosat", "convnext_stl", "swin_tin", "maxvit_food"]
NAME = dict(mbv3_path="MobileNetV3, PathMNIST", mixer_eurosat="MLP-Mixer, EuroSAT", convnext_stl="ConvNeXt-T, STL-10", swin_tin="Swin-T, Tiny-ImageNet", maxvit_food="MaxViT-T, Food-101")
CUT = dict(mbv3_path=68, mixer_eurosat=97, convnext_stl=170, swin_tin=208, maxvit_food=128)
METH = ["ema", "noscale", "fixedm0.5", "fixedm0.8", "SK", "ours"]
def summary_rows(fn):
    out = {}
    for l in open(fn):
        m = re.match(r"^(B\d+_\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)", l)
        if m: out[m.group(1)] = dict(knn=float(m.group(2)), lin=float(m.group(3)), Hind=float(m.group(4)), np=int(m.group(6)), top=float(m.group(7)))
    return out
def maxtop(fn):
    out = {}
    for l in open(fn):
        m = re.search(r"\] (B\d+_\S+) ep(\d+) .*top=([\d.]+)", l)
        if m: out[m.group(1)] = max(out.get(m.group(1), 0.0), float(m.group(3)))
    return out
R, MT = {}, {}
for x in json.load(open("/home/user/ijcai-2027/results/logs/colab_b33_results.json"))["done"]:
    R[x["name"]] = dict(knn=x["knn"], lin=x["lin"], Hind=x["Hind"], np=x["nproto"], top=x["top"])
for fn in ["dino/kaggle_b33k_stdout.txt", "dino/kaggle_b33r_stdout.txt", "dino/kaggle_b37a_stdout.txt", "dino/kaggle_b37b_stdout.txt", "dino/kaggle_b37r_stdout.txt", "dino/kaggle_b37r2_stdout.txt",
           "dino/kaggle_b25_stdout.txt", "dino/kaggle_b26_stdout.txt", "dino/kaggle_b27_stdout.txt", "dino/kaggle_b34_stdout.txt", "dino/kaggle_b43a_stdout.txt", "dino/kaggle_b43b_stdout.txt"]:
    R.update(summary_rows(fn)); MT.update(maxtop(fn))
def label(f, r): return "D" if r["top"] >= 0.9 else "U" if r["Hind"] > 0.8 else "P" if r["np"] < CUT[f] else "H"
two = json.load(open("b37_two_seed.json"))
cells = {}
for f in FAM:
    for m in METH:
        ks, labs, nps, lins = [], [], [], []
        if m in ("ema", "ours"):
            for nm in (f"B2{5 if f in ('mbv3_path','mixer_eurosat') else 6 if f in ('convnext_stl','swin_tin') else 7}_{f}_16x_{m}", f"B34_{f}_16x_{m}_s1"):
                r = R[nm]; ks.append(r["knn"]); lins.append(100 * r["lin"]); labs.append(label(f, r)); nps.append(r["np"])
        else:
            for nm in (f"B33_{f}_16x_{m}", f"B37_{f}_16x_{m}_s1"):
                r = R[nm]; ks.append(r["knn"]); lins.append(100 * r["lin"]); labs.append(label(f, r)); nps.append(r["np"])
            t = two[f"{f}|{m}"]; assert max(abs(a_ - b_) for a_, b_ in zip(t["raw"], ks)) < 6e-4 and t["np"] == nps, (f, m, t, ks, nps)
        r = R[f"B43_{f}_16x_{m}_s2"]; ks.append(r["knn"]); lins.append(100 * r["lin"]); labs.append(label(f, r)); nps.append(r["np"])
        cells[(f, m)] = dict(k=[100 * x for x in ks], lab=labs, np=nps, lin=lins, mt2=MT.get(f"B43_{f}_16x_{m}_s2"))
ORDER = "DUPH"
print(f"{'row':24s} " + " ".join(f"{m:>16s}" for m in METH))
for f in FAM:
    line = []
    for m in METH:
        c = cells[(f, m)]; worst = min(c["lab"], key=ORDER.index); c["mean"] = st.mean(c["k"]); c["sd"] = st.stdev(c["k"]); c["worst"] = worst
        line.append(f"{c['mean']:5.1f}±{c['sd']:4.1f}{'' if worst == 'H' else worst:1s} {''.join(c['lab'])}")
    print(f"{NAME[f]:24s} " + " ".join(f"{x:>16s}" for x in line))
print("\nper-seed kNN of ours and standard, and prototypes:")
for f in FAM:
    print(f"  {NAME[f]:24s} ours {[round(x,1) for x in cells[(f,'ours')]['k']]} np {cells[(f,'ours')]['np']}   standard {[round(x,1) for x in cells[(f,'ema')]['k']]} np {cells[(f,'ema')]['np']} labels {cells[(f,'ema')]['lab']}")
print("\nseed-2 max top share over training:", {f"{f.split('_')[0]}:{m}": cells[(f, m)]["mt2"] for f in FAM for m in ("ema", "ours", "fixedm0.5")})
json.dump({f"{f}|{m}": c for (f, m), c in cells.items()}, open("b43_three_seed.json", "w"), indent=1)
# gaps
for f in FAM:
    best = max(cells[(f, m)]["mean"] for m in METH); o = cells[(f, "ours")]; s = cells[(f, "ema")]
    print(f"{NAME[f]:24s} ours {o['mean']:.1f}±{o['sd']:.1f}  gain over standard {o['mean']-s['mean']:+.1f}  behind best {best-o['mean']:.1f}  best: {[m for m in METH if abs(cells[(f,m)]['mean']-best)<1e-9]}")
print("seed spread (sd) by method, max over rows:", {m: round(max(cells[(f, m)]["sd"] for f in FAM), 1) for m in METH})
print("range (max-min) by method, max over rows:", {m: round(max(max(cells[(f, m)]["k"]) - min(cells[(f, m)]["k"]) for f in FAM), 1) for m in METH})
