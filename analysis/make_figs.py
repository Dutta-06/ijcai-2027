"""Paper figures from the logged runs. Usage: python3 -I figs/make_figs.py <dino_dir> <out_dir>"""
import sys, io, re, contextlib, runpy, os, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
DINO, OUT = sys.argv[1], sys.argv[2]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#1060ff", "#ff5014", "#00a87d", "#e89a00"
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}", "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "text.color": INK})

# Fig 1: m-beta phase diagram over the 148 logged runs
cwd = os.getcwd(); os.chdir(DINO)
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py")
os.chdir(cwd)
D = G["D"]
betas = sorted({b for *_, b in D})
random.seed(0)
fig, ax = plt.subplots(figsize=(3.3, 1.9))
for healthy, col, mk, lab in ((True, BLUE, "o", "healthy"), (False, ORANGE, "x", "not healthy")):
    xs = [x / xst for n, x, xst, ref, h, near, b in D if h == healthy]
    ys = [betas.index(b) + random.uniform(-0.22, 0.22) for n, x, xst, ref, h, near, b in D if h == healthy]
    ax.scatter(xs, ys, s=8, marker=mk, **(dict(facecolors="none", edgecolors=col) if mk == "o" else dict(color=col)), linewidths=0.8, label=lab, zorder=3)
ax.axvline(1.0, color=INK, lw=0.9, ls="--", zorder=2, label=r"$x^\ast$")
sys.path.insert(0, os.environ.get("CHECKER_DIR", "/home/user/ijcai-2027/checker"))
from stability_checker import momentum_bound
from matplotlib.patches import Rectangle
XR = [momentum_bound(round(b, 8), 2.5, 0.9) / 1.5 for b in betas]      # required ratio X/x* per teacher momentum (tau_t = 0.04)
for i, xr in enumerate(XR):
    ax.add_patch(Rectangle((xr, i - 0.5), 0.2 * xr, 1.0, color="#dcdcdc", lw=0, zorder=1))
    ax.plot([xr, xr], [i - 0.5, i + 0.5], color=AQUA, lw=1.5, zorder=2, **({"label": r"$X$"} if i == 0 else {}))
    if i + 1 < len(XR): ax.plot([xr, XR[i + 1]], [i + 0.5, i + 0.5], color=AQUA, lw=1.5, zorder=2)
ax.set_ylim(-0.5, len(betas) - 0.5)
ax.set_xscale("log"); ax.set_yticks(range(len(betas))); ax.set_yticklabels([f"{b:g}" for b in betas])
ax.set_xlabel(r"$x/x^\ast$"); ax.set_ylabel(r"teacher momentum $\beta$")
ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, frameon=False, handletextpad=0.3, handlelength=1.4, columnspacing=0.9, borderaxespad=0.1)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_phase.pdf", bbox_inches="tight", pad_inches=0.04); plt.close(fig)

# Fig 2: batch scaling on CIFAR-10 / ResNet-18, prototypes in use per epoch
def series(path, name):
    d = {}
    for line in open(path):
        m = re.search(rf"\] {re.escape(name)} ep(\d+) .*?nproto=(\d+) top=([\d.]+)", line)
        if m: d[int(m[1])] = (int(m[2]), float(m[3]))
    return sorted(d.items())
runs = [("$8\\times$, standard rule", f"{DINO}/kaggle_b7_stdout.txt", "KB8_emarule_m0.9", AQUA, "-"),
        ("$16\\times$, standard rule", f"{DINO}/kaggle_b7_stdout.txt", "KB16_emarule_m0.9", YELLOW, "-"),
        ("$32\\times$, standard rule", f"{DINO}/kaggle_b6a_stdout.txt", "KB32_emarule_m0.9", ORANGE, "-"),
        ("$32\\times$, ours", f"{DINO}/kaggle_b7_stdout.txt", "KB32_ours_m0.9pow32_seed1", BLUE, "-")]
fig, ax = plt.subplots(figsize=(3.3, 1.9))
for lab, p, n, col, ls in runs:
    s = [(e, v[0]) for e, v in series(p, n) if e <= 40]
    ax.plot([e for e, _ in s], [max(v, 1) for _, v in s], color=col, lw=1.6, ls=ls, label=lab)
    print(lab, len(s), s[:3], s[-1])
ax.plot([10], [2], marker="x", color=ORANGE, ms=5, mew=1.4)
ax.annotate("diverged", (10, 2), xytext=(11.2, 1.7), fontsize=9, color=INK2, va="center")
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("prototypes in use")
ax.grid(axis="y", color=GRID, lw=0.5)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=9, handlelength=1.4)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_batch.pdf"); plt.close(fig)
print("ok")
