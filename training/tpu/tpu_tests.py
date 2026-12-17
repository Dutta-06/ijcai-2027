# CPU equivalence tests for tpu_worker.py against the GPU worker (colab_dino_b13.py). Run: BACKEND=cpu python3 tpu_tests.py
import os, sys, math, re, types
os.environ.setdefault("BACKEND", "cpu"); os.environ.setdefault("NWORKERS", "1")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpu_worker as W
torch.set_num_threads(4)
ok = True
def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, info, flush=True); ok &= bool(cond)

# GPU worker source (classes only)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu", "colab_dino_b13.py")).read()
wsrc = src[src.index("WORKER_SRC = r'''") + len("WORKER_SRC = r'''"):src.index("\n'''\n")]
gpu_ns = {"__name__": "gpu_worker"}
exec("import math, copy\nimport numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision\nK = 4096\ndev = 'cpu'\n"
     + wsrc[wsrc.index("def _rope"):wsrc.index("@torch.no_grad()\ndef rho_of")], gpu_ns)
gpu_ns["dev"] = "cpu"
exec(wsrc[wsrc.index("@torch.no_grad()\ndef sinkhorn"):wsrc.index("@torch.no_grad()\ndef unique_protos")], gpu_ns)

# 1. resampling == affine_grid + grid_sample(bilinear, reflection, align_corners=False)
def gpu_geom(x, w, h, cx, cy, flip, out):
    n = x.shape[0]; theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = w * flip; theta[:, 0, 2] = cx; theta[:, 1, 1] = h; theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (n, 3, out, out), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
g = torch.Generator().manual_seed(0)
for (H, out, smin, smax) in [(96, 96, 0.4, 1.0), (96, 96, 0.05, 1.0), (32, 16, 0.05, 0.4), (32, 32, 0.4, 1.0), (96, 48, 0.9, 1.0)]:
    n = 64; x = torch.rand(n, 3, H, H, generator=g)
    area = torch.empty(n).uniform_(smin, smax, generator=g); logr = torch.empty(n).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)
    r = torch.exp(logr); w = torch.sqrt(area * r).clamp(max=1.0); h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(n, generator=g) * 2 - 1) * (1 - w); cy = (torch.rand(n, generator=g) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    a = gpu_geom(x, w, h, cx, cy, flip, out); b = W.resample(x, w * flip, cx, h, cy, out)
    check(f"resample H={H} out={out} smin={smin}", (a - b).abs().max() < 2e-5, f"max|diff|={(a - b).abs().max():.2e}")
# out-of-range shifts (exercise the reflection branch)
n = 32; x = torch.rand(n, 3, 40, 40, generator=g)
w = torch.rand(n, generator=g) * 1.5 + 0.2; h = torch.rand(n, generator=g) * 1.5 + 0.2
cx = torch.rand(n, generator=g) * 4 - 2; cy = torch.rand(n, generator=g) * 4 - 2; flip = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
a = gpu_geom(x, w, h, cx, cy, flip, 24); b = W.resample(x, w * flip, cx, h, cy, 24)
check("resample with reflection", (a - b).abs().max() < 2e-5, f"max|diff|={(a - b).abs().max():.2e}")

# 2. AdamWT == torch.optim.AdamW (two groups, changing lr and wd)
torch.manual_seed(1)
m1 = nn.Sequential(nn.Linear(20, 30), nn.GELU(), nn.Linear(30, 5)); m2 = __import__("copy").deepcopy(m1)
g1 = [p for p in m1.parameters() if p.ndim > 1], [p for p in m1.parameters() if p.ndim <= 1]
g2 = [p for p in m2.parameters() if p.ndim > 1], [p for p in m2.parameters() if p.ndim <= 1]
o1 = torch.optim.AdamW([{"params": g1[0], "weight_decay": 0.04}, {"params": g1[1], "weight_decay": 0.0}], lr=5e-4)
o2 = W.AdamWT([(g2[0], 0.04), (g2[1], 0.0)], lr=5e-4)
for s in range(40):
    lr = 5e-4 * min(1.0, (s + 1) / 10) * (1 + 0.3 * math.sin(s)); wd = 0.04 + 0.01 * s
    for gp in o1.param_groups: gp["lr"] = lr
    o1.param_groups[0]["weight_decay"] = wd; o2.set_lr(lr); o2.set_wd(0, wd)
    xb = torch.randn(16, 20); yb = torch.randint(0, 5, (16,))
    for mm, oo in ((m1, o1), (m2, o2)):
        oo.zero_grad(); F.cross_entropy(mm(xb), yb).backward(); oo.step()
d = max((p - q).abs().max().item() for p, q in zip(m1.parameters(), m2.parameters()))
check("AdamWT == torch.optim.AdamW (40 steps, changing lr/wd)", d < 1e-6, f"max|diff|={d:.2e}")

# 3. vendored ViT == torchvision ViT (identical init for a seed, identical forward)
for args in [(96, 12, 12, 6, 384, 1536), (96, 12, 12, 12, 768, 3072), (32, 4, 12, 3, 192, 768)]:
    torch.manual_seed(0); tv = torchvision.models.VisionTransformer(*args); tv.heads = nn.Identity()
    torch.manual_seed(0); vv = W.VisionTransformerV(*args); vv.heads = nn.Identity()
    sd1, sd2 = tv.state_dict(), vv.state_dict()
    same = list(sd1.keys()) == list(sd2.keys()) and all(torch.equal(sd1[k], sd2[k]) for k in sd1)
    x = torch.randn(4, 3, args[0], args[0])
    with torch.no_grad(): fo = (tv(x) - vv(x)).abs().max().item()
    check(f"ViT{args} identical init + forward", same and fo < 1e-5, f"keys={len(sd1)} fwd max|diff|={fo:.2e}")
# whole Net: GPU worker Net vs TPU worker Net, same seed -> identical parameters
for arch in ["vits96", "vits96m"]:
    for seed in (0, 1):
        torch.manual_seed(seed); a = gpu_ns["Net"](arch); torch.manual_seed(seed); b = W.Net(arch)
        s1, s2 = a.state_dict(), b.state_dict()
        same = list(s1.keys()) == list(s2.keys()) and all(torch.equal(s1[k], s2[k]) for k in s1)
        check(f"Net({arch}) seed {seed}: identical init to the GPU worker", same, f"{len(s1)} tensors")
x = torch.randn(3, 3, 96, 96)
torch.manual_seed(0); a = gpu_ns["Net"]("vits96"); torch.manual_seed(0); b = W.Net("vits96")
with torch.no_grad(): fo = (a(x) - b(x)).abs().max().item()
check("Net(vits96) forward equal", fo < 1e-5, f"{fo:.2e}")

# 4. log-domain float32 Sinkhorn == float64 Sinkhorn of the GPU runs
for tau in (0.04, 0.07, 0.1):
    lt = (F.normalize(torch.randn(512, 64), dim=1) @ F.normalize(torch.randn(4096, 64), dim=1).T) / tau
    ref = gpu_ns["sinkhorn"](lt)
    W.BACKEND = "tpu"; got = W.sinkhorn(lt); W.BACKEND = "cpu"
    rel = ((ref - got).abs().max() / ref.abs().max()).item()
    check(f"log-domain Sinkhorn tau={tau}", rel < 1e-4 and torch.isfinite(got).all(), f"max rel diff={rel:.2e}")
# an extreme case where float32 exp() underflows (the GPU worker exponentiates in float32 before .double(), so compare with a
# true float64 reference): the log-domain version must stay finite and match it
lt = torch.randn(256, 4096) * 30
ref = gpu_ns["sinkhorn"](lt.double()); W.BACKEND = "tpu"; got = W.sinkhorn(lt); W.BACKEND = "cpu"
check("log-domain Sinkhorn, wide logits", torch.isfinite(got).all() and ((ref - got).abs().max() / ref.abs().max()).item() < 1e-3,
      f"max rel diff={((ref - got).abs().max() / ref.abs().max()).item():.2e}")

print("ALL PASS" if ok else "SOME TESTS FAILED")
sys.exit(0 if ok else 1)
