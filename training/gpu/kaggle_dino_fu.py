# Real-scale check of the DINO feedback-loop theory: ResNet-18 on CIFAR-10.
# Launcher: downloads CIFAR-10, writes worker.py, runs one worker per GPU, prints summary tables.
# Set SMOKE = True below for a 1-epoch smoke test on 2 configs.
import os, sys, json, subprocess, time

WORKER_SRC = r'''
import os, sys, json, math, time, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
torch.backends.cudnn.benchmark = True
dev = "cuda"
OUT = "/kaggle/working"
GPU = int(os.environ["WORKER"]); NW = int(os.environ["NWORKERS"])
configs = [c for i, c in enumerate(json.load(open(f"{OUT}/configs.json"))) if c.get("gpu", i % NW) == GPU]
K, TAU_S, BS, LR, WD = 4096, 0.1, 256, 5e-4, 0.04
MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=dev).view(1, 3, 1, 1)

def load(train):
    ds = torchvision.datasets.CIFAR10("/kaggle/tmp/data", train=train, download=False)
    x = torch.tensor(ds.data).permute(0, 3, 1, 2).contiguous().to(dev)        # uint8 N,3,32,32
    y = torch.tensor(ds.targets, device=dev)
    return x, y
Xtr, Ytr = load(True); Xte, Yte = load(False)

def augment(xu8, smin, g):
    n = xu8.shape[0]; x = xu8.float() / 255
    area = torch.empty(n, device=dev).uniform_(smin, 1.0, generator=g)
    logr = torch.empty(n, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(max=1.0); h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(n, device=dev, generator=g) * 2 - 1) * (1 - w)
    cy = (torch.rand(n, device=dev, generator=g) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(n, device=dev, generator=g) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = w * flip; theta[:, 0, 2] = cx; theta[:, 1, 1] = h; theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (n, 3, 32, 32), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # colour jitter with p = 0.8: brightness, contrast, saturation 0.4
    cj = (torch.rand(n, 1, 1, 1, device=dev, generator=g) < 0.8).float()
    b = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=g) * 0.8 - 0.4) * cj
    c = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=g) * 0.8 - 0.4) * cj
    s = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=g) * 0.8 - 0.4) * cj
    x = (x * b).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = ((x - gray.mean((2, 3), keepdim=True)) * c + gray.mean((2, 3), keepdim=True)).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = ((x - gray) * s + gray).clamp(0, 1)
    gs = (torch.rand(n, 1, 1, 1, device=dev, generator=g) < 0.2).float()
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = gs * gray.expand_as(x) + (1 - gs) * x
    return (x - MEAN) / STD

def clean(xu8): return (xu8.float() / 255 - MEAN) / STD

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(num_classes=10)
        r.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); r.maxpool = nn.Identity(); r.fc = nn.Identity()
        self.backbone = r
        self.mlp = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 256))
        self.proto = nn.Parameter(torch.randn(K, 256) * 0.02)
    def forward(self, x, feats=False):
        f = self.backbone(x); z = self.mlp(f).float()
        zn = F.normalize(z, dim=1)
        l = zn @ F.normalize(self.proto.float(), dim=1).t()
        return (l, f.float(), z) if feats else l

@torch.no_grad()
def rho_of(fn, smin, n=10000, seed=0):
    """Excitation ratio lambda_max(S^-1/2 C S^-1/2) of features fn(view) over n training images."""
    g = torch.Generator(device=dev); g.manual_seed(seed)
    idx = torch.arange(n, device=dev)
    F1, F2 = [], []
    for i in range(0, n, 1000):
        xb = Xtr[idx[i:i + 1000]]
        F1.append(fn(augment(xb, smin, g)).double()); F2.append(fn(augment(xb, smin, g)).double())
    F1, F2 = torch.cat(F1), torch.cat(F2)
    F1 = F1 - F1.mean(0); F2 = F2 - F2.mean(0)
    S = (F1.T @ F1 + F2.T @ F2) / (2 * n); Cc = (F1.T @ F2 + F2.T @ F1) / (2 * n)
    d = S.shape[0]; S = S + 1e-4 * torch.trace(S) / d * torch.eye(d, device=dev, dtype=S.dtype)
    ev, V = torch.linalg.eigh(S); Sih = V @ torch.diag(ev.clamp(min=1e-12) ** -0.5) @ V.T
    return float(torch.linalg.eigvalsh(Sih @ Cc @ Sih).max())

@torch.no_grad()
def head_stats(teacher, center, tau_t):
    l = teacher(clean(Xte[:2048]))
    q = torch.softmax((l - center) / tau_t, 1)
    Hind = float((-(q * torch.log(q + 1e-12)).sum(1)).mean() / math.log(K))
    qm = q.mean(0); Hmean = float(-(qm * torch.log(qm + 1e-12)).sum() / math.log(K))
    a = q.argmax(1)
    return dict(Hind=Hind, Hmean=Hmean, nproto=int(a.unique().numel()), top=float(torch.bincount(a, minlength=K).max() / a.numel()))

@torch.no_grad()
def knn(model, k=20, T=0.07):
    def feats(X):
        out = []
        for i in range(0, X.shape[0], 1000): out.append(F.normalize(model.backbone(clean(X[i:i + 1000])).float(), dim=1))
        return torch.cat(out)
    ftr, fte = feats(Xtr[:20000]), feats(Xte)
    ytr = Ytr[:20000]; correct = 0
    for i in range(0, fte.shape[0], 1000):
        sim = fte[i:i + 1000] @ ftr.T; s, j = sim.topk(k, dim=1)
        w = torch.exp(s / T); votes = torch.zeros(sim.shape[0], 10, device=dev)
        votes.scatter_add_(1, ytr[j], w)
        correct += int((votes.argmax(1) == Yte[i:i + 1000]).sum())
    return correct / fte.shape[0]

@torch.no_grad()
def loop_gain(student, teacher, center, tau_t, smin, n=16384):
    """gamma = lambda_max(J_s^-1/2 J_t J_s^-1/2) on 1-perp (well-supported dims): state-dependent centring-loop gain."""
    g = torch.Generator(device=dev); g.manual_seed(1)
    qs, ps = [], []
    for i in range(0, n, 2048):
        xb = Xtr[i:i + 2048]
        qs.append(torch.softmax((teacher(augment(xb, smin, g)) - center) / tau_t, 1).double())
        ps.append(torch.softmax(student(augment(xb, smin, g)) / TAU_S, 1).double())
    q, p = torch.cat(qs), torch.cat(ps); del qs, ps
    Jt = (torch.diag(q.mean(0)) - q.T @ q / n) / tau_t; Js = (torch.diag(p.mean(0)) - p.T @ p / n) / TAU_S
    del q, p
    P = torch.eye(K, device=dev, dtype=torch.float64) - 1.0 / K
    Js, Jt = P @ Js @ P, P @ Jt @ P
    ev, V = torch.linalg.eigh(Js); keep = ev > 1e-3 * ev.max()
    Vi = V[:, keep] / torch.sqrt(ev[keep])
    return float(torch.linalg.eigvalsh(Vi.T @ Jt @ Vi).max()), int(keep.sum())

def run(cfg):
    torch.manual_seed(cfg["seed"]); g = torch.Generator(device=dev); g.manual_seed(cfg["seed"] + 100)
    student = Net().to(dev).to(memory_format=torch.channels_last)
    teacher = copy.deepcopy(student); [p.requires_grad_(False) for p in teacher.parameters()]
    smin, beta, m = cfg["smin"], cfg["beta"], cfg["m"]
    rec = dict(cfg=cfg, hist=[])
    rec["rho_init_backbone"] = rho_of(lambda x: student.backbone(x), smin)
    rec["rho_init_z"] = rho_of(lambda x: student(x, feats=True)[2], smin)
    params_reg = [p for n_, p in student.named_parameters() if p.ndim > 1]
    params_nr = [p for n_, p in student.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": params_reg, "weight_decay": WD}, {"params": params_nr, "weight_decay": 0.0}], lr=LR)
    scaler = torch.amp.GradScaler('cuda')
    center = torch.zeros(1, K, device=dev)
    N = Xtr.shape[0]; spe = N // BS; total = spe * cfg["epochs"]; warm_lr = 2 * spe
    warm_tau = cfg["warm_ep"] * spe
    step = 0; t0 = time.time(); diverged = False
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(N, device=dev, generator=g)
        lsum = 0.0
        for it in range(spe):
            tau_t = cfg["tau1"] + (cfg["tau0"] - cfg["tau1"]) * max(0.0, 1 - step / max(warm_tau, 1))
            for gp in opt.param_groups: gp["lr"] = LR * min(1.0, (step + 1) / warm_lr)
            xb = Xtr[perm[it * BS:(it + 1) * BS]]
            v1 = augment(xb, smin, g).contiguous(memory_format=torch.channels_last)
            v2 = augment(xb, smin, g).contiguous(memory_format=torch.channels_last)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                t1, t2 = teacher(v1), teacher(v2)
            t1, t2 = t1.float(), t2.float()
            q1 = torch.softmax((t1 - center) / tau_t, 1); q2 = torch.softmax((t2 - center) / tau_t, 1)
            with torch.autocast("cuda", dtype=torch.float16):
                s1, s2 = student(v1), student(v2)
            ls1 = F.log_softmax(s1.float() / TAU_S, 1); ls2 = F.log_softmax(s2.float() / TAU_S, 1)
            loss = -0.5 * ((q1 * ls2).sum(1).mean() + (q2 * ls1).sum(1).mean())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), student.parameters()): pt.mul_(beta).add_(ps.detach(), alpha=1 - beta)
                for bt, bs_ in zip(teacher.buffers(), student.buffers()): bt.copy_(bs_)
                center.mul_(m).add_(torch.cat([t1, t2]).mean(0, keepdim=True), alpha=1 - m)
            lsum += float(loss.detach()); step += 1
            if not math.isfinite(float(loss)): diverged = True; break
        if diverged: break
        hs = head_stats(teacher, center, tau_t); hs.update(epoch=ep + 1, loss=lsum / spe, tau_t=tau_t, sec=time.time() - t0)
        rec["hist"].append(hs)
        print(f"[gpu{GPU}] {cfg['name']} ep{ep+1} loss={hs['loss']:.3f} Hind={hs['Hind']:.2f} Hmean={hs['Hmean']:.2f} "
              f"nproto={hs['nproto']} top={hs['top']:.2f} {hs['sec']:.0f}s", flush=True)
    rec["diverged"] = diverged
    teacher.eval()
    rec["knn"] = knn(teacher)
    rec["rho_end_backbone"] = rho_of(lambda x: teacher.backbone(x), smin)
    rec["rho_end_z"] = rho_of(lambda x: teacher(x, feats=True)[2], smin)
    try:
        rec["gamma"], rec["gamma_dims"] = loop_gain(student, teacher, center, rec["hist"][-1]["tau_t"] if rec["hist"] else cfg["tau1"], smin)
    except Exception as e:
        rec["gamma"] = None; rec["gamma_err"] = str(e)
    rec["final"] = rec["hist"][-1] if rec["hist"] else None
    with open(f"{OUT}/results.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"[gpu{GPU}] DONE {cfg['name']} knn={rec['knn']:.3f} rho_init(bb/z)={rec['rho_init_backbone']:.3f}/{rec['rho_init_z']:.3f} "
          f"rho_end(bb/z)={rec['rho_end_backbone']:.3f}/{rec['rho_end_z']:.3f} gamma={rec['gamma']}", flush=True)

if GPU == 0 and not os.path.exists(f"{OUT}/pixel_rho.json"):
    pr = {}
    for smin in sorted({c["smin"] for c in json.load(open(f"{OUT}/configs.json"))}):
        pr[str(smin)] = rho_of(lambda x: x.reshape(x.shape[0], -1), smin)
        print(f"pixel rho smin={smin}: {pr[str(smin)]:.4f} -> predicted const threshold {pr[str(smin)]*TAU_S:.4f}", flush=True)
    json.dump(pr, open(f"{OUT}/pixel_rho.json", "w"))
for cfg in configs:
    run(cfg)
'''

OUT = "/kaggle/working"
SMOKE = False  # set True for a 1-epoch smoke test
EPOCHS = 1 if SMOKE else 20

def C(name, tau0, tau1, warm_ep, m, beta, smin):
    return dict(name=name, tau0=tau0, tau1=tau1, warm_ep=warm_ep, m=m, beta=beta, smin=smin, epochs=EPOCHS, seed=0)

def F(name, tau0, tau1, warm_ep, m, beta, smin, epochs, seed, gpu):
    return dict(name=name, tau0=tau0, tau1=tau1, warm_ep=warm_ep, m=m, beta=beta, smin=smin, epochs=epochs, seed=seed, gpu=gpu)

# FOLLOW-UP: (S) 2 more seeds of the RB sharp test; (L) 40-epoch runs near the uniform-collapse thresholds.
# Balanced by hand: 140 epochs per GPU.
configs = [
    F("L_RA_s0.4_t0.085", 0.085, 0.085, 0, 0.9, 0.996, 0.4, 40, 0, 0),
    F("L_RA_s0.4_t0.09",  0.09,  0.09,  0, 0.9, 0.996, 0.4, 40, 0, 1),
    F("L_RA_s0.14_t0.07", 0.07,  0.07,  0, 0.9, 0.996, 0.14, 40, 0, 0),
    F("L_RA_s0.14_t0.08", 0.08,  0.08,  0, 0.9, 0.996, 0.14, 40, 0, 1),
    F("L_RW_t0.09",       0.04,  0.09,  6, 0.9, 0.996, 0.4, 40, 0, 0),
    F("S_RB_b0.99_m0.99_seed1",  0.04, 0.04, 0, 0.99, 0.99,  0.4, 20, 1, 1),
    F("S_RB_b0.996_m0.99_seed1", 0.04, 0.04, 0, 0.99, 0.996, 0.4, 20, 1, 0),
    F("S_RB_b0.99_m0.99_seed2",  0.04, 0.04, 0, 0.99, 0.99,  0.4, 20, 2, 1),
    F("S_RB_b0.996_m0.99_seed2", 0.04, 0.04, 0, 0.99, 0.996, 0.4, 20, 2, 1),
]
if SMOKE: configs = [dict(c, epochs=1) for c in configs[:2]]
json.dump(configs, open(f"{OUT}/configs.json", "w"))
open(f"{OUT}/worker.py", "w").write(WORKER_SRC)

import torch, torchvision
os.makedirs("/kaggle/tmp/data", exist_ok=True)
src = None
for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
    if os.path.basename(root) == "cifar-10-batches-py" and "data_batch_1" in files:
        src = root; break
if src and not os.path.exists("/kaggle/tmp/data/cifar-10-batches-py"):
    os.symlink(src, "/kaggle/tmp/data/cifar-10-batches-py")
print("CIFAR-10 source:", src or "download", flush=True)
if not src:
    for r_, d_, f_ in os.walk("/kaggle/input", followlinks=True):
        if r_.count(os.sep) <= 4: print("  input:", r_, d_[:5], f_[:5], flush=True)
torchvision.datasets.CIFAR10("/kaggle/tmp/data", train=True, download=src is None)
torchvision.datasets.CIFAR10("/kaggle/tmp/data", train=False, download=src is None)
ng = max(1, torch.cuda.device_count())
print(f"{len(configs)} configs on {ng} GPU(s): {[torch.cuda.get_device_name(i) for i in range(ng)]}", flush=True)
procs = [subprocess.Popen([sys.executable, f"{OUT}/worker.py"],
                          env={**os.environ, "WORKER": str(i), "NWORKERS": str(ng), "CUDA_VISIBLE_DEVICES": str(i)})
         for i in range(ng)]
rc = [p.wait() for p in procs]
print("worker return codes", rc, flush=True)

# summary
R = [json.loads(l) for l in open(f"{OUT}/results.jsonl")] if os.path.exists(f"{OUT}/results.jsonl") else []
pr = json.load(open(f"{OUT}/pixel_rho.json")) if os.path.exists(f"{OUT}/pixel_rho.json") else {}
print("pixel rho:", pr)
print(f"{'name':<22}{'knn':>6}{'Hind':>6}{'Hmean':>7}{'nproto':>7}{'top':>6}{'rho0_bb':>8}{'rho0_z':>7}{'rhoE_bb':>8}{'rhoE_z':>7}{'gamma':>7}")
for r in sorted(R, key=lambda r: r["cfg"]["name"]):
    f = r["final"] or {}
    print(f"{r['cfg']['name']:<22}{r['knn']:6.3f}{f.get('Hind', float('nan')):6.2f}{f.get('Hmean', float('nan')):7.2f}"
          f"{f.get('nproto', -1):7d}{f.get('top', float('nan')):6.2f}{r['rho_init_backbone']:8.3f}{r['rho_init_z']:7.3f}"
          f"{r['rho_end_backbone']:8.3f}{r['rho_end_z']:7.3f}{(r['gamma'] or float('nan')):7.2f}")
