"""CPU mini-experiment: does the optimiser's momentum beta_1 move DINO's collapse boundary for a fast teacher?
Real CIFAR-10, a small CNN, the DINO head and loss, and the same per-step update order as the paper's GPU worker
(student AdamW step, then teacher EMA of the updated student, then centre EMA of this step's teacher outputs).
Usage: python3 mini_dino.py OUT.jsonl beta x_over_xstar b1 [seed] [epochs]"""
import os, sys, json, math, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
dev = "cpu"
DATA = os.environ.get("C10", "/tmp/claude-0/-home-user-lyapunov-convergence-kernels-showcase/5f26c8e3-b5f3-5f31-ab30-aeb1804cebe4/scratchpad/c10real/cifar-10-batches-py")
K, BS, LR, WD, TAU_S = 4096, 128, 5e-4, 0.04, 0.1
NTRAIN = int(os.environ.get("NTRAIN", 12800)); WIDTH = int(os.environ.get("WIDTH", 32))
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1); STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
AUG = dict(cj=0.4, pcj=0.8, pgray=0.2)

def load():
    xs = [pickle.load(open(f"{DATA}/data_batch_{i}", "rb"), encoding="bytes")[b"data"] for i in range(1, 6)]
    x = torch.tensor(np.concatenate(xs).reshape(-1, 3, 32, 32))
    t = torch.tensor(pickle.load(open(f"{DATA}/test_batch", "rb"), encoding="bytes")[b"data"].reshape(-1, 3, 32, 32))
    return x[:NTRAIN], t[:2048]

def augment(xu8, smin, g):   # as in the GPU worker
    n = xu8.shape[0]; x = xu8.float() / 255; A = AUG; out = xu8.shape[-1]
    area = torch.empty(n).uniform_(smin, 1.0, generator=g)
    r = torch.exp(torch.empty(n).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g))
    w = torch.sqrt(area * r).clamp(max=1.0); h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(n, generator=g) * 2 - 1) * (1 - w); cy = (torch.rand(n, generator=g) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3); theta[:, 0, 0] = w * flip; theta[:, 0, 2] = cx; theta[:, 1, 1] = h; theta[:, 1, 2] = cy
    x = F.grid_sample(x, F.affine_grid(theta, (n, 3, out, out), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    cj = (torch.rand(n, 1, 1, 1, generator=g) < A["pcj"]).float()
    b = 1 + (torch.rand(n, 1, 1, 1, generator=g) * 2 * A["cj"] - A["cj"]) * cj
    c = 1 + (torch.rand(n, 1, 1, 1, generator=g) * 2 * A["cj"] - A["cj"]) * cj
    s = 1 + (torch.rand(n, 1, 1, 1, generator=g) * 2 * A["cj"] - A["cj"]) * cj
    x = (x * b).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = ((x - gray.mean((2, 3), keepdim=True)) * c + gray.mean((2, 3), keepdim=True)).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = ((x - gray) * s + gray).clamp(0, 1)
    gs = (torch.rand(n, 1, 1, 1, generator=g) < A["pgray"]).float()
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = gs * gray.expand_as(x) + (1 - gs) * x
    return (x - MEAN) / STD
def clean(xu8): return (xu8.float() / 255 - MEAN) / STD

class Net(nn.Module):
    def __init__(self, w=WIDTH):
        super().__init__()
        def blk(i, o, s): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.backbone = nn.Sequential(blk(3, w, 1), blk(w, 2 * w, 2), blk(2 * w, 4 * w, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(4 * w, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 256))
        self.proto = nn.Parameter(torch.randn(K, 256) * 0.02)
    def forward(self, x):
        return F.normalize(self.mlp(self.backbone(x)), dim=1) @ F.normalize(self.proto, dim=1).t()

@torch.no_grad()
def head_stats(teacher, center, tau_t, Xte):
    l = teacher(clean(Xte)); q = torch.softmax((l - center) / tau_t, 1)
    Hind = float((-(q * torch.log(q + 1e-12)).sum(1)).mean() / math.log(K))
    qm = q.mean(0); Hmean = float(-(qm * torch.log(qm + 1e-12)).sum() / math.log(K)); a = q.argmax(1)
    return dict(Hind=round(Hind, 4), Hmean=round(Hmean, 4), nproto=int(a.unique().numel()), top=round(float(torch.bincount(a, minlength=K).max() / a.numel()), 4))

def run(out, beta, ratio, b1, seed=0, epochs=15, tau_t=0.04, kick_steps=(), lr=LR):
    import copy
    torch.manual_seed(seed); g = torch.Generator(); g.manual_seed(seed + 100)
    Xtr, Xte = load(); xstar = TAU_S / tau_t - 1; x = ratio * xstar; m = 1 - x * (1 - beta)
    student = Net(); teacher = copy.deepcopy(student); [p.requires_grad_(False) for p in teacher.parameters()]
    reg = [p for n_, p in student.named_parameters() if p.ndim > 1]; nr = [p for n_, p in student.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": reg, "weight_decay": WD}, {"params": nr, "weight_decay": 0.0}], lr=lr, betas=(b1, 0.999))
    center = torch.zeros(1, K); N = Xtr.shape[0]; spe = N // BS; warm = 2 * spe; step = 0; t0 = time.time()
    gd = torch.Generator(); gd.manual_seed(12345); d = torch.where(torch.rand(K, generator=gd) < 0.5, 1.0, -1.0); d = d - d.mean(); dd = float(d @ d)
    rec = dict(cfg=dict(beta=beta, ratio=ratio, b1=b1, seed=seed, epochs=epochs, tau_t=tau_t, m=m, x=x, lr=lr, bs=BS, ntrain=N, width=WIDTH),
               hist=[], wnorm=[], wproj=[], uproj=[], kicks=[])
    kick = None
    for ep in range(epochs):
        perm = torch.randperm(N, generator=g)
        for it in range(spe):
            for gp in opt.param_groups: gp["lr"] = lr * min(1.0, (step + 1) / warm)
            xb = Xtr[perm[it * BS:(it + 1) * BS]]
            v1 = augment(xb, 0.4, g); v2 = augment(xb, 0.4, g)
            with torch.no_grad(): t1, t2 = teacher(v1), teacher(v2)
            tm = torch.cat([t1, t2]).mean(0, keepdim=True)
            if step in kick_steps:   # push the centre along a zero-mean +-1 pattern on the 256 most-used prototypes
                qm = torch.softmax((torch.cat([t1, t2]) - center) / tau_t, 1).mean(0); top = qm.topk(256).indices
                gk = torch.Generator(); gk.manual_seed(seed + 7 + step); sg = torch.where(torch.randperm(256, generator=gk) < 128, 1.0, -1.0)
                dv = torch.zeros(K); dv[top] = sg; kick = dict(step=step, dv=dv, n=float(dv @ dv), delta=0.4 * tau_t, u=[], v=[], c=[], lr=[])
                center.add_(kick["delta"] * dv.view(1, -1))
            q1 = torch.softmax((t1 - center) / tau_t, 1); q2 = torch.softmax((t2 - center) / tau_t, 1)
            s1, s2 = student(v1), student(v2)
            loss = -0.5 * ((q1 * F.log_softmax(s2 / TAU_S, 1)).sum(1).mean() + (q2 * F.log_softmax(s1 / TAU_S, 1)).sum(1).mean())
            sm = torch.cat([s1, s2]).detach().mean(0)
            rec["wnorm"].append(round(float((tm - center).norm()), 5)); rec["wproj"].append(round(float((tm - center)[0] @ d) / dd, 6))
            rec["uproj"].append(round(float(sm @ d) / dd, 6))
            if kick is not None and step - kick["step"] < 400:
                kick["u"].append(float(sm @ kick["dv"]) / kick["n"]); kick["v"].append(float(tm[0] @ kick["dv"]) / kick["n"])
                kick["c"].append(float(center[0] @ kick["dv"]) / kick["n"]); kick["lr"].append(opt.param_groups[0]["lr"])
            elif kick is not None:
                rec["kicks"].append({k_: v_ for k_, v_ in kick.items() if k_ != "dv"}); kick = None
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0); opt.step()
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), student.parameters()): pt.mul_(beta).add_(ps.detach(), alpha=1 - beta)
                for bt, bs_ in zip(teacher.buffers(), student.buffers()): bt.copy_(bs_)
                center.mul_(m).add_(tm, alpha=1 - m)
            step += 1
            if not math.isfinite(float(loss)): break
        hs = head_stats(teacher, center, tau_t, Xte); hs.update(epoch=ep + 1, loss=round(float(loss), 4), sec=round(time.time() - t0))
        rec["hist"].append(hs)
        print(f"b={beta} r={ratio} b1={b1} s{seed} ep{ep + 1} loss={hs['loss']:.3f} Hind={hs['Hind']:.2f} nproto={hs['nproto']} top={hs['top']:.2f} {hs['sec']}s", flush=True)
    if kick is not None: rec["kicks"].append({k_: v_ for k_, v_ in kick.items() if k_ != "dv"})
    with open(out, "a") as f: f.write(json.dumps(rec) + "\n")

if __name__ == "__main__":
    a = sys.argv
    run(a[1], float(a[2]), float(a[3]), float(a[4]), int(a[5]) if len(a) > 5 else 0, int(a[6]) if len(a) > 6 else 15,
        kick_steps=tuple(int(s) for s in os.environ.get("KICKS", "").split(",") if s))
