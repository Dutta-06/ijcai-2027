# Batch 11: Gram anchoring (DINOv3) as sampled-data feedback, tested in a real network with INDUCED dense degradation.
# ModernViT-Tiny/4 (d 192, depth 12, 4 registers, 2D RoPE, SwiGLU) on CIFAR-10, Sinkhorn-Knopp DINO on the CLS token.
# Degradation: a * mean(1 - cos(patch, stopgrad(CLS))) pulls patch features toward the CLS token (the DINOv3 symptom).
# Gram loss: w * MSE(Gram(student patches), Gram(reference patches)), L2-normalised output patch tokens, both views.
# Reference = a frozen copy of the EMA-teacher backbone (or of the student, for the G3 test), refreshed every T steps.
# State coordinate s = mean off-diagonal patch cosine on 256 fixed clean test images (v: EMA teacher, r: reference).
# All runs of a seed branch from one shared step-600 checkpoint with identical batch/augmentation streams after the
# branch (common random numbers). The degradation strength a and the Gram weight w are calibrated in-session by the
# pre-registered rules R1 and R2 (FINDINGS B11). One Kaggle session, two workers, session time guard.
import os, sys, json, subprocess, time
SESSION_T0 = time.time(); SESSION_BUDGET = 2.55 * 3600

WORKER_SRC = r'''
import os, sys, json, math, time, copy, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.backends.cudnn.benchmark = True
dev = os.environ.get("DEV", "cuda")
OUT = os.environ.get("OUT", "/kaggle/working"); DATA = os.environ.get("DATA", "/kaggle/tmp/data")
CK = os.environ.get("CK", "/kaggle/tmp/ck"); os.makedirs(CK, exist_ok=True)
DRY = int(os.environ.get("DRY", "0"))
GPU = int(os.environ["WORKER"]); NW = int(os.environ["NWORKERS"])
SP = json.load(open(f"{OUT}/spec.json"))
K, BS, LR, WD = SP["K"], SP["bs"], SP["lr"], SP["wd"]
TAU_T, TAU_S, BETA, SMIN = SP["tau_t"], SP["tau_s"], SP["beta"], SP["smin"]
WARM, WARM_LR, MEAS, LAM_T = SP["warm"], SP["warm_lr"], SP["meas"], SP["lam_target"]
AMP = dev == "cuda"
MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=dev).view(1, 3, 1, 1)
def mine(i): return i % NW == GPU
def log(*a): print(f"[gpu{GPU}]", *a, flush=True)

d = np.load(f"{DATA}/c10_train.npz"); Xtr, Ytr = torch.tensor(d["x"]).to(dev), torch.tensor(d["y"]).long().to(dev)
d = np.load(f"{DATA}/c10_test.npz"); Xte, Yte = torch.tensor(d["x"]).to(dev), torch.tensor(d["y"]).long().to(dev)
if DRY: Xtr, Ytr, Xte, Yte = Xtr[:DRY], Ytr[:DRY], Xte[:DRY], Yte[:DRY]

AUG = dict(cj=0.4, pcj=0.8, pgray=0.2)
def augment(xu8, smin, g, smax=1.0, out=None):
    n = xu8.shape[0]; x = xu8.float() / 255; A = AUG; out = out or xu8.shape[-1]
    area = torch.empty(n, device=dev).uniform_(smin, smax, generator=g)
    logr = torch.empty(n, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(max=1.0); h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(n, device=dev, generator=g) * 2 - 1) * (1 - w)
    cy = (torch.rand(n, device=dev, generator=g) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(n, device=dev, generator=g) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = w * flip; theta[:, 0, 2] = cx; theta[:, 1, 1] = h; theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (n, 3, out, out), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    cj = (torch.rand(n, 1, 1, 1, device=dev, generator=g) < A["pcj"]).float()
    b = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=g) * 2 * A["cj"] - A["cj"]) * cj
    c = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=g) * 2 * A["cj"] - A["cj"]) * cj
    s = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=g) * 2 * A["cj"] - A["cj"]) * cj
    x = (x * b).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = ((x - gray.mean((2, 3), keepdim=True)) * c + gray.mean((2, 3), keepdim=True)).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = ((x - gray) * s + gray).clamp(0, 1)
    gs = (torch.rand(n, 1, 1, 1, device=dev, generator=g) < A["pgray"]).float()
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = gs * gray.expand_as(x) + (1 - gs) * x
    return (x - MEAN) / STD
def clean(xu8): return (xu8.float() / 255 - MEAN) / STD
XM = clean(Xte[:256])   # fixed measurement batch

def _rope(x, cos, sin):
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2).to(x.dtype)
class MBlock(nn.Module):
    def __init__(self, d, h, hid):
        super().__init__(); self.h = h
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d); self.w12 = nn.Linear(d, 2 * hid); self.w3 = nn.Linear(hid, d)
    def forward(self, x, cos, sin, npre):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q = torch.cat([q[:, :, :npre], _rope(q[:, :, npre:], cos, sin)], 2)
        k = torch.cat([k[:, :, :npre], _rope(k[:, :, npre:], cos, sin)], 2)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        u, gt = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(F.silu(gt) * u)
class ModernViT(nn.Module):
    """DINOv2/v3-style ViT: register tokens, 2D axial RoPE on patch tokens (base 100), SwiGLU MLP."""
    def __init__(self, img=32, patch=4, d=192, depth=12, h=3, nreg=4):
        super().__init__()
        self.pe = nn.Conv2d(3, d, patch, patch); gsz = img // patch; self.npre = 1 + nreg
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.reg = nn.Parameter(torch.randn(1, nreg, d) * 0.02)
        self.blocks = nn.ModuleList([MBlock(d, h, hid=int(round(d * 4 * 2 / 3))) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        hd = d // h; nf = hd // 4
        freqs = 1.0 / (100.0 ** (torch.arange(nf).float() / nf))
        ys, xs = torch.meshgrid(torch.arange(gsz).float(), torch.arange(gsz).float(), indexing="ij")
        ang = torch.cat([ys.reshape(-1, 1) * freqs, xs.reshape(-1, 1) * freqs], 1)
        self.register_buffer("cos", ang.cos(), persistent=False); self.register_buffer("sin", ang.sin(), persistent=False)
    def forward(self, x, return_patches=False):
        p = self.pe(x).flatten(2).transpose(1, 2); B = p.shape[0]
        x = torch.cat([self.cls.to(p.dtype).expand(B, -1, -1), self.reg.to(p.dtype).expand(B, -1, -1), p], 1)
        for b in self.blocks: x = b(x, self.cos, self.sin, self.npre)
        x = self.norm(x)
        return (x[:, 0], x[:, self.npre:]) if return_patches else x[:, 0]
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ModernViT(**SP.get("arch", {}))
        fd = self.backbone.norm.normalized_shape[0]
        self.mlp = nn.Sequential(nn.Linear(fd, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 256))
        self.proto = nn.Parameter(torch.randn(K, 256) * 0.02)
    def head(self, f):
        return F.normalize(self.mlp(f).float(), dim=-1) @ F.normalize(self.proto.float(), dim=1).t()
    def forward(self, x):
        c, p = self.backbone(x, return_patches=True); return self.head(c), c, p

@torch.no_grad()
def sinkhorn(lt, iters=3):
    Q = torch.exp(lt - lt.max()).T.double(); Q /= Q.sum(); Kp, N = Q.shape
    for _ in range(iters):
        Q /= Q.sum(1, keepdim=True); Q /= Kp
        Q /= Q.sum(0, keepdim=True); Q /= N
    return (Q * N).T.float()
def deg_loss(p, c):   # induced degradation: pull every patch toward its image's (stop-gradient) CLS token
    return (1 - F.cosine_similarity(p.float(), c.detach().float().unsqueeze(1), dim=-1)).mean()
def gram_mse(ps, pg):   # DINOv3 Gram loss on L2-normalised patch features, mean over entries and images
    a = F.normalize(ps.float(), dim=-1); b = F.normalize(pg.float(), dim=-1)
    return ((a @ a.transpose(1, 2) - b @ b.transpose(1, 2)) ** 2).mean()

class State: pass
def new_state(seed):
    torch.manual_seed(seed); st = State()
    st.student = Net().to(dev); st.teacher = copy.deepcopy(st.student)
    for p_ in st.teacher.parameters(): p_.requires_grad_(False)
    reg = [p_ for p_ in st.student.parameters() if p_.ndim > 1]; nr = [p_ for p_ in st.student.parameters() if p_.ndim <= 1]
    st.opt = torch.optim.AdamW([{"params": reg, "weight_decay": WD}, {"params": nr, "weight_decay": 0.0}], lr=LR)
    st.scaler = torch.amp.GradScaler(dev, enabled=AMP)
    st.g = torch.Generator(device=dev); st.g.manual_seed(seed + 100); st.step = 0
    return st
def save_ck(st, path):
    torch.save(dict(student=st.student.state_dict(), teacher=st.teacher.state_dict(), opt=st.opt.state_dict(),
                    scaler=st.scaler.state_dict(), g=st.g.get_state(), step=st.step), path + ".tmp")
    os.replace(path + ".tmp", path)
def load_ck(path):
    ck = torch.load(path, map_location=dev, weights_only=False); st = new_state(0)
    st.student.load_state_dict(ck["student"]); st.teacher.load_state_dict(ck["teacher"]); st.opt.load_state_dict(ck["opt"])
    st.scaler.load_state_dict(ck["scaler"]); st.g.set_state(ck["g"].cpu()); st.step = ck["step"]
    return st
def wait_for(paths, timeout):
    t0 = time.time(); paths = [paths] if isinstance(paths, str) else paths
    while not all(os.path.exists(p_) for p_ in paths):
        if time.time() - t0 > timeout: raise TimeoutError(f"waited {timeout}s for {[p_ for p_ in paths if not os.path.exists(p_)]}")
        time.sleep(3)

def train_step(st, a=0.0, w=0.0, ref=None):
    lr_now = LR * min(1.0, (st.step + 1) / WARM_LR)
    for gp in st.opt.param_groups: gp["lr"] = lr_now
    xb = Xtr[torch.randint(0, Xtr.shape[0], (BS,), device=dev, generator=st.g)]
    v1 = augment(xb, SMIN, st.g); v2 = augment(xb, SMIN, st.g)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=AMP):
        lt1 = st.teacher.head(st.teacher.backbone(v1)); lt2 = st.teacher.head(st.teacher.backbone(v2))
        if ref is not None and w > 0: g1 = ref(v1, return_patches=True)[1]; g2 = ref(v2, return_patches=True)[1]
    q1, q2 = sinkhorn(torch.cat([lt1, lt2]).float() / TAU_T).split(xb.shape[0])
    with torch.autocast(dev, dtype=torch.float16, enabled=AMP):
        s1, c1, p1 = st.student(v1); s2, c2, p2 = st.student(v2)
    l_dino = -0.5 * ((q1 * F.log_softmax(s2.float() / TAU_S, 1)).sum(1).mean() + (q2 * F.log_softmax(s1.float() / TAU_S, 1)).sum(1).mean())
    loss = l_dino; l_deg = torch.zeros((), device=dev); l_gram = torch.zeros((), device=dev)
    if a > 0: l_deg = 0.5 * (deg_loss(p1, c1) + deg_loss(p2, c2)); loss = loss + a * l_deg
    if ref is not None and w > 0: l_gram = 0.5 * (gram_mse(p1, g1) + gram_mse(p2, g2)); loss = loss + w * l_gram
    st.opt.zero_grad(set_to_none=True)
    st.scaler.scale(loss).backward(); st.scaler.unscale_(st.opt)
    torch.nn.utils.clip_grad_norm_(st.student.parameters(), 3.0)
    st.scaler.step(st.opt); st.scaler.update()
    with torch.no_grad():
        for pt, ps in zip(st.teacher.parameters(), st.student.parameters()): pt.mul_(BETA).add_(ps.detach(), alpha=1 - BETA)
    st.step += 1
    return torch.stack([l_dino.detach(), l_deg.detach(), l_gram.detach()])

@torch.no_grad()
def dstats(bb):
    c, p = bb(XM, return_patches=True)
    pn = F.normalize(p.float(), dim=-1); G = pn @ pn.transpose(1, 2); n = G.shape[1]
    s = float(((G.sum((1, 2)) - n) / (n * (n - 1))).mean())
    cp = float(F.cosine_similarity(p.float(), c.float().unsqueeze(1), dim=-1).mean())
    return s, cp, G

def run_window(st, name, steps, a=0.0, w=0.0, T=0, src="ema", save_at=None, save_path=None, quiet=False):
    """Train `steps` steps from the current state; degradation weight a; Gram weight w with a reference copied from
    the EMA teacher (src='ema') or the student (src='stu') at the start, refreshed every T steps (T=0: frozen)."""
    ref = None
    if w > 0:
        ref = copy.deepcopy(st.teacher.backbone if src == "ema" else st.student.backbone)
        for p_ in ref.parameters(): p_.requires_grad_(False)
    tr = {k: [] for k in ("t", "s", "v", "r", "cp", "gm", "ldino", "ldeg", "lgram")}
    acc = torch.zeros(3, device=dev); nacc = 0; t0 = time.time(); diverged = False
    def measure(t):
        s, cp, Gs = dstats(st.student.backbone); v = dstats(st.teacher.backbone)[0]
        if ref is not None: r, _, Gr = dstats(ref); gm = float(((Gs - Gr) ** 2).mean())
        else: r = gm = float("nan")
        L = (acc / max(nacc, 1)).tolist()
        for k, x in zip(tr, (t, s, v, r, cp, gm, *L)): tr[k].append(round(x, 6) if isinstance(x, float) else x)
    measure(0)
    for t in range(1, steps + 1):
        acc += train_step(st, a, w, ref); nacc += 1
        if T and ref is not None and t % T == 0:
            ref.load_state_dict((st.teacher.backbone if src == "ema" else st.student.backbone).state_dict())
        if save_at and t == save_at: save_ck(st, save_path)
        if t % MEAS == 0 or t == steps:
            measure(t); acc.zero_(); nacc = 0
            if not math.isfinite(tr["ldino"][-1]): diverged = True; log(f"{name} DIVERGED at t={t}"); break
            if not quiet and (t % (8 * MEAS) == 0 or t == steps):
                log(f"{name} t={t} s={tr['s'][-1]:.4f} v={tr['v'][-1]:.4f} r={tr['r'][-1]:.4f} cp={tr['cp'][-1]:.3f} "
                    f"gm={tr['gm'][-1]:.2e} Ldino={tr['ldino'][-1]:.3f} Ldeg={tr['ldeg'][-1]:.3f} Lgram={tr['lgram'][-1]:.2e} {time.time()-t0:.0f}s")
    tr["diverged"] = diverged; tr["sec"] = time.time() - t0
    return tr

@torch.no_grad()
def knn(model, k=20, T=0.07):
    def feats(X): return torch.cat([F.normalize(model.backbone(clean(X[i:i + 1000])).float(), dim=1) for i in range(0, X.shape[0], 1000)])
    ntr = min(20000, Xtr.shape[0]); ftr, fte = feats(Xtr[:ntr]), feats(Xte); ytr = Ytr[:ntr]; correct = 0
    for i in range(0, fte.shape[0], 1000):
        sim = fte[i:i + 1000] @ ftr.T; s, j = sim.topk(min(k, ntr), dim=1)
        wv = torch.exp(s / T); votes = torch.zeros(sim.shape[0], 10, device=dev); votes.scatter_add_(1, ytr[j], wv)
        correct += int((votes.argmax(1) == Yte[i:i + 1000]).sum())
    return correct / fte.shape[0]
@torch.no_grad()
def health(model):
    l = model.head(model.backbone(clean(Xte[:2048]))); q = torch.softmax((l - l.mean(0, keepdim=True)) / TAU_T, 1)
    a = q.argmax(1)
    return dict(Hind=float((-(q * torch.log(q + 1e-12)).sum(1)).mean() / math.log(K)), nproto=int(a.unique().numel()),
                top=float(torch.bincount(a, minlength=K).max() / a.numel()))

# ---------------- phase W: shared warm-up checkpoints (no degradation, no anchoring) ----------------
def ckW(seed): return f"{CK}/W_s{seed}.pt"
for i, seed in enumerate(SP["seeds"]):
    if mine(i) and not os.path.exists(ckW(seed)):
        st = new_state(seed); tr = run_window(st, f"W_s{seed}", WARM, quiet=True)
        log(f"WARM s{seed} done: s={tr['s'][-1]:.4f} v={tr['v'][-1]:.4f} cp={tr['cp'][-1]:.3f} Ldino={tr['ldino'][-1]:.3f} {tr['sec']:.0f}s "
            f"({tr['sec']/WARM:.3f} s/step)")
        json.dump(tr, open(f"{OUT}/warm_s{seed}.json", "w")); save_ck(st, ckW(seed)); del st

# ---------------- calibration (rules R1, R2; probes are excluded from the tests) ----------------
W0 = ckW(SP["seeds"][0]); CAL_TIMEOUT = SP.get("cal_timeout", 1800)
def probe(name, steps, a, w=0.0, gseed=1000):
    path = f"{OUT}/cal_{name}.json"
    if os.path.exists(path): return
    wait_for(W0, CAL_TIMEOUT); st = load_ck(W0); st.g.manual_seed(gseed)
    tr = run_window(st, name, steps, a=a, w=w, quiet=True); tr.update(a=a, w=w)
    log(f"PROBE {name} a={a} w={w}: s {tr['s'][0]:.4f} -> {tr['s'][-1]:.4f} (r={tr['r'][-1]:.4f}) {tr['sec']:.0f}s")
    json.dump(tr, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
A_GRID = SP["a_grid"]
for i, a in enumerate(A_GRID):
    if mine(i): probe(f"P1_a{a}", SP["probe1"], a)
def rule_R1(P):
    """a*: initial unanchored rise of s over the probe = 0.08 (1 - s0); log-linear interpolation between grid points."""
    s0 = P[0]["s"][0]; y = 0.08 * (1 - s0); pts = [(p["a"], p["s"][-1] - p["s"][0]) for p in P]
    for (a1, d1), (a2, d2) in zip(pts, pts[1:]):
        if d1 <= y <= d2 and d2 > d1:
            fr = (y - d1) / (d2 - d1); return float(math.exp(math.log(a1) + fr * (math.log(a2) - math.log(a1)))), y, pts, "interp"
    if pts[0][1] > y: return float(max(pts[0][0] * y / max(pts[0][1], 1e-9), pts[0][0] / 10)), y, pts, "below-grid"
    return float(pts[-1][0]), y, pts, "above-grid (weak degradation)"
try:
    wait_for([f"{OUT}/cal_P1_a{a}.json" for a in A_GRID], CAL_TIMEOUT)
    P1 = [json.load(open(f"{OUT}/cal_P1_a{a}.json")) for a in A_GRID]
    A, ytarget, pts, how = rule_R1(P1)
except Exception as e:
    A, ytarget, pts, how = SP["a_default"], float("nan"), [], f"FALLBACK ({repr(e)[:120]})"
log(f"R1: a* = {A:.4g} ({how}); target rise {ytarget:.4f}; probe rises {[(a_, round(d_, 4)) for a_, d_ in pts]}")
W_GRID = SP["w_grid"]
jobs = [("P2_U", 0.0)] + [(f"P2_w{w}", w) for w in W_GRID]
for i, (nm, w) in enumerate(jobs):
    if mine(i): probe(nm, SP["probe2"], A, w=w, gseed=2000)
def lam_est(U, Fp):
    """lambda from the linear anchoring model under common random numbers, d(s_U - s_F)/dt = lambda (s_F - r): least
    squares through the origin on cumulative quantities y(t) = s_U(t) - s_F(t), x(t) = integral_0^t (s_F - r)."""
    t = np.array(Fp["t"], float); sF = np.array(Fp["s"]); r = np.array(Fp["r"]); sU = np.array(U["s"])
    e = sF - r; x = np.concatenate([[0.0], np.cumsum((e[1:] + e[:-1]) / 2 * np.diff(t))]); y = sU - sF
    sxx = float((x * x).sum())
    lam = float((x * y).sum() / sxx) if sxx > (1e-4 * t[-1]) ** 2 else float("nan")
    return (lam if 0 < lam < 1 else float("nan")), float(y[-1]), float(x[-1])
def rule_R2(U, FS):
    """w_hi: Gram weight giving lambda = LAM_T at the start level; log-log fit of lambda(w) over the probes."""
    pts = [(f["w"], lam_est(U, f)[0]) for f in FS]; ok = [(w, l) for w, l in pts if math.isfinite(l) and l > 0]
    if len(ok) >= 2:
        X = np.log([w for w, _ in ok]); Y = np.log([l for _, l in ok]); al, c = np.polyfit(X, Y, 1)
        if al > 0.1: return float(np.clip(math.exp((math.log(LAM_T) - c) / al), 0.001, 500)), pts, (float(al), float(c)), "fit"
        w, l = max(ok, key=lambda z: z[1]); return float(np.clip(w * LAM_T / l, 0.001, 500)), pts, (float(al), float(c)), "flat-fit: proportional"
    if len(ok) == 1:
        w, l = ok[0]; return float(np.clip(w * LAM_T / l, 0.001, 500)), pts, None, "single point: proportional"
    return float(SP["w_default"]), pts, None, "no valid lambda: default"
try:
    wait_for([f"{OUT}/cal_{nm}.json" for nm, _ in jobs], CAL_TIMEOUT)
    U = json.load(open(f"{OUT}/cal_P2_U.json")); FS = [json.load(open(f"{OUT}/cal_P2_w{w}.json")) for w in W_GRID]
    WHI, lpts, fit, how2 = rule_R2(U, FS)
except Exception as e:
    WHI, lpts, fit, how2 = SP["w_default"], [], None, f"FALLBACK ({repr(e)[:120]})"
WLO = WHI / 10
lam_hi = math.exp(fit[1]) * WHI ** fit[0] if fit else float("nan"); lam_lo = math.exp(fit[1]) * WLO ** fit[0] if fit else float("nan")
log(f"R2: w_hi = {WHI:.4g}, w_lo = {WLO:.4g} ({how2}); lambda(w) probes {[(w_, round(l_, 5)) for w_, l_ in lpts]}; "
    f"fit (alpha, c) = {fit}; predicted lambda_hi = {lam_hi:.4g}, lambda_lo = {lam_lo:.4g}")
CAL = dict(a=A, a_rule=how, a_target=ytarget, a_pts=pts, w_hi=WHI, w_lo=WLO, w_rule=how2, lam_pts=lpts, fit=fit,
           lam_hi_pred=lam_hi, lam_lo_pred=lam_lo)
if GPU == 0: json.dump(CAL, open(f"{OUT}/cal.json", "w"))

# ---------------- main runs ----------------
def run_main(cfg):
    seed = cfg["seed"]; t_start = time.time()
    if cfg.get("start", "W") == "W":
        wait_for(ckW(seed), CAL_TIMEOUT); st = load_ck(ckW(seed)); st.g.manual_seed(seed + 200)
    else:
        p_ = f"{CK}/{cfg['start']}.pt"; wait_for(p_, SP.get("branch_timeout", 3600)); st = load_ck(p_)
    a = 0.0 if cfg["kind"] == "C0" else A; w = {"hi": WHI, "lo": WLO}.get(cfg.get("w"), 0.0)
    save_at = cfg.get("save_at"); save_path = f"{CK}/{cfg['save_name']}.pt" if save_at else None
    tr = run_window(st, cfg["name"], cfg["steps"], a=a, w=w, T=cfg.get("T", 0), src=cfg.get("src", "ema"),
                    save_at=save_at, save_path=save_path)
    rec = dict(cfg=cfg, a=a, w=w, traj=tr, end_step=st.step)
    rec["knn"] = knn(st.teacher); rec["health"] = health(st.teacher); rec["sec"] = time.time() - t_start
    with open(f"{OUT}/results.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    h = rec["health"]
    log(f"DONE {cfg['name']} a={a:.4g} w={w:.4g} T={cfg.get('T', 0)} src={cfg.get('src', 'ema')}: s {tr['s'][0]:.4f} -> {tr['s'][-1]:.4f} "
        f"(rise {tr['s'][-1]-tr['s'][0]:+.4f}); r_end={tr['r'][-1]:.4f} knn={rec['knn']:.3f} top={h['top']:.2f} nproto={h['nproto']} {rec['sec']:.0f}s")
    for k in ("s", "v", "r", "cp"):
        log(f"TRAJ {cfg['name']} {k} " + ",".join("nan" if not math.isfinite(x) else f"{x:.4f}" for x in tr[k]))
T0 = float(os.environ.get("SESSION_T0", time.time())); BUDGET = float(os.environ.get("SESSION_BUDGET", 1e12)); durs = []
for i, cfg in enumerate(SP["configs"]):
    if cfg["gpu"] % NW != GPU: continue
    est = max(durs) if durs else 0.0
    if time.time() - T0 + est * (cfg["steps"] / SP["window"]) > BUDGET:
        log(f"SKIPPED {cfg['name']} (session guard: elapsed {(time.time()-T0)/3600:.2f} h + est > budget)"); continue
    t1 = time.time()
    try: run_main(cfg)
    except Exception: log(f"FAILED {cfg['name']}\n" + traceback.format_exc())
    durs.append((time.time() - t1) * SP["window"] / cfg["steps"])
'''

OUT = os.environ.get("OUT", "/kaggle/working")
# --- design (pre-registered in FINDINGS B11) ---
WIN = 2400
def R(name, kind, gpu, seed=0, **kw): return dict(name=name, kind=kind, gpu=gpu, seed=seed, steps=kw.pop("steps", WIN), **kw)
CONFIGS = [   # order = priority within each GPU (the session guard drops the tail)
    R("U", "U", 0, save_at=900, save_name="U900_s0"),
    R("R_T50", "R", 1, w="hi", T=50),
    R("F_hi", "F", 0, w="hi"),
    R("R_T800", "R", 1, w="hi", T=800),
    R("R_T300", "R", 0, w="hi", T=300),
    R("R_T50_stu", "R", 1, w="hi", T=50, src="stu"),
    R("F_mid", "F", 0, w="hi", start="U900_s0", steps=WIN - 900),
    R("F_lo", "F", 1, w="lo"),
    R("C0", "C0", 0),
    R("U_s1", "U", 1, seed=1),
    R("R_T300_s1", "R", 0, seed=1, w="hi", T=300),
    R("F_hi_s1", "F", 1, seed=1, w="hi"),
]
SPEC = dict(K=4096, bs=256, lr=5e-4, wd=0.04, tau_t=0.04, tau_s=0.1, beta=0.996, smin=0.4, warm=600, warm_lr=390,
            meas=25, probe1=200, probe2=300, window=WIN, lam_target=0.008, seeds=[0, 1],
            a_grid=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0], w_grid=[0.003, 0.03, 0.3, 3.0], a_default=0.3, w_default=0.3,
            cal_timeout=1800, branch_timeout=3600, configs=CONFIGS)
if os.environ.get("SPEC_OVERRIDE"): SPEC.update(json.loads(os.environ["SPEC_OVERRIDE"]))

if __name__ == "__main__" and not os.environ.get("NO_LAUNCH"):
    json.dump(SPEC, open(f"{OUT}/spec.json", "w")); open(f"{OUT}/worker.py", "w").write(WORKER_SRC)
    import numpy as np
    os.makedirs("/kaggle/tmp/data", exist_ok=True); t_ = time.time()
    def c10_from_hf(out="/kaggle/tmp/data"):
        import io, urllib.request, pandas as pd
        from PIL import Image
        j = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/uoft-cs/cifar10/parquet", timeout=30))
        cfg = j.get("plain_text") or next(iter(j.values()))
        for split, n_expect in (("train", 50000), ("test", 10000)):
            xs, ys = [], []
            for k, url in enumerate(cfg[split]):
                fn = f"/kaggle/tmp/c10_{split}_{k}.parquet"; urllib.request.urlretrieve(url, fn); df = pd.read_parquet(fn)
                ic = next(c for c in df.columns if isinstance(df[c].iloc[0], dict) and "bytes" in df[c].iloc[0])
                lc = "label" if "label" in df.columns else next(c for c in df.columns if c != ic)
                xs += [np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1) for b in df[ic]]
                ys += list(df[lc].values)
            x, y = np.stack(xs), np.array(ys, dtype=np.int64)
            assert x.shape == (n_expect, 3, 32, 32) and (np.bincount(y, minlength=10) == n_expect // 10).all(), (x.shape, np.bincount(y))
            np.savez(f"{out}/c10_{split}.npz", x=x, y=y)
    def c10_from_tar(out="/kaggle/tmp/data"):
        """Fallback: the official python archive (Keras GCS mirror, md5-checked) or a cifar-10-batches-py folder in
        /kaggle/input, read with a restricted unpickler (numpy arrays only)."""
        import pickle, io, tarfile, hashlib, urllib.request
        OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}
        class Safe(pickle.Unpickler):
            def find_class(self, m, n):
                if (m, n) in OK: return super().find_class(m, n)
                raise pickle.UnpicklingError(f"blocked {m}.{n}")
        src = None
        for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
            if "data_batch_1" in files and "test_batch" in files: src = root; break
        if src: blobs = {f: open(f"{src}/{f}", "rb").read() for f in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]}
        else:
            fn = "/kaggle/tmp/c10.tar.gz"; urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz", fn)
            assert hashlib.md5(open(fn, "rb").read()).hexdigest() == "c58f30108f718f92721af3b95e74349a"
            tf = tarfile.open(fn, "r:gz"); blobs = {m.name.split("/")[-1]: tf.extractfile(m).read() for m in tf.getmembers()
                                                    if m.name.split("/")[-1].startswith(("data_batch_", "test_batch"))}
        def ld(b):
            d = Safe(io.BytesIO(b), encoding="bytes").load(); return np.asarray(d[b"data"], np.uint8).reshape(-1, 3, 32, 32), np.asarray(d[b"labels"], np.int64)
        parts = [ld(blobs[f"data_batch_{i}"]) for i in range(1, 6)]; xte, yte = ld(blobs["test_batch"])
        xtr = np.concatenate([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
        assert xtr.shape == (50000, 3, 32, 32) and (np.bincount(ytr) == 5000).all() and xte.shape == (10000, 3, 32, 32)
        np.savez(f"{out}/c10_train.npz", x=xtr, y=ytr); np.savez(f"{out}/c10_test.npz", x=xte, y=yte)
    try: c10_from_hf(); print(f"CIFAR-10 from HF mirror, verified, in {time.time()-t_:.0f}s", flush=True)
    except Exception as e:
        print("HF mirror failed:", repr(e)[:300], "-> archive fallback", flush=True); c10_from_tar()
        print(f"CIFAR-10 from archive, verified, in {time.time()-t_:.0f}s", flush=True)
    import torch
    ng = max(1, torch.cuda.device_count())
    print(f"{len(CONFIGS)} configs on {ng} GPU(s): {[torch.cuda.get_device_name(i) for i in range(ng)]}", flush=True)
    procs = [subprocess.Popen([sys.executable, f"{OUT}/worker.py"],
                              env={**os.environ, "WORKER": str(i), "NWORKERS": str(ng), "CUDA_VISIBLE_DEVICES": str(i),
                                   "SESSION_T0": str(SESSION_T0), "SESSION_BUDGET": str(SESSION_BUDGET)}) for i in range(ng)]
    print("worker return codes", [p.wait() for p in procs], flush=True)
    cal = json.load(open(f"{OUT}/cal.json")) if os.path.exists(f"{OUT}/cal.json") else {}
    print("CAL", json.dumps(cal), flush=True)
    Rr = [json.loads(l) for l in open(f"{OUT}/results.jsonl")] if os.path.exists(f"{OUT}/results.jsonl") else []
    print(f"{'name':<12}{'a':>8}{'w':>8}{'T':>5}{'src':>5}{'s0':>8}{'s_end':>8}{'rise':>8}{'r_end':>8}{'knn':>7}{'top':>6}")
    for r in Rr:
        c, t = r["cfg"], r["traj"]
        print(f"{c['name']:<12}{r['a']:8.4g}{r['w']:8.4g}{c.get('T', 0):5d}{c.get('src', 'ema'):>5}{t['s'][0]:8.4f}{t['s'][-1]:8.4f}"
              f"{t['s'][-1]-t['s'][0]:8.4f}{t['r'][-1]:8.4f}{r['knn']:7.3f}{r['health']['top']:6.2f}")
    print(f"session {(time.time()-SESSION_T0)/3600:.2f} h", flush=True)
