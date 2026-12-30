# LOCAL single GPU: B51, seeds 1 and 2 at the momenta of 48x and 64x (ours and fixed m .5; B45's recipe). Built by build_local.py.
#  Run from an empty folder:  python -u local_b51_cifar_k48_k64.py > b51.log 2>&1   Results: ./kaggle/working/results.jsonl (resumes).
# COLAB (one GPU): third seeds for the CIFAR-100 row of Table 1, and the last CIFAR-10 run (SK, seed 2). Run:  !python -u colab_b46b_cifar100.py 2>&1 | tee /content/b46b.log
#  Optional: mount Google Drive first for a backup after every run; BUDGET_H (default 23) caps the session. Resumes from results.jsonl.
# BATCH 46b (Kaggle 2xT4): third seeds for the CIFAR-100 row of Table 1 (ResNet-18, 32x, DINO's recipe),
#  built by build_b46.py from kaggle_dino_b43a.py. One fresh process per run. The original header follows.
# Kaggle 2xT4 batch 37a (second seeds of the B33 alternatives: SK and fixed .5 for the five further families) of the DINO feedback-loop experiments: new backbone families on new datasets (FINDINGS B25).
# Built by build_b25.py from kaggle_dino_b22.py. Gradient accumulation (cfg 'micro'); one update per full batch.
import os, sys, json, subprocess, time
PART = "__PART__"
SESSION_T0 = time.time(); SESSION_BUDGET = float(os.environ.get("BUDGET_H", "10000")) * 3600   # skip a run that would push this session past the budget

WORKER_SRC = r'''
import os, sys, json, math, time, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
torch.backends.cudnn.benchmark = True
dev = os.environ.get("DEV", "cuda")
OUT = os.environ.get("OUT", "./kaggle/working")
DATA = os.environ.get("DATA", "./kaggle/tmp/data")
DRY = int(os.environ.get("DRY", "0"))  # >0: truncate data for a CPU dry run
GPU = int(os.environ["WORKER"]); NW = int(os.environ["NWORKERS"])
configs = [c for i, c in enumerate(json.load(open(f"{OUT}/configs.json"))) if c.get("gpu", i % NW) == GPU]
if os.environ.get("ONLY"): configs = [c for c in configs if c["name"] == os.environ["ONLY"]]   # one run per process (B43)
K, BS, LR, WD = 4096, 256, 5e-4, 0.04
MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=dev).view(1, 3, 1, 1)

_DS = {}; _NLAB = {}
def load(name, train):
    fn = f"{DATA}/{name}_{'train' if train else 'test'}.npz"
    if os.path.exists(fn):   # generic prepared dataset: x uint8 N,3,H,W; y int64 (-1 = unlabelled); labelled images first
        d = np.load(fn)
        if train: _NLAB[name] = int(d["nlab"]) if "nlab" in d.files else int(d["y"].shape[0])
        return torch.tensor(d["x"]).to(dev), torch.tensor(d["y"]).long().to(dev)
    if name == "c10" and os.path.exists(f"{DATA}/c10_train.npz"):
        d = np.load(f"{DATA}/c10_{'train' if train else 'test'}.npz")
        return torch.tensor(d["x"]).to(dev), torch.tensor(d["y"]).long().to(dev)
    if name == "in100":
        d = np.load(f"{DATA}/in100_{'train' if train else 'val'}.npz")
        return torch.tensor(d["x"]).to(dev), torch.tensor(d["y"]).long().to(dev)
    if name == "tin":
        d = np.load(f"{DATA}/tin_{'train' if train else 'val'}.npz")
        return torch.tensor(d["x"]).to(dev), torch.tensor(d["y"]).long().to(dev)
    cls = torchvision.datasets.CIFAR100 if name == "c100" else torchvision.datasets.CIFAR10
    ds = cls(DATA, train=train, download=False)
    x = torch.tensor(ds.data).permute(0, 3, 1, 2).contiguous().to(dev)        # uint8 N,3,32,32
    y = torch.tensor(ds.targets, device=dev)
    return x, y
def use_data(name):
    """Point the module-level Xtr/Ytr/Xte/Yte at dataset `name` (cached on the device). NLAB = number of labelled
    training images, stored first (STL-10 appends its unlabelled split with label -1)."""
    global Xtr, Ytr, Xte, Yte, NLAB
    if name not in _DS:
        a, b = load(name, True); c, d = load(name, False)
        if DRY: a, b, c, d = a[:DRY], b[:DRY], c[:DRY], d[:DRY]
        _DS[name] = (a, b, c, d)
    Xtr, Ytr, Xte, Yte = _DS[name]
    NLAB = min(_NLAB.get(name, Xtr.shape[0]), Xtr.shape[0])
use_data(configs[0].get("data", "c10") if configs else "c10")

AUG = dict(cj=0.4, pcj=0.8, pgray=0.2)   # set per run from cfg["aug"]
AUGS = {"default": dict(cj=0.4, pcj=0.8, pgray=0.2), "weak": dict(cj=0.0, pcj=0.0, pgray=0.0),
        "strong": dict(cj=0.8, pcj=1.0, pgray=0.5)}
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
    # colour jitter with p = 0.8: brightness, contrast, saturation 0.4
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

def _rope(x, cos, sin):   # x: B,h,N,d; rotate consecutive pairs by the per-token angles
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2).to(x.dtype)
class MBlock(nn.Module):
    def __init__(self, d=384, h=6, hid=1024):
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
    """ViT-S-style backbone as in DINOv2/v3: 4 register tokens, 2D axial RoPE on patch tokens (base 100), SwiGLU MLP,
    learnable mask token for iBOT. forward(x) -> CLS feature; forward(x, mask, return_patches=True) -> (CLS, patches)."""
    def __init__(self, img=96, patch=12, d=384, depth=12, h=6, nreg=4):
        super().__init__()
        self.pe = nn.Conv2d(3, d, patch, patch); gsz = img // patch; self.npre = 1 + nreg
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.reg = nn.Parameter(torch.randn(1, nreg, d) * 0.02)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([MBlock(d, h, hid=int(round(d * 4 * 2 / 3))) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        hd = d // h; nf = hd // 4                                    # half the pairs for rows, half for columns
        freqs = 1.0 / (100.0 ** (torch.arange(nf).float() / nf))
        ys, xs = torch.meshgrid(torch.arange(gsz).float(), torch.arange(gsz).float(), indexing="ij")
        ang = torch.cat([ys.reshape(-1, 1) * freqs, xs.reshape(-1, 1) * freqs], 1)   # (N, hd/2)
        self.register_buffer("cos", ang.cos(), persistent=False); self.register_buffer("sin", ang.sin(), persistent=False)
    def forward(self, x, mask=None, return_patches=False):
        p = self.pe(x).flatten(2).transpose(1, 2)
        if mask is not None: p = torch.where(mask.unsqueeze(-1), self.mask_tok.to(p.dtype).expand_as(p), p)
        B = p.shape[0]
        x = torch.cat([self.cls.to(p.dtype).expand(B, -1, -1), self.reg.to(p.dtype).expand(B, -1, -1), p], 1)
        for b in self.blocks: x = b(x, self.cos, self.sin, self.npre)
        x = self.norm(x)
        return (x[:, 0], x[:, self.npre:]) if return_patches else x[:, 0]

class MixerBlock(nn.Module):
    def __init__(self, n_tok, d, tok_hid, ch_hid):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.tok = nn.Sequential(nn.Linear(n_tok, tok_hid), nn.GELU(), nn.Linear(tok_hid, n_tok))
        self.n2 = nn.LayerNorm(d); self.ch = nn.Sequential(nn.Linear(d, ch_hid), nn.GELU(), nn.Linear(ch_hid, d))
    def forward(self, x):   # x: B, N, d
        x = x + self.tok(self.n1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ch(self.n2(x))
class MLPMixer(nn.Module):
    """MLP-Mixer (Tolstikhin et al. 2021): patch embedding, then token-mixing and channel-mixing MLPs only."""
    def __init__(self, img=64, patch=8, d=384, depth=8, tok_hid=192, ch_hid=1536):
        super().__init__()
        n = (img // patch) ** 2
        self.pe = nn.Conv2d(3, d, patch, patch)
        self.blocks = nn.Sequential(*[MixerBlock(n, d, tok_hid, ch_hid) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
    def forward(self, x):
        x = self.pe(x).flatten(2).transpose(1, 2)
        return self.norm(self.blocks(x)).mean(1)

class Net(nn.Module):
    def __init__(self, arch="r18", ibot=False):
        super().__init__()
        if arch == "vits96m":
            r = ModernViT(); fd = 384
        elif arch == "mbv3":   # MobileNetV3-Large: inverted residuals, squeeze-excitation, batch norm
            r = torchvision.models.mobilenet_v3_large(); r.classifier = nn.Identity(); fd = 960
        elif arch == "mixer64":   # MLP-Mixer on 64 px, patch 8 (64 tokens)
            r = MLPMixer(); fd = 384
        elif arch == "convnext_t":   # ConvNeXt-Tiny: depthwise 7x7 convolutions, layer norm; no stochastic depth (EMA teacher)
            r = torchvision.models.convnext_tiny(stochastic_depth_prob=0.0); r.classifier[2] = nn.Identity(); fd = 768
        elif arch == "swin_t":   # Swin-T: shifted-window attention, four-stage pyramid; windows padded at small resolution
            r = torchvision.models.swin_transformer.SwinTransformer(patch_size=[4, 4], embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=[7, 7], stochastic_depth_prob=0.0); r.head = nn.Identity(); fd = 768
        elif arch == "maxvit64":   # MaxViT at 64 px: MBConv + block and grid attention, three stages, partition 4
            r = torchvision.models.maxvit.MaxVit(input_size=(64, 64), stem_channels=64, partition_size=4,
                                                 block_channels=[64, 128, 256], block_layers=[2, 2, 5], head_dim=32,
                                                 stochastic_depth_prob=0.0)
            r.classifier[-1] = nn.Identity(); fd = 256
        elif arch == "vits96":   # ViT-S/12 on 96 px: 8x8 = 64 tokens + CLS
            r = torchvision.models.VisionTransformer(image_size=96, patch_size=12, num_layers=12, num_heads=6,
                                                     hidden_dim=384, mlp_dim=1536)
            r.heads = nn.Identity(); fd = 384
        elif arch == "vit64":
            r = torchvision.models.VisionTransformer(image_size=64, patch_size=8, num_layers=12, num_heads=3,
                                                     hidden_dim=192, mlp_dim=768)
            r.heads = nn.Identity(); fd = 192
        elif arch == "vit":   # ViT-Tiny, patch 4 on 32x32 (64 tokens + CLS); CLS output as the backbone feature
            r = torchvision.models.VisionTransformer(image_size=32, patch_size=4, num_layers=12, num_heads=3,
                                                     hidden_dim=192, mlp_dim=768)
            r.heads = nn.Identity(); fd = 192
        else:
            r = torchvision.models.resnet18(num_classes=10)
            r.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); r.maxpool = nn.Identity(); r.fc = nn.Identity(); fd = 512
        self.backbone = r
        self.mlp = nn.Sequential(nn.Linear(fd, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 256))
        self.proto = nn.Parameter(torch.randn(K, 256) * 0.02)
        if ibot:   # untied iBOT patch head (DINOv2 found separate heads better at scale)
            self.mlp_p = nn.Sequential(nn.Linear(fd, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 256))
            self.proto_p = nn.Parameter(torch.randn(K, 256) * 0.02)
    def fwd_ibot(self, x, mask=None):
        f, P = self.backbone(x, mask=mask, return_patches=True)
        zl = F.normalize(self.mlp(f).float(), dim=-1) @ F.normalize(self.proto.float(), dim=1).t()
        zp = F.normalize(self.mlp_p(P).float(), dim=-1) @ F.normalize(self.proto_p.float(), dim=1).t()
        return zl, zp, f.float()
    def forward(self, x, feats=False):
        f = self.backbone(x); z = self.mlp(f).float()
        zn = F.normalize(z, dim=1)
        l = zn @ F.normalize(self.proto.float(), dim=1).t()
        return (l, f.float(), z) if feats else l

@torch.no_grad()
def rho_of(fn, smin, n=10000, seed=0):
    """Excitation ratio lambda_max(S^-1/2 C S^-1/2) of features fn(view) over n training images."""
    g = torch.Generator(device=dev); g.manual_seed(seed); n = min(n, Xtr.shape[0])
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
def sinkhorn(lt, iters=3):
    """DINOv2/SwAV-style Sinkhorn-Knopp on teacher logits/tau (rows = samples). Returns row-stochastic targets."""
    Q = torch.exp(lt - lt.max()).T.double()
    Q /= Q.sum(); Kp, N = Q.shape
    for _ in range(iters):
        Q /= Q.sum(1, keepdim=True); Q /= Kp
        Q /= Q.sum(0, keepdim=True); Q /= N
    return (Q * N).T.float()

@torch.no_grad()
def unique_protos(P, eps=0.025):
    """Govindarajan et al. (BMVC 2024) weight-level count: greedy removal of prototypes within cosine distance eps."""
    if P.shape[0] > 4096: return -1
    W = F.normalize(P.float(), dim=1); dup = ((W @ W.T) > 1 - eps).cpu().numpy()
    removed = np.zeros(W.shape[0], dtype=bool)
    for i in range(W.shape[0]):
        if not removed[i]:
            row = dup[i].copy(); row[:i + 1] = False; removed |= row
    return int((~removed).sum())

@torch.no_grad()
def head_stats(teacher, center, tau_t, norm="center"):
    l = teacher(clean(Xte[:2048]))
    if norm == "sk": center = l.mean(0, keepdim=True)   # SK ~ instantaneous batch centring at the eval batch
    q = torch.softmax((l - center) / tau_t, 1)
    Hind = float((-(q * torch.log(q + 1e-12)).sum(1)).mean() / math.log(K))
    qm = q.mean(0); Hmean = float(-(qm * torch.log(qm + 1e-12)).sum() / math.log(K))
    a = q.argmax(1)
    return dict(Hind=Hind, Hmean=Hmean, nproto=int(a.unique().numel()), top=float(torch.bincount(a, minlength=K).max() / a.numel()),
                uniqW=unique_protos(teacher.proto))

@torch.no_grad()
def knn(model, k=20, T=0.07):
    def feats(X):
        out = []
        for i in range(0, X.shape[0], 1000): out.append(F.normalize(model.backbone(clean(X[i:i + 1000])).float(), dim=1))
        return torch.cat(out)
    nb = min(20000, NLAB)
    ftr, fte = feats(Xtr[:nb]), feats(Xte)
    ytr = Ytr[:nb]; correct = 0
    for i in range(0, fte.shape[0], 1000):
        sim = fte[i:i + 1000] @ ftr.T; s, j = sim.topk(k, dim=1)
        w = torch.exp(s / T); votes = torch.zeros(sim.shape[0], int(Ytr.max()) + 1, device=dev)
        votes.scatter_add_(1, ytr[j], w)
        correct += int((votes.argmax(1) == Yte[i:i + 1000]).sum())
    return correct / fte.shape[0]

def linear_probe(model, epochs=30, bs=1024, sub=None, chunk=1000):
    """Logistic regression on frozen, standardized backbone features of clean images (all train / all test)."""
    with torch.no_grad():
        def feats(X):
            return torch.cat([model.backbone(clean(X[i:i + chunk])).float() for i in range(0, X.shape[0], chunk)])
        ntr = NLAB if sub is None else min(sub, NLAB)
        ytr_ = Ytr[:ntr]
        ftr, fte = feats(Xtr[:ntr]), feats(Xte)
        mu, sd = ftr.mean(0), ftr.std(0) + 1e-6; ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    nc = int(Ytr.max()) + 1
    with torch.enable_grad():
        lin = nn.Linear(ftr.shape[1], nc).to(dev); opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((ftr.shape[0] + bs - 1) // bs))
        for _ in range(epochs):
            perm = torch.randperm(ftr.shape[0], device=dev)
            for i in range(0, ftr.shape[0], bs):
                j = perm[i:i + bs]; loss = F.cross_entropy(lin(ftr[j]), ytr_[j])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return float((lin(fte).argmax(1) == Yte).float().mean())

@torch.no_grad()
def loop_gain(student, teacher, center, tau_t, smin, tau_s, n=16384):
    """gamma = lambda_max(J_s^-1/2 J_t J_s^-1/2) on 1-perp (well-supported dims): state-dependent centring-loop gain."""
    if K > 4096: raise RuntimeError("gamma skipped for K > 4096")
    g = torch.Generator(device=dev); g.manual_seed(1); n = min(n, Xtr.shape[0])
    qs, ps = [], []
    for i in range(0, n, 2048):
        xb = Xtr[i:i + 2048]
        qs.append(torch.softmax((teacher(augment(xb, smin, g)) - center) / tau_t, 1).double())
        ps.append(torch.softmax(student(augment(xb, smin, g)) / tau_s, 1).double())
    q, p = torch.cat(qs), torch.cat(ps); del qs, ps
    Jt = (torch.diag(q.mean(0)) - q.T @ q / n) / tau_t; Js = (torch.diag(p.mean(0)) - p.T @ p / n) / tau_s
    del q, p
    P = torch.eye(K, device=dev, dtype=torch.float64) - 1.0 / K
    Js, Jt = P @ Js @ P, P @ Jt @ P
    ev, V = torch.linalg.eigh(Js); keep = ev > 1e-3 * ev.max()
    Vi = V[:, keep] / torch.sqrt(ev[keep])
    return float(torch.linalg.eigvalsh(Vi.T @ Jt @ Vi).max()), int(keep.sum())

class Lamb(torch.optim.Optimizer):
    """LAMB (You et al. 2020), timm-style: Adam moments with bias correction; weight decay added to the update;
    layer-wise trust ratio ||w|| / ||update|| applied only to params with weight decay (no-decay params get plain Adam)."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self, closure=None):
        for g_ in self.param_groups:
            b1, b2 = g_["betas"]
            for p in g_["params"]:
                if p.grad is None: continue
                st = self.state[p]
                if not st: st["step"] = 0; st["m"] = torch.zeros_like(p); st["v"] = torch.zeros_like(p)
                st["step"] += 1; t = st["step"]
                st["m"].mul_(b1).add_(p.grad, alpha=1 - b1); st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                u = (st["m"] / (1 - b1 ** t)) / (st["v"] / (1 - b2 ** t)).sqrt().add_(g_["eps"])
                if g_["weight_decay"] != 0:
                    u.add_(p, alpha=g_["weight_decay"])
                    wn, un = p.norm(), u.norm()
                    u.mul_(torch.where((wn > 0) & (un > 0), wn / un, torch.ones_like(wn)))
                p.add_(u, alpha=-g_["lr"])

def run(cfg):
    torch.manual_seed(cfg["seed"]); g = torch.Generator(device=dev); g.manual_seed(cfg["seed"] + 100)
    global AUG, K, BS, LR
    K = cfg.get("K", 4096); BS = cfg.get("bs", 256); LR = 5e-4 * cfg.get("lr_mult", 1.0)
    use_data(cfg.get("data", "c10")); TAU_S = cfg.get("tau_s", 0.1); AUG = AUGS[cfg.get("aug", "default")]
    ibot = cfg.get("ibot", False)
    student = Net(cfg.get("arch", "r18"), ibot=ibot).to(dev).to(memory_format=torch.channels_last)
    teacher = copy.deepcopy(student); [p.requires_grad_(False) for p in teacher.parameters()]
    smin, beta, m = cfg["smin"], cfg["beta"], cfg["m"]; norm = cfg.get("norm", "center")
    rcp = cfg.get("recipe", False); beta0 = beta; nloc = cfg.get("n_local", 0); lsz = cfg.get("local_size", 16)
    rec = dict(cfg=cfg, hist=[])
    rec["rho_init_backbone"] = rho_of(lambda x: student.backbone(x), smin)
    rec["rho_init_z"] = rho_of(lambda x: student(x, feats=True)[2], smin)
    params_reg = [p for n_, p in student.named_parameters() if p.ndim > 1]
    params_nr = [p for n_, p in student.named_parameters() if p.ndim <= 1]
    _groups = [{"params": params_reg, "weight_decay": WD}, {"params": params_nr, "weight_decay": 0.0}]
    opt = Lamb(_groups, lr=LR) if cfg.get("opt", "adamw") == "lamb" else torch.optim.AdamW(_groups, lr=LR)
    scaler = torch.amp.GradScaler(dev, enabled=(dev == "cuda"))
    center = torch.zeros(1, K, device=dev)
    N = Xtr.shape[0]; spe = N // BS; total = spe * cfg["epochs"]; warm_lr = 2 * spe
    warm_tau = cfg["warm_ep"] * spe
    step = 0; t0 = time.time(); diverged = False
    kick = cfg.get("kick"); krec = None
    if kick:
        ks = kick["ep"] * spe; kpre = kick.get("pre", 200); kn = kick["n"]; dvec = None
        krec = dict(c=[], v=[], ks=ks, pre=kpre, delta=kick["frac"] * cfg["tau1"])
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(N, device=dev, generator=g)
        lsum = 0.0
        for it in range(spe):
            tau_t = cfg["tau1"] + (cfg["tau0"] - cfg["tau1"]) * max(0.0, 1 - step / max(warm_tau, 1))
            cosf = 0.5 * (1 + math.cos(math.pi * step / total))          # 1 -> 0 over training
            if rcp:
                beta = 1 - (1 - beta0) * cosf                                   # DINO: cosine beta0 -> 1
                lr_now = LR * min(1.0, (step + 1) / warm_lr) if step < warm_lr else 1e-6 + (LR - 1e-6) * 0.5 * (1 + math.cos(math.pi * (step - warm_lr) / max(total - warm_lr, 1)))
                wd_now = 0.4 + (WD - 0.4) * cosf                                # DINO: wd 0.04 -> 0.4
                opt.param_groups[0]["weight_decay"] = wd_now
                for gp in opt.param_groups: gp["lr"] = lr_now
            else:
                for gp in opt.param_groups: gp["lr"] = LR * min(1.0, (step + 1) / warm_lr)
            xbig = Xtr[perm[it * BS:(it + 1) * BS]]; MB = cfg.get("micro", BS); nmb = (xbig.shape[0] + MB - 1) // MB
            opt.zero_grad(set_to_none=True); tsum = 0.0; tcnt = 0; lacc = 0.0
            for mi in range(0, xbig.shape[0], MB):
                xb = xbig[mi:mi + MB]
                v1 = augment(xb, smin, g).contiguous(memory_format=torch.channels_last)
                v2 = augment(xb, smin, g).contiguous(memory_format=torch.channels_last)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                    if ibot: (t1, tp1, _), (t2, tp2, _) = teacher.fwd_ibot(v1), teacher.fwd_ibot(v2)
                    else: t1, t2 = teacher(v1), teacher(v2)
                t1, t2 = t1.float(), t2.float()
                if krec is not None and ks - kpre <= step < ks + kn:
                    with torch.no_grad():
                        if dvec is None:   # random +-1 pattern on the 256 most-used prototypes (zero-mean)
                            qm = torch.softmax((torch.cat([t1, t2]) - center) / tau_t, 1).mean(0)
                            top = qm.topk(256).indices
                            gk = torch.Generator(device=dev); gk.manual_seed(cfg["seed"] + 7)
                            sg = torch.where(torch.randperm(256, device=dev, generator=gk) < 128, 1.0, -1.0)
                            dvec = torch.zeros(K, device=dev); dvec[top] = sg; dd = float(dvec @ dvec)
                            krec["top_mass"] = float(qm[top].sum())
                        if step == ks: center.add_(krec["delta"] * dvec.view(1, -1))
                        krec["v"].append(float(torch.cat([t1, t2]).mean(0) @ dvec) / dd)
                if norm == "sk":
                    q1, q2 = sinkhorn(torch.cat([t1, t2]) / tau_t).split(t1.shape[0])
                else:
                    q1 = torch.softmax((t1 - center) / tau_t, 1); q2 = torch.softmax((t2 - center) / tau_t, 1)
                if ibot:   # iBOT masking: half the images get a random 10-50% of patches masked
                    nb_, npt = xb.shape[0], student.backbone.cos.shape[0]
                    def mk():
                        ratio = torch.where(torch.rand(nb_, device=dev, generator=g) < 0.5,
                                            torch.empty(nb_, device=dev).uniform_(0.1, 0.5, generator=g), torch.zeros(nb_, device=dev))
                        return torch.rand(nb_, npt, device=dev, generator=g) < ratio[:, None]
                    m1_, m2_ = mk(), mk()
                with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                    if ibot: (s1, sp1, f1), (s2, sp2, f2) = student.fwd_ibot(v1, m1_), student.fwd_ibot(v2, m2_)
                    else: s1, s2 = student(v1), student(v2)
                    sl = [student(augment(xb, 0.05, g, smax=0.4, out=lsz).contiguous(memory_format=torch.channels_last)) for _ in range(nloc)]
                ls1 = F.log_softmax(s1.float() / TAU_S, 1); ls2 = F.log_softmax(s2.float() / TAU_S, 1)
                loss = -0.5 * ((q1 * ls2).sum(1).mean() + (q2 * ls1).sum(1).mean())
                if ibot:
                    with torch.no_grad():
                        Kp = tp1.shape[-1]
                        qp1 = sinkhorn(tp1.float().reshape(-1, Kp) / tau_t).view_as(tp1)
                        qp2 = sinkhorn(tp2.float().reshape(-1, Kp) / tau_t).view_as(tp2)
                    def ib(qp, sp, mm):
                        ce = -(qp * F.log_softmax(sp.float() / TAU_S, -1)).sum(-1)
                        return (ce * mm).sum() / mm.sum().clamp(min=1)
                    def koleo(f):   # Kozachenko-Leonenko: -mean log(nearest-neighbour distance) of L2-normalised features
                        fn = F.normalize(f.float(), dim=1); n_ = fn.shape[0]
                        d2 = (2 - 2 * fn @ fn.t()).masked_fill(torch.eye(n_, dtype=torch.bool, device=fn.device), 4.0)
                        return -torch.log(d2.min(1).values.clamp(min=1e-12).sqrt() + 1e-8).mean()
                    loss = loss + 0.5 * (ib(qp1, sp1, m1_) + ib(qp2, sp2, m2_)) + 0.1 * 0.5 * (koleo(f1) + koleo(f2))
                if nloc:   # DINO multi-crop: each teacher global view against every other student view
                    tot = 2 * loss
                    for s_ in sl:
                        lsl = F.log_softmax(s_.float() / TAU_S, 1); tot = tot - (q1 * lsl).sum(1).mean() - (q2 * lsl).sum(1).mean()
                    loss = tot / (2 + 2 * nloc)
                scaler.scale(loss / nmb).backward(); lacc += float(loss.detach()) / nmb
                with torch.no_grad(): tsum = tsum + torch.cat([t1, t2]).sum(0, keepdim=True); tcnt += 2 * t1.shape[0]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), student.parameters()): pt.mul_(beta).add_(ps.detach(), alpha=1 - beta)
                for bt, bs_ in zip(teacher.buffers(), student.buffers()): bt.copy_(bs_)
                center.mul_(m).add_(tsum / tcnt, alpha=1 - m)
                if krec is not None and ks - kpre <= step < ks + kn: krec["c"].append(float(center[0] @ dvec) / dd)
            lsum += lacc; step += 1
            if not math.isfinite(float(loss)): diverged = True; break
        if diverged: break
        hs = head_stats(teacher, center, tau_t, norm); hs.update(epoch=ep + 1, loss=lsum / spe, tau_t=tau_t, sec=time.time() - t0,
                                                                  beta=beta, x=(1 - m) / (1 - beta) if beta < 1 else float("inf"))
        rec["hist"].append(hs)
        print(f"[gpu{GPU}] {cfg['name']} ep{ep+1} loss={hs['loss']:.3f} Hind={hs['Hind']:.2f} Hmean={hs['Hmean']:.2f} "
              f"nproto={hs['nproto']} top={hs['top']:.2f} uniqW={hs['uniqW']} tau={tau_t:.4f} beta={beta:.5f} x={hs['x']:.3g} {hs['sec']:.0f}s", flush=True)
    rec["diverged"] = diverged
    if krec is not None:
        rec["kick"] = krec
        def bins(a, b=5): return [round(sum(a[i:i + b]) / len(a[i:i + b]), 6) for i in range(0, len(a), b)]
        print(f"[gpu{GPU}] KICK {cfg['name']} delta={krec['delta']:.5f} pre={krec['pre']} bin=5 top_mass={krec.get('top_mass', -1):.3f} "
              f"c={bins(krec['c'])} v={bins(krec['v'])}", flush=True)
    teacher.eval()
    rec["knn"] = knn(teacher)
    if dev == "cuda": torch.cuda.empty_cache()
    try: rec["lin"] = linear_probe(teacher, **(dict(sub=50000, chunk=250) if cfg.get("data") == "in100" else {})); rec["lin_note"] = "50k subset" if cfg.get("data") == "in100" else ""
    except Exception as e:
        rec["lin"] = None; rec["lin_err"] = repr(e)[:500]
        print(f"[gpu{GPU}] LINPROBE_ERR {cfg['name']}: {rec['lin_err']}", flush=True)
        try:   # fallback: smaller feature chunks, 50k-image subset, after freeing cached memory
            torch.cuda.empty_cache() if dev == "cuda" else None
            rec["lin"] = linear_probe(teacher, sub=50000, chunk=250); rec["lin_note"] = "fallback: 50k subset"
        except Exception as e2: print(f"[gpu{GPU}] LINPROBE_ERR2 {cfg['name']}: {repr(e2)[:500]}", flush=True)
    rec["rho_end_backbone"] = rho_of(lambda x: teacher.backbone(x), smin)
    rec["rho_end_z"] = rho_of(lambda x: teacher(x, feats=True)[2], smin)
    try:
        if norm == "sk": raise RuntimeError("no centring loop under SK")
        rec["gamma"], rec["gamma_dims"] = loop_gain(student, teacher, center, rec["hist"][-1]["tau_t"] if rec["hist"] else cfg["tau1"], smin, TAU_S)
    except Exception as e:
        rec["gamma"] = None; rec["gamma_err"] = str(e)
    rec["final"] = rec["hist"][-1] if rec["hist"] else None
    with open(f"{OUT}/results.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"[gpu{GPU}] DONE {cfg['name']} knn={rec['knn']:.3f} lin={rec['lin']} rho_init(bb/z)={rec['rho_init_backbone']:.3f}/{rec['rho_init_z']:.3f} "
          f"rho_end(bb/z)={rec['rho_end_backbone']:.3f}/{rec['rho_end_z']:.3f} gamma={rec['gamma']}", flush=True)

if GPU == 0 and not os.path.exists(f"{OUT}/pixel_rho.json"):
    pr = {}
    for dn, smin, an in sorted({(c.get("data", "c10"), c["smin"], c.get("aug", "default")) for c in json.load(open(f"{OUT}/configs.json")) if c.get("data", "c10") in ("c10", "c100")}):
        use_data(dn); AUG = AUGS[an]; k = f"{dn}_{smin}_{an}"
        pr[k] = rho_of(lambda x: x.reshape(x.shape[0], -1), smin)
        print(f"pixel rho {k}: {pr[k]:.4f} -> rho*0.1 = {pr[k]*0.1:.4f}", flush=True)
    AUG = AUGS["default"]
    json.dump(pr, open(f"{OUT}/pixel_rho.json", "w"))
import traceback
T0 = float(os.environ.get("SESSION_T0", time.time())); BUDGET = float(os.environ.get("SESSION_BUDGET", 1e12)); durs = []
for cfg in configs:
    est = max(durs) if durs else 0.0
    if time.time() - T0 + est > BUDGET:
        print(f"[gpu{GPU}] SKIPPED {cfg['name']} (session guard: elapsed {(time.time()-T0)/3600:.2f} h + est {est/3600:.2f} h > budget)", flush=True); continue
    t1 = time.time()
    try: run(cfg)
    except Exception: print(f"[gpu{GPU}] FAILED {cfg['name']}\n" + traceback.format_exc(), flush=True)
    durs.append(time.time() - t1)
'''

OUT = os.environ.get("OUT", "./kaggle/working")
SMOKE = False  # set True for a 1-epoch smoke test
EPOCHS = 1 if SMOKE else 20

def C(name, tau0, tau1, warm_ep, m, beta, smin):
    return dict(name=name, tau0=tau0, tau1=tau1, warm_ep=warm_ep, m=m, beta=beta, smin=smin, epochs=EPOCHS, seed=0)

def F(name, tau0, tau1, warm_ep, m, beta, smin, epochs, seed, gpu):
    return dict(name=name, tau0=tau0, tau1=tau1, warm_ep=warm_ep, m=m, beta=beta, smin=smin, epochs=epochs, seed=seed, gpu=gpu)

# BATCH 9 (pre-registered in FINDINGS B9). ImageNet-100 at 96 px, modern ViT-S/12, K 4096, beta .996, 10 ep, constant tau_t.
def G(name, tau1, m, beta, epochs, seed=0, norm="center", tau_s=0.1, arch="r18", data="c10", smin=0.4, aug="default", **kw):
    return dict(name=name, tau0=kw.pop("tau0", tau1), tau1=tau1, warm_ep=kw.pop("warm_ep", 0), m=round(m, 8), beta=beta, smin=smin,
                epochs=epochs, seed=seed, norm=norm, tau_s=tau_s, arch=arch, data=data, aug=aug, **kw)
def X(b, x): return 1 - (1 - b) * x
# BATCH 13 (Colab T4, one GPU, sequential; pre-registered in FINDINGS B13): seed replicates of B8 (ImageNet-100,
# torchvision ViT-S/12 at 96 px) and of the B7 batch-scaling break point (CIFAR-10 ResNet-18, 100-ep recipe), plus our
# m^kappa rule at 16x. ImageNet-100 runs first (shorter).
REC = dict(tau0=0.04, warm_ep=30, recipe=True, n_local=6, local_size=16)
def I(name, tau, x, seed=0):
    return G(name, tau, X(0.996, x), 0.996, 10, seed=seed, arch="vits96", data="in100", micro=128)
def KB(k, m, name, seed=0):
    bs = 64 * k
    return G(name, 0.07, m, round(0.996 ** k, 8), 100, seed=seed, bs=bs, micro=512, lr_mult=(bs / 256) ** 0.5, **REC)
def M(name, tau, gpu, x=None, sk=False, seed=0):
    if sk: return G(name, tau, 0.9, 0.996, 10, norm="sk", arch="vits96m", data="in100", micro=128, ibot=True, gpu=gpu, seed=seed)
    return G(name, tau, X(0.996, x), 0.996, 10, arch="vits96m", data="in100", micro=128, gpu=gpu, seed=seed)
# BATCH 33 (Kaggle 2xT4, second account; pre-registered in FINDINGS B33): the alternatives at 16x for the new families.
#  Same settings as the B25-B27 SCL runs (base batch 64 -> 1024, cosine beta from beta0, tau_t .04 -> .07 over 30% of
#  training, cosine wd and lr, lr x2, no local crops). No scaling keeps beta0 .996 and m .9; the others use beta0 .996^16.
def K32(data, kind, seed, gpu):
    """One 32x run of the CIFAR rows of Table 1: ResNet-18, DINO's recipe (REC), base batch 64 -> 2048, lr x sqrt(batch / 256),
    100 epochs. kind: ema (standard rule), ours, noscale, SK, fixedm0.8, fixedm0.5. Same settings as B6, B7, B19, B20 and B28."""
    b32 = round(0.996 ** 32, 8); bs = 64 * 32
    m, beta, norm = {'ema': (0.9, b32, 'center'), 'ours': (0.9 ** 32, b32, 'center'), 'noscale': (0.9, 0.996, 'center'),
                     'SK': (0.9, b32, 'sk'), 'fixedm0.8': (0.8, b32, 'center'), 'fixedm0.5': (0.5, b32, 'center')}[kind]
    tag = 'C10' if data == 'c10' else 'C100'
    return G(f'B46_{tag}_KB32_{kind}_s{seed}', 0.07, m, beta, 100, seed=seed, data=data, norm=norm, bs=bs, micro=512,
             lr_mult=(bs / 256) ** 0.5, gpu=gpu, **REC)
def LK(k, kind, seed):   # exactly B45's LK: B21's sweep recipe (20 epochs, constant beta, tau_t .04, batch 256, AdamW lr 5e-4) at the momenta of a k-fold scale-up
    b = round(0.996 ** k, 8)
    m, norm = {'ours': (0.9 ** k, 'center'), 'fixedm0.5': (0.5, 'center'), 'ema': (0.9, 'center'), 'SK': (0.9, 'sk')}[kind]
    return dict(G(f"B51_k{k}_{kind}_s{seed}", 0.04, m, b, 20, seed=seed, norm=norm), gpu=0)
# 48x first: the paper's claim that a fixed centre momentum of .5 collapses at 48x while ours stays healthy rests on B45's seed 0
configs = [LK(48, 'ours', 1), LK(48, 'fixedm0.5', 1), LK(48, 'ours', 2), LK(48, 'fixedm0.5', 2),
           LK(64, 'ours', 1), LK(64, 'fixedm0.5', 1), LK(64, 'ours', 2), LK(64, 'fixedm0.5', 2)]
if os.environ.get("START"): configs = configs[int(os.environ["START"]):]
if os.environ.get("RUNS"): configs = configs[:int(os.environ["RUNS"])]
def cost(c): return c["epochs"] * (1.4 if c.get("recipe") else 1.0) * (1.05 if c.get("micro") else 1.0)
print("configs:", [(c["name"], c["gpu"]) for c in configs], flush=True)
if SMOKE: configs = [dict(c, epochs=1) for c in configs[:2]]
os.makedirs(OUT, exist_ok=True)
json.dump(configs, open(f"{OUT}/configs.json", "w"))
open(f"{OUT}/worker.py", "w").write(WORKER_SRC)

import torch, torchvision
os.makedirs("./kaggle/tmp/data", exist_ok=True)
src = None
if any(c.get("data", "c10") in ("c10", "c100") for c in configs):
    src = None
    for root, dirs, files in os.walk("./kaggle/input", followlinks=True):
        if os.path.basename(root) == "cifar-10-batches-py" and "data_batch_1" in files:
            src = root; break
    if src and not os.path.exists("./kaggle/tmp/data/cifar-10-batches-py"):
        os.symlink(src, "./kaggle/tmp/data/cifar-10-batches-py")
    print("CIFAR-10 source:", src or "download", flush=True)
    if not src:
        for r_, d_, f_ in os.walk("./kaggle/input", followlinks=True):
            if r_.count(os.sep) <= 4: print("  input:", r_, d_[:5], f_[:5], flush=True)
    t_ = time.time()
    def c10_from_hf(out="./kaggle/tmp/data"):
        """Fast mirror: Hugging Face parquet of uoft-cs/cifar10 -> c10_{train,test}.npz (uint8 N,3,32,32 + labels). Verified."""
        import numpy as np, io, urllib.request, pandas as pd
        from PIL import Image
        j = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/uoft-cs/cifar10/parquet", timeout=30))
        cfg = j.get("plain_text") or next(iter(j.values()))
        for split, nm, n_expect in (("train", "train", 50000), ("test", "test", 10000)):
            xs, ys = [], []
            for k, url in enumerate(cfg[split]):
                fn = f"./kaggle/tmp/c10_{split}_{k}.parquet"; urllib.request.urlretrieve(url, fn); df = pd.read_parquet(fn)
                ic = next(c for c in df.columns if isinstance(df[c].iloc[0], dict) and "bytes" in df[c].iloc[0])
                lc = "label" if "label" in df.columns else next(c for c in df.columns if c != ic)
                xs += [np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1) for b in df[ic]]
                ys += list(df[lc].values)
            x, y = np.stack(xs), np.array(ys, dtype=np.int64)
            assert x.shape == (n_expect, 3, 32, 32) and (np.bincount(y, minlength=10) == n_expect // 10).all(), (x.shape, np.bincount(y))
            np.savez(f"{out}/c10_{nm}.npz", x=x, y=y)
    try:
        c10_from_hf(); print(f"CIFAR-10 from HF mirror, verified, in {time.time()-t_:.0f}s", flush=True)
    except Exception as e:
        print("HF mirror failed, falling back to torchvision download:", repr(e)[:300], flush=True)
        for f_ in ("c10_train.npz", "c10_test.npz"):
            if os.path.exists(f"./kaggle/tmp/data/{f_}"): os.remove(f"./kaggle/tmp/data/{f_}")
        torchvision.datasets.CIFAR10("./kaggle/tmp/data", train=True, download=src is None)
        torchvision.datasets.CIFAR10("./kaggle/tmp/data", train=False, download=src is None)
    print(f"CIFAR-10 ready in {time.time()-t_:.0f}s", flush=True)

if any(c.get("data") == "c100" for c in configs):
    t_ = time.time()
    torchvision.datasets.CIFAR100("./kaggle/tmp/data", train=True, download=True)
    torchvision.datasets.CIFAR100("./kaggle/tmp/data", train=False, download=True)
    print(f"CIFAR-100 ready in {time.time()-t_:.0f}s", flush=True)

def prep_tin(out="./kaggle/tmp/data"):
    """Build tin_train.npz / tin_val.npz (uint8 N,3,64,64 + labels) from a Stanford-layout tiny-imagenet-200 folder."""
    import numpy as np, zipfile, urllib.request
    from PIL import Image
    if os.path.exists(f"{out}/tin_val.npz"): return
    root = None
    for r_, d_, f_ in os.walk("./kaggle/input", followlinks=True):
        if "wnids.txt" in f_ and "train" in d_: root = r_; break
    if root is None:
        for url in ("http://cs231n.stanford.edu/tiny-imagenet-200.zip",):
            try:
                t1 = time.time(); urllib.request.urlretrieve(url, "./kaggle/tmp/tin.zip")
                zipfile.ZipFile("./kaggle/tmp/tin.zip").extractall("./kaggle/tmp"); root = "./kaggle/tmp/tiny-imagenet-200"
                print(f"Tiny-ImageNet downloaded in {time.time()-t1:.0f}s", flush=True); break
            except Exception as e: print("download failed", url, repr(e)[:200], flush=True)
    print("Tiny-ImageNet root:", root, flush=True)
    if root is None:   # fallback: Hugging Face parquet (zh-plus/tiny-imagenet)
        import io, pandas as pd
        def pq(split):
            fn = f"./kaggle/tmp/tin_{split}.parquet"
            urllib.request.urlretrieve(f"https://huggingface.co/api/datasets/zh-plus/tiny-imagenet/parquet/default/{split}/0.parquet", fn)
            df = pd.read_parquet(fn)
            x = np.stack([np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB").resize((64, 64)), dtype=np.uint8).transpose(2, 0, 1) for b in df["image"]])
            return x, df["label"].values.astype(np.int64)
        x, y = pq("train"); np.savez(f"{out}/tin_train.npz", x=x, y=y)
        x, y = pq("valid"); np.savez(f"{out}/tin_val.npz", x=x, y=y)
        print("Tiny-ImageNet prepared from HF parquet", flush=True); return
    wn = [l.strip() for l in open(f"{root}/wnids.txt") if l.strip()]; idx = {w: i for i, w in enumerate(wn)}
    def img(p): return np.asarray(Image.open(p).convert("RGB").resize((64, 64)), dtype=np.uint8).transpose(2, 0, 1)
    X, Y = [], []
    for w in wn:
        d = f"{root}/train/{w}/images" if os.path.isdir(f"{root}/train/{w}/images") else f"{root}/train/{w}"
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpeg", ".jpg", ".png")): X.append(img(f"{d}/{f}")); Y.append(idx[w])
    np.savez(f"{out}/tin_train.npz", x=np.stack(X), y=np.array(Y))
    X, Y = [], []
    for l in open(f"{root}/val/val_annotations.txt"):
        p = l.split("\t"); X.append(img(f"{root}/val/images/{p[0]}")); Y.append(idx[p[1]])
    np.savez(f"{out}/tin_val.npz", x=np.stack(X), y=np.array(Y))
    print(f"Tiny-ImageNet prepared: train {len(wn)} classes, val {len(Y)}", flush=True)
def _in100_shard(args):
    """Download one HF parquet shard, decode, resize the short side to 96, centre-crop 96x96. Returns (x uint8 N,3,96,96, y)."""
    import numpy as np, io, urllib.request, pandas as pd
    from PIL import Image
    path, tmp = args
    for attempt in range(4):
        try: urllib.request.urlretrieve(f"https://huggingface.co/datasets/clane9/imagenet-100/resolve/main/{path}", tmp); break
        except Exception as e:
            if attempt == 3: raise
            time.sleep(10 * (attempt + 1))
    df = pd.read_parquet(tmp); os.remove(tmp)
    xs = []
    for b in df["image"]:
        im = Image.open(io.BytesIO(b["bytes"])).convert("RGB"); w, h = im.size; sc = 96 / min(w, h)
        im = im.resize((max(96, round(w * sc)), max(96, round(h * sc))), Image.BILINEAR); w, h = im.size
        l, t = (w - 96) // 2, (h - 96) // 2; xs.append(np.asarray(im.crop((l, t, l + 96, t + 96)), dtype=np.uint8).transpose(2, 0, 1))
    return np.stack(xs), df["label"].values.astype(np.int64)
def prep_in100(out="./kaggle/tmp/data"):
    import numpy as np
    from multiprocessing.pool import ThreadPool as Pool   # threads: a process pool re-runs this script on Windows
    if os.path.exists(f"{out}/in100_val.npz"): return
    tr = [f"data/train-{i:05d}-of-00017.parquet" for i in range(17)]
    with Pool(2) as pool:
        parts = pool.map(_in100_shard, [(p, f"./kaggle/tmp/in100_{i}.parquet") for i, p in enumerate(tr)])
        val = pool.map(_in100_shard, [("data/validation-00000-of-00001.parquet", "./kaggle/tmp/in100_val.parquet")])[0]
    x = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]); del parts
    assert x.shape == (126689, 3, 96, 96) and len(np.unique(y)) == 100, (x.shape, len(np.unique(y)))
    assert val[0].shape == (5000, 3, 96, 96) and (np.bincount(val[1], minlength=100) == 50).all(), (val[0].shape, np.bincount(val[1]))
    np.savez(f"{out}/in100_train.npz", x=x, y=y); np.savez(f"{out}/in100_val.npz", x=val[0], y=val[1])
    print(f"ImageNet-100 prepared: train {x.shape}, val {val[0].shape}", flush=True)
if any(c.get("data") == "in100" for c in configs):
    t_ = time.time(); prep_in100(); print(f"ImageNet-100 ready in {time.time()-t_:.0f}s", flush=True)
if any(c.get("data") == "tin" for c in configs):
    t_ = time.time(); prep_tin(); print(f"Tiny-ImageNet ready in {time.time()-t_:.0f}s", flush=True)

def _save(name, xtr, ytr, xte, yte, nlab=None, out="./kaggle/tmp/data"):
    import numpy as np
    d = dict(x=xtr, y=ytr.astype("int64"))
    if nlab is not None: d["nlab"] = np.int64(nlab)
    np.savez(f"{out}/{name}_train.npz", **d); np.savez(f"{out}/{name}_test.npz", x=xte, y=yte.astype("int64"))
    print(f"{name}: train {xtr.shape} test {xte.shape} classes {len(set(yte.tolist()))}", flush=True)
def _resize_crop(im, res):
    from PIL import Image
    import numpy as np
    im = im.convert("RGB"); w, h = im.size; sc = res / min(w, h)
    im = im.resize((max(res, round(w * sc)), max(res, round(h * sc))), Image.BILINEAR); w, h = im.size
    l, t = (w - res) // 2, (h - res) // 2
    return np.asarray(im.crop((l, t, l + res, t + res)), dtype=np.uint8).transpose(2, 0, 1)
def prep_pathmnist():
    import numpy as np
    if os.path.exists("./kaggle/tmp/data/pathmnist_test.npz"): return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "medmnist"], check=False)
    import medmnist
    tr = medmnist.PathMNIST(split="train", size=64, download=True, root="./kaggle/tmp")
    te = medmnist.PathMNIST(split="test", size=64, download=True, root="./kaggle/tmp")
    _save("pathmnist", tr.imgs.transpose(0, 3, 1, 2).copy(), tr.labels.reshape(-1), te.imgs.transpose(0, 3, 1, 2).copy(), te.labels.reshape(-1))
def prep_eurosat():
    import numpy as np
    from PIL import Image
    if os.path.exists("./kaggle/tmp/data/eurosat_test.npz"): return
    ds = torchvision.datasets.EuroSAT("./kaggle/tmp", download=True)
    X = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1) for p, _ in ds.samples])
    Y = np.array([c for _, c in ds.samples])
    rng = np.random.default_rng(0); te = np.zeros(len(Y), bool)
    for c in np.unique(Y):   # stratified 80/20 split, fixed seed
        idx = np.where(Y == c)[0]; te[rng.choice(idx, len(idx) // 5, replace=False)] = True
    tr = np.where(~te)[0]; tr = tr[rng.permutation(len(tr))]
    _save("eurosat", X[tr], Y[tr], X[te], Y[te])
def prep_stl10():
    import numpy as np
    if os.path.exists("./kaggle/tmp/data/stl10_test.npz"): return
    tr = torchvision.datasets.STL10("./kaggle/tmp", split="train", download=True)
    un = torchvision.datasets.STL10("./kaggle/tmp", split="unlabeled", download=True)
    te = torchvision.datasets.STL10("./kaggle/tmp", split="test", download=True)
    x = np.concatenate([tr.data, un.data]); y = np.concatenate([tr.labels, -np.ones(len(un.data), dtype=np.int64)])
    _save("stl10", x, y, te.data, np.asarray(te.labels), nlab=len(tr.data))
def prep_food101():
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    if os.path.exists("./kaggle/tmp/data/food101_test.npz"): return
    def split(s):
        ds = torchvision.datasets.Food101("./kaggle/tmp", split=s, download=True)
        with ThreadPoolExecutor(8) as ex:
            X = list(ex.map(lambda p: _resize_crop(Image.open(p), 64), ds._image_files))
        return np.stack(X), np.asarray(ds._labels)
    xtr, ytr = split("train"); xte, yte = split("test")
    p = np.random.default_rng(0).permutation(len(ytr))
    _save("food101", xtr[p], ytr[p], xte, yte)
for _dn, _fn in (("pathmnist", prep_pathmnist), ("eurosat", prep_eurosat), ("stl10", prep_stl10), ("food101", prep_food101)):
    if any(c.get("data") == _dn for c in configs):
        t_ = time.time()
        try: _fn(); print(f"{_dn} ready in {time.time()-t_:.0f}s", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"DATA_FAILED {_dn}: {e!r}; its configs are skipped", flush=True)
            configs = [c for c in configs if c.get("data") != _dn]; json.dump(configs, open(f"{OUT}/configs.json", "w"))

ng = max(1, torch.cuda.device_count())
print(f"{len(configs)} configs on {ng} GPU(s): {[torch.cuda.get_device_name(i) for i in range(ng)]}", flush=True)
import threading, shutil
RC = {}
BK = os.environ.get("BACKUP", "/content/drive/MyDrive/dino_colab/b51")
def _backup():   # copy the results to Google Drive after every run, when Drive is mounted
    try:
        if os.path.isdir("/content/drive/MyDrive"):
            os.makedirs(BK, exist_ok=True)
            for fn in ("results.jsonl", "configs.json"):
                if os.path.exists(f"{OUT}/{fn}"): shutil.copy(f"{OUT}/{fn}", f"{BK}/{fn}")
    except Exception as e: print("backup failed:", repr(e), flush=True)
if not os.path.exists(f"{OUT}/results.jsonl") and os.path.exists(f"{BK}/results.jsonl"):
    shutil.copy(f"{BK}/results.jsonl", f"{OUT}/results.jsonl"); print("restored earlier results from", BK, flush=True)
def _done(): return {json.loads(l)["cfg"]["name"] for l in open(f"{OUT}/results.jsonl")} if os.path.exists(f"{OUT}/results.jsonl") else set()
def gpu_queue(i):
    """Run this GPU's configs one after the other, each in a fresh process. A run already in results.jsonl is skipped (resume)."""
    durs = []
    for c in [c for k, c in enumerate(configs) if c.get("gpu", k % ng) == i]:
        if c["name"] in _done(): print(f"[gpu{i}] ALREADY DONE {c['name']}", flush=True); continue
        est = max(durs) if durs else 0.0
        if time.time() - SESSION_T0 + est > SESSION_BUDGET:
            print(f"[gpu{i}] SKIPPED {c['name']} (session guard: elapsed {(time.time()-SESSION_T0)/3600:.2f} h + est {est/3600:.2f} h > budget)", flush=True); continue
        t1 = time.time()
        RC[c["name"]] = subprocess.run([sys.executable, f"{OUT}/worker.py"],
                                       env={**os.environ, "WORKER": str(i), "NWORKERS": str(ng), "CUDA_VISIBLE_DEVICES": str(i), "ONLY": c["name"],
                                            "SESSION_T0": str(SESSION_T0), "SESSION_BUDGET": str(1e12)}).returncode
        durs.append(time.time() - t1); _backup()
        print(f"[gpu{i}] PROCESS {c['name']} rc {RC[c['name']]} in {durs[-1]:.0f}s", flush=True)
ths = [threading.Thread(target=gpu_queue, args=(i,)) for i in range(ng)]
for t in ths: t.start()
for t in ths: t.join()
print("process return codes", RC, flush=True)

# summary
R = [json.loads(l) for l in open(f"{OUT}/results.jsonl")] if os.path.exists(f"{OUT}/results.jsonl") else []
pr = json.load(open(f"{OUT}/pixel_rho.json")) if os.path.exists(f"{OUT}/pixel_rho.json") else {}
print("pixel rho:", pr)
print(f"{'name':<24}{'knn':>6}{'lin':>6}{'Hind':>6}{'Hmean':>7}{'nproto':>7}{'top':>6}{'rho0_bb':>8}{'rho0_z':>7}{'rhoE_bb':>8}{'rhoE_z':>7}{'gamma':>7}")
for r in sorted(R, key=lambda r: r["cfg"]["name"]):
    f = r["final"] or {}
    print(f"{r['cfg']['name']:<24}{r['knn']:6.3f}{(r.get('lin') or float('nan')):6.3f}{f.get('Hind', float('nan')):6.2f}{f.get('Hmean', float('nan')):7.2f}"
          f"{f.get('nproto', -1):7d}{f.get('top', float('nan')):6.2f}{r['rho_init_backbone']:8.3f}{r['rho_init_z']:7.3f}"
          f"{r['rho_end_backbone']:8.3f}{r['rho_end_z']:7.3f}{(r['gamma'] or float('nan')):7.2f}")
