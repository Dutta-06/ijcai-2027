"""Build kaggle_dino_b25.py (MobileNetV3 on PathMNIST, MLP-Mixer on EuroSAT) and kaggle_dino_b26.py (ConvNeXt-T on STL-10,
Swin-T on Tiny-ImageNet, MaxViT on Food-101) from kaggle_dino_b22.py. Same worker, five new backbones, four new datasets.
Usage: python3 build_b25.py   (run from the dino/ folder)"""
import sys
src = open("kaggle_dino_b22.py").read()
def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:80])
    return s.replace(a, b)

# ---------------------------------------------------------------- worker: data
src = rep(src, '''_DS = {}
def load(name, train):
''', '''_DS = {}; _NLAB = {}
def load(name, train):
    fn = f"{DATA}/{name}_{'train' if train else 'test'}.npz"
    if os.path.exists(fn):   # generic prepared dataset: x uint8 N,3,H,W; y int64 (-1 = unlabelled); labelled images first
        d = np.load(fn)
        if train: _NLAB[name] = int(d["nlab"]) if "nlab" in d.files else int(d["y"].shape[0])
        return torch.tensor(d["x"]).to(dev), torch.tensor(d["y"]).long().to(dev)
''')
src = rep(src, '''def use_data(name):
    """Point the module-level Xtr/Ytr/Xte/Yte at dataset `name` (cached on the device)."""
    global Xtr, Ytr, Xte, Yte
    if name not in _DS:
        a, b = load(name, True); c, d = load(name, False)
        if DRY: a, b, c, d = a[:DRY], b[:DRY], c[:DRY], d[:DRY]
        _DS[name] = (a, b, c, d)
    Xtr, Ytr, Xte, Yte = _DS[name]''', '''def use_data(name):
    """Point the module-level Xtr/Ytr/Xte/Yte at dataset `name` (cached on the device). NLAB = number of labelled
    training images, stored first (STL-10 appends its unlabelled split with label -1)."""
    global Xtr, Ytr, Xte, Yte, NLAB
    if name not in _DS:
        a, b = load(name, True); c, d = load(name, False)
        if DRY: a, b, c, d = a[:DRY], b[:DRY], c[:DRY], d[:DRY]
        _DS[name] = (a, b, c, d)
    Xtr, Ytr, Xte, Yte = _DS[name]
    NLAB = min(_NLAB.get(name, Xtr.shape[0]), Xtr.shape[0])''')
# kNN bank and linear probe use labelled images only
src = rep(src, '''    ftr, fte = feats(Xtr[:20000]), feats(Xte)
    ytr = Ytr[:20000]; correct = 0''', '''    nb = min(20000, NLAB)
    ftr, fte = feats(Xtr[:nb]), feats(Xte)
    ytr = Ytr[:nb]; correct = 0''')
src = rep(src, '''        ntr = Xtr.shape[0] if sub is None else min(sub, Xtr.shape[0])''', '''        ntr = NLAB if sub is None else min(sub, NLAB)''')

# ---------------------------------------------------------------- worker: backbones
src = rep(src, '''class Net(nn.Module):''', '''class MixerBlock(nn.Module):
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

class Net(nn.Module):''')
src = rep(src, '''        if arch == "vits96m":
            r = ModernViT(); fd = 384''', '''        if arch == "vits96m":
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
            r.classifier[-1] = nn.Identity(); fd = 256''')
worker_end = src.index("\n'''\n\nOUT = ")
assert "def run(cfg)" in src[:worker_end]

# ---------------------------------------------------------------- launcher: data preparation
prep = r'''
def _save(name, xtr, ytr, xte, yte, nlab=None, out="/kaggle/tmp/data"):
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
    if os.path.exists("/kaggle/tmp/data/pathmnist_test.npz"): return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "medmnist"], check=False)
    import medmnist
    tr = medmnist.PathMNIST(split="train", size=64, download=True, root="/kaggle/tmp")
    te = medmnist.PathMNIST(split="test", size=64, download=True, root="/kaggle/tmp")
    _save("pathmnist", tr.imgs.transpose(0, 3, 1, 2).copy(), tr.labels.reshape(-1), te.imgs.transpose(0, 3, 1, 2).copy(), te.labels.reshape(-1))
def prep_eurosat():
    import numpy as np
    from PIL import Image
    if os.path.exists("/kaggle/tmp/data/eurosat_test.npz"): return
    ds = torchvision.datasets.EuroSAT("/kaggle/tmp", download=True)
    X = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8).transpose(2, 0, 1) for p, _ in ds.samples])
    Y = np.array([c for _, c in ds.samples])
    rng = np.random.default_rng(0); te = np.zeros(len(Y), bool)
    for c in np.unique(Y):   # stratified 80/20 split, fixed seed
        idx = np.where(Y == c)[0]; te[rng.choice(idx, len(idx) // 5, replace=False)] = True
    tr = np.where(~te)[0]; tr = tr[rng.permutation(len(tr))]
    _save("eurosat", X[tr], Y[tr], X[te], Y[te])
def prep_stl10():
    import numpy as np
    if os.path.exists("/kaggle/tmp/data/stl10_test.npz"): return
    tr = torchvision.datasets.STL10("/kaggle/tmp", split="train", download=True)
    un = torchvision.datasets.STL10("/kaggle/tmp", split="unlabeled", download=True)
    te = torchvision.datasets.STL10("/kaggle/tmp", split="test", download=True)
    x = np.concatenate([tr.data, un.data]); y = np.concatenate([tr.labels, -np.ones(len(un.data), dtype=np.int64)])
    _save("stl10", x, y, te.data, np.asarray(te.labels), nlab=len(tr.data))
def prep_food101():
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    if os.path.exists("/kaggle/tmp/data/food101_test.npz"): return
    def split(s):
        ds = torchvision.datasets.Food101("/kaggle/tmp", split=s, download=True)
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
'''
anchor = "\nng = max(1, torch.cuda.device_count())"
src = rep(src, anchor, prep + anchor)

# ---------------------------------------------------------------- launcher: configs
a = src.index("# BATCH 22 (Kaggle 2xT4; pre-registered in FINDINGS B22)"); b = src.index("def cost(c):")
def config_block(batch, pairs, budget_h):
    lines = [f"# BATCH {batch} (Kaggle 2xT4; pre-registered in FINDINGS B{batch}): new model families on new datasets. Per pair:",
             "#  a boundary pair at constant settings (beta .996, tau_t .04, x 1.25 and 2.5, batch 256) and a 16x pair under",
             "#  DINO's schedules (base batch 64 -> 1024, beta0 .996^16, cosine beta, tau_t .04 -> .07 over 30% of training,",
             "#  cosine weight decay and lr, lr x2), standard rule (m .9) vs ours (m .9^16). No local crops.",
             "def BND(tag, arch, data, x, ep, micro, gpu):",
             "    return G(f'B%d_{tag}_x{x}' % BATCHNO, 0.04, X(0.996, x), 0.996, ep, arch=arch, data=data, micro=micro, gpu=gpu)",
             "def SCL(tag, arch, data, rule, ep, micro, gpu):",
             "    m = 0.9 if rule == 'ema' else round(0.9 ** 16, 8)",
             "    return G(f'B%d_{tag}_16x_{rule}' % BATCHNO, 0.07, m, round(0.996 ** 16, 8), ep, arch=arch, data=data, bs=1024, micro=micro,",
             "             lr_mult=2.0, tau0=0.04, warm_ep=round(0.3 * ep), recipe=True, n_local=0, gpu=gpu)",
             f"BATCHNO = {batch}",
             "configs = []"]
    for tag, arch, data, bep, sep, micro, gpu in pairs:
        g0, g1 = (0, 1) if gpu == "SPLIT" else (gpu, gpu)
        lines.append(f"configs += [BND('{tag}', '{arch}', '{data}', 1.25, {bep}, {micro}, {g0}), BND('{tag}', '{arch}', '{data}', 2.5, {bep}, {micro}, {g0}),")
        lines.append(f"            SCL('{tag}', '{arch}', '{data}', 'ema', {sep}, {micro}, {g1}), SCL('{tag}', '{arch}', '{data}', 'ours', {sep}, {micro}, {g1})]")
    return "\n".join(lines) + "\n", budget_h
for batch, pairs, budget, fn in (
        (25, [("mbv3_path", "mbv3", "pathmnist", 15, 30, 512, 0), ("mixer_eurosat", "mixer64", "eurosat", 30, 100, 512, 1)], 9.0, "kaggle_dino_b25.py"),
        (26, [("convnext_stl", "convnext_t", "stl10", 10, 25, 256, 0), ("swin_tin", "swin_t", "tin", 10, 25, 256, 1)], 11.5, "kaggle_dino_b26.py"),
        (27, [("maxvit_food", "maxvit64", "food101", 10, 35, 256, "SPLIT")], 11.5, "kaggle_dino_b27.py")):
    block, bh = config_block(batch, pairs, budget)
    s = src[:a] + block + src[b:]
    s = rep(s, "SESSION_T0 = time.time(); SESSION_BUDGET = 23.0 * 3600", f"SESSION_T0 = time.time(); SESSION_BUDGET = {bh} * 3600")
    s = rep(s, s[:s.index("import os, sys, json, subprocess, time")],
            f"# Kaggle 2xT4 batch {batch} of the DINO feedback-loop experiments: new backbone families on new datasets (FINDINGS B{batch}).\n"
            "# Built by build_b25.py from kaggle_dino_b22.py. Gradient accumulation (cfg 'micro'); one update per full batch.\n")
    open(fn, "w").write(s); print("wrote", fn, len(s))
