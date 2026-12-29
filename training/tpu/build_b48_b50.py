"""Build the remaining ImageNet-1k TPU seed scripts from the two scripts that already ran end to end on the Kaggle TPU v5e-8:
kaggle_in1k_b48a.py, kaggle_in1k_b48b.py (from kaggle_in1k_b35f.py: 64 px, 5 epochs, batch 4,096 as 16x) and
kaggle_in1k_b50.py (from kaggle_in1k_b44.py: real batch 16,384, 20 epochs). Only the header comment, the run list CFGS and the
one-chip fallback order SEQ change; worker, data, pin test and keep-alive code are byte-identical to the sources."""
def cut(s, a, b):
    i = s.index(a); j = s.index(b, i); return i, j
KIND = {"ema": ("0.9", "B16", ""), "ours": ("0.9 ** 16", "B16", ""), "noscale": ("0.9", "0.996", ""), "SK": ("0.9", "B16", ', norm="sk"'),
        "fixedm0.8": ("0.8", "B16", ""), "fixedm0.5": ("0.5", "B16", "")}
def cfg_block(prefix, tag, arch_of, runs, bs, lr, seq):
    L = []
    for w, (arch, kind, seed) in enumerate(runs):
        m, beta, extra = KIND[kind]
        L.append(f'V("{prefix}_{arch_of[arch]}{tag}_{kind}_s{seed}", "{arch}", {m}, {beta}, {bs}, {lr}, {seed}, {w}{extra})')
    names = [l.split('"')[1] for l in L]
    return "CFGS = [" + ",\n        ".join(L) + "]\n", names
def build(src, out, header, prefix, tag, runs, bs, lr, nseq):
    s = open(src).read()
    block, names = cfg_block(prefix, tag, {"vits64": "vits", "vitb64": "vitb"}, runs, bs, lr, None)
    i, j = cut(s, "CFGS = [", "# without one-process-per-chip pinning")
    s = s[:i] + block + s[j:]
    i, j = cut(s, "SEQ = [", "\n"); s = s[:i] + "SEQ = " + repr(names[:nseq]).replace("'", '"') + s[j:]
    assert len(names) <= 8 and len(set(names)) == len(names)
    open(out, "w").write(header + s); print(out, names)
S, B = "vits64", "vitb64"
build("kaggle_in1k_b35f.py", "kaggle_in1k_b48a.py",
      "# B48a: seeds 1 and 2 for the ViT-S/8 ImageNet-1k row of Table 1 (64 px, 5 epochs, batch 4,096 as 16x), part 1 of 2. Built by build_b48_b50.py from kaggle_in1k_b35f.py;\n#  only the run list differs. NOT YET RUN. Kaggle TPU v5e-8, internet on, output of the notebook dino-in1k-prep64 attached. About 1.6 h.\n",
      "B48", "16x", [(S, "ema", 1), (S, "ours", 1), (S, "ema", 2), (S, "ours", 2), (S, "SK", 1), (S, "fixedm0.5", 1), (S, "fixedm0.8", 1), (S, "noscale", 1)], 4096, 4.0, 4)
build("kaggle_in1k_b35f.py", "kaggle_in1k_b48b.py",
      "# B48b: seeds for the ViT-S/8 and ViT-B/8 ImageNet-1k rows of Table 1 (64 px, 5 epochs, batch 4,096 as 16x), part 2 of 2. Built by build_b48_b50.py from kaggle_in1k_b35f.py;\n#  only the run list differs. NOT YET RUN. Kaggle TPU v5e-8, internet on, output of the notebook dino-in1k-prep64 attached. About 3.5 h (ViT-B sets the length).\n",
      "B48", "16x", [(B, "ema", 1), (B, "ours", 2), (B, "ema", 2), (S, "SK", 2), (S, "fixedm0.5", 2), (S, "fixedm0.8", 2), (S, "noscale", 2)], 4096, 4.0, 3)
build("kaggle_in1k_b44.py", "kaggle_in1k_b50.py",
      "# B50: further seeds for the real batch of 16,384 on ImageNet-1k (ViT-S/8, 64 px, 20 epochs; Table 1's row from DINO's base of 1,024). Built by build_b48_b50.py from\n#  kaggle_in1k_b44.py; only the run list differs (the batch-1,024 reference is not repeated). NOT YET RUN. Kaggle TPU v5e-8, internet on, output of dino-in1k-prep64 attached. About 6 h.\n",
      "B50", "16k", [(S, "ours", 2), (S, "ema", 2), (S, "fixedm0.5", 1), (S, "SK", 1), (S, "noscale", 1), (S, "fixedm0.5", 2), (S, "SK", 2), (S, "noscale", 2)], 16384, 8.0, 2)
