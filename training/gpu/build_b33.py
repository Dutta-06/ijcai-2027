# Builds kaggle_dino_b33{a,b,c}.py from kaggle_dino_b25.py: the four alternatives (no scaling, Sinkhorn-Knopp, fixed centre
# m .8 and .5) for the 16x pair of each new model family of B25-B27, same settings as their SCL runs.
src = open("kaggle_dino_b25.py").read()
a = src.index("# BATCH 25 (Kaggle 2xT4; pre-registered in FINDINGS B25)"); b = src.index("def cost(c):")
HEAD = [
 "# BATCH 33 (Kaggle 2xT4, second account; pre-registered in FINDINGS B33): the alternatives at 16x for the new families.",
 "#  Same settings as the B25-B27 SCL runs (base batch 64 -> 1024, cosine beta from beta0, tau_t .04 -> .07 over 30% of",
 "#  training, cosine wd and lr, lr x2, no local crops). No scaling keeps beta0 .996 and m .9; the others use beta0 .996^16.",
 "def ALT(tag, arch, data, kind, ep, micro, gpu):",
 "    b16 = round(0.996 ** 16, 8)",
 "    m, beta, norm = {'noscale': (0.9, 0.996, 'center'), 'SK': (0.9, b16, 'sk'), 'fixedm0.8': (0.8, b16, 'center'),",
 "                     'fixedm0.5': (0.5, b16, 'center')}[kind]",
 "    return G(f'B33_{tag}_16x_{kind}', 0.07, m, beta, ep, arch=arch, data=data, bs=1024, micro=micro, norm=norm,",
 "             lr_mult=2.0, tau0=0.04, warm_ep=round(0.3 * ep), recipe=True, n_local=0, gpu=gpu)",
 "configs = []"]
ORDER = ["noscale", "SK", "fixedm0.8", "fixedm0.5"]
def block(pairs):
    L = list(HEAD)
    for tag, arch, data, ep, micro, gpu in pairs:
        if gpu == "SPLIT":   # one model over both GPUs: published alternatives first on each
            L.append(f"configs += [ALT('{tag}', '{arch}', '{data}', 'noscale', {ep}, {micro}, 0), ALT('{tag}', '{arch}', '{data}', 'SK', {ep}, {micro}, 1),")
            L.append(f"            ALT('{tag}', '{arch}', '{data}', 'fixedm0.8', {ep}, {micro}, 0), ALT('{tag}', '{arch}', '{data}', 'fixedm0.5', {ep}, {micro}, 1)]")
        else:
            L.append("configs += [" + ", ".join(f"ALT('{tag}', '{arch}', '{data}', '{k}', {ep}, {micro}, {gpu})" for k in ORDER) + "]")
    return "\n".join(L) + "\n"
for suf, pairs, bh in (
        ("a", [("mbv3_path", "mbv3", "pathmnist", 30, 512, 0), ("mixer_eurosat", "mixer64", "eurosat", 100, 512, 1)], 11.0),
        ("b", [("convnext_stl", "convnext_t", "stl10", 25, 256, 0), ("swin_tin", "swin_t", "tin", 25, 256, 1)], 11.0),
        ("c", [("maxvit_food", "maxvit64", "food101", 35, 256, "SPLIT")], 8.0)):
    s = src[:a] + block(pairs) + src[b:]
    old = "SESSION_T0 = time.time(); SESSION_BUDGET = 9.0 * 3600"
    assert old in s; s = s.replace(old, f"SESSION_T0 = time.time(); SESSION_BUDGET = {bh} * 3600", 1)
    s = s.replace("# Kaggle 2xT4 batch 25 of", f"# Kaggle 2xT4 batch 33{suf} of", 1)
    open(f"kaggle_dino_b33{suf}.py", "w").write(s); print("wrote", suf, len(s))
