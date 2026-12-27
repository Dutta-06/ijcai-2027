"""Build B46: third seeds for the two CIFAR rows of Table 1 (ResNet-18, 32x, DINO's recipe), from kaggle_dino_b43a.py
(one fresh process per run). a = CIFAR-10 (6 runs), b = CIFAR-100 (12 runs)."""
import sys
s = open("kaggle_dino_b43a.py").read()
def rep(a, c):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, c)
i = s.index("def R(tag, arch, data, kind, ep, micro, gpu, seed=2):"); j = s.index("def cost(c):")
which = sys.argv[1]
if which == "a":      # CIFAR-10: fixed .5 and fixed .8 have one seed, no scaling and SK two, standard and ours three
    g0 = [("c10", "fixedm0.5", 1), ("c10", "noscale", 2)]
    g1 = [("c10", "fixedm0.8", 1), ("c10", "fixedm0.8", 2), ("c10", "fixedm0.5", 2), ("c10", "SK", 2)]
    budget = 3.5
else:                 # CIFAR-100: every method has one seed
    g0 = [("c100", k, 1) for k in ("ema", "fixedm0.8", "ours", "SK", "fixedm0.5", "noscale")]
    g1 = [("c100", k, 2) for k in ("ema", "fixedm0.8", "ours", "SK", "fixedm0.5", "noscale")]
    budget = 7.5
def line(d, kind, seed, gpu): return f"K32('{d}', '{kind}', {seed}, {gpu})"
cfg = '''def K32(data, kind, seed, gpu):
    """One 32x run of the CIFAR rows of Table 1: ResNet-18, DINO's recipe (REC), base batch 64 -> 2048, lr x sqrt(batch / 256),
    100 epochs. kind: ema (standard rule), ours, noscale, SK, fixedm0.8, fixedm0.5. Same settings as B6, B7, B19, B20 and B28."""
    b32 = round(0.996 ** 32, 8); bs = 64 * 32
    m, beta, norm = {'ema': (0.9, b32, 'center'), 'ours': (0.9 ** 32, b32, 'center'), 'noscale': (0.9, 0.996, 'center'),
                     'SK': (0.9, b32, 'sk'), 'fixedm0.8': (0.8, b32, 'center'), 'fixedm0.5': (0.5, b32, 'center')}[kind]
    tag = 'C10' if data == 'c10' else 'C100'
    return G(f'B46_{tag}_KB32_{kind}_s{seed}', 0.07, m, beta, 100, seed=seed, data=data, norm=norm, bs=bs, micro=512,
             lr_mult=(bs / 256) ** 0.5, gpu=gpu, **REC)
configs = []
configs += [''' + ",\n            ".join(line(d, k, sd, 0) for d, k, sd in g0) + ''']
configs += [''' + ",\n            ".join(line(d, k, sd, 1) for d, k, sd in g1) + ''']
'''
s = s[:i] + cfg + s[j:]
rep("SESSION_BUDGET = 11.3 * 3600", f"SESSION_BUDGET = {budget} * 3600")
k = s.index("# BATCH 43"); e = s.index("\n", s.index("\n", k) + 1) + 1
s = s[:k] + f"# BATCH 46{which} (Kaggle 2xT4): third seeds for the {'CIFAR-10' if which == 'a' else 'CIFAR-100'} row of Table 1 (ResNet-18, 32x, DINO's recipe),\n#  built by build_b46.py from kaggle_dino_b43a.py. One fresh process per run. The original header follows.\n" + s[e:]
open(f"kaggle_dino_b46{which}.py", "w").write(s)
print(which, len(g0), "+", len(g1), "runs, budget", budget, "h")
