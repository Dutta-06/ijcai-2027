"""Build the third-seed batch B43 (seed 2 of all six methods on the five further families) from kaggle_dino_b37a.py.
Changes against B37a: (1) worker: optional ONLY=<run name> filter; (2) launcher: one fresh process per run, queued per GPU
(B37a/b lost the 6th run on GPU 0 and the 2nd on GPU 1 to CUDA out-of-memory inside a long-lived worker process); (3) configs."""
import sys
s = open("kaggle_dino_b37a.py").read()
def rep(a, c):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, c)
# (1) worker filter
rep('configs = [c for i, c in enumerate(json.load(open(f"{OUT}/configs.json"))) if c.get("gpu", i % NW) == GPU]\n',
    'configs = [c for i, c in enumerate(json.load(open(f"{OUT}/configs.json"))) if c.get("gpu", i % NW) == GPU]\n'
    'if os.environ.get("ONLY"): configs = [c for c in configs if c["name"] == os.environ["ONLY"]]   # one run per process (B43)\n')
# (2) launcher
rep('''procs = [subprocess.Popen([sys.executable, f"{OUT}/worker.py"],
                          env={**os.environ, "WORKER": str(i), "NWORKERS": str(ng), "CUDA_VISIBLE_DEVICES": str(i),
                               "SESSION_T0": str(SESSION_T0), "SESSION_BUDGET": str(SESSION_BUDGET)})
         for i in range(ng)]
rc = [p.wait() for p in procs]
print("worker return codes", rc, flush=True)
''', '''import threading
RC = {}
def gpu_queue(i):
    """Run this GPU's configs one after the other, each in a fresh process, so no memory is carried from one run to the next."""
    durs = []
    for c in [c for k, c in enumerate(configs) if c.get("gpu", k % ng) == i]:
        est = max(durs) if durs else 0.0
        if time.time() - SESSION_T0 + est > SESSION_BUDGET:
            print(f"[gpu{i}] SKIPPED {c['name']} (session guard: elapsed {(time.time()-SESSION_T0)/3600:.2f} h + est {est/3600:.2f} h > budget)", flush=True); continue
        t1 = time.time()
        RC[c["name"]] = subprocess.run([sys.executable, f"{OUT}/worker.py"],
                                       env={**os.environ, "WORKER": str(i), "NWORKERS": str(ng), "CUDA_VISIBLE_DEVICES": str(i), "ONLY": c["name"],
                                            "SESSION_T0": str(SESSION_T0), "SESSION_BUDGET": str(1e12)}).returncode
        durs.append(time.time() - t1)
        print(f"[gpu{i}] PROCESS {c['name']} rc {RC[c['name']]} in {durs[-1]:.0f}s", flush=True)
ths = [threading.Thread(target=gpu_queue, args=(i,)) for i in range(ng)]
for t in ths: t.start()
for t in ths: t.join()
print("process return codes", RC, flush=True)
''')
# (3) configs
i = s.index("def ALT(tag, arch, data, kind, ep, micro, gpu, seed=0):"); j = s.index("def cost(c):")
FAM = dict(mbv3=("mbv3_path", "mbv3", "pathmnist", 30, 512), mixer=("mixer_eurosat", "mixer64", "eurosat", 100, 512),
           convnext=("convnext_stl", "convnext_t", "stl10", 25, 256), swin=("swin_tin", "swin_t", "tin", 25, 256),
           maxvit=("maxvit_food", "maxvit64", "food101", 35, 256))
METH = ["ours", "ema", "fixedm0.5", "SK", "fixedm0.8", "noscale"]
def line(f, meth, gpu):
    tag, arch, data, ep, micro = FAM[f]
    return f"R('{tag}', '{arch}', '{data}', '{meth}', {ep}, {micro}, {gpu})"
PLAN = {
 "a": ([("swin", m) for m in METH[:5]],                                                        # GPU 0: about 10.0 h
       [("mbv3", m) for m in METH[:5]] + [("convnext", m) for m in METH[:5]]),                 # GPU 1: about 10.0 h
 "b": ([("mbv3", "noscale"), ("mixer", "ours")] + [("maxvit", m) for m in METH[:5]],          # GPU 0: about 10.2 h
       [("mixer", m) for m in METH[1:]] + [("convnext", "noscale"), ("maxvit", "noscale"), ("swin", "noscale")])}   # GPU 1: about 10.3 h
which = sys.argv[1]
g0, g1 = PLAN[which]
cfg = ('''def R(tag, arch, data, kind, ep, micro, gpu, seed=2):
    """One 16x run of batch 43: the SCL settings of B25-B27 (base batch 64 -> 1024, cosine beta from beta0, tau_t .04 -> .07 over
    30% of training, cosine wd and lr, lr x2, no local crops). kind: ema (standard rule), ours, noscale, SK, fixedm0.8, fixedm0.5."""
    b16 = round(0.996 ** 16, 8)
    m, beta, norm = {'ema': (0.9, b16, 'center'), 'ours': (round(0.9 ** 16, 8), b16, 'center'), 'noscale': (0.9, 0.996, 'center'),
                     'SK': (0.9, b16, 'sk'), 'fixedm0.8': (0.8, b16, 'center'), 'fixedm0.5': (0.5, b16, 'center')}[kind]
    return G(f'B43_{tag}_16x_{kind}_s{seed}', 0.07, m, beta, ep, seed=seed, arch=arch, data=data, bs=1024, micro=micro, norm=norm,
             lr_mult=2.0, tau0=0.04, warm_ep=round(0.3 * ep), recipe=True, n_local=0, gpu=gpu)
configs = []
configs += [''' + ",\n            ".join(line(f, m, 0) for f, m in g0) + ''']
configs += [''' + ",\n            ".join(line(f, m, 1) for f, m in g1) + ''']
''')
s = s[:i] + cfg + s[j:]
rep("SESSION_BUDGET = 9.0 * 3600", "SESSION_BUDGET = 11.3 * 3600")
head = s.split("\n", 1)
s = (f"# BATCH 43{which} (Kaggle 2xT4; pre-registered in FINDINGS B43): third seeds (seed 2) of all six methods at 16x for the five further\n"
     "#  families, built by build_b43.py from kaggle_dino_b37a.py. One fresh process per run. The original header follows.\n") + s
open(f"kaggle_dino_b43{which}.py", "w").write(s)
names = [f"{FAM[f][0]}:{m}" for f, m in g0 + g1]; print(which, len(g0), "+", len(g1), "runs")
open(f"b43{which}_names.txt", "w").write("\n".join(names))
