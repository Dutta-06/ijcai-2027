"""Build the two Colab seed scripts (single GPU, one fresh process per run, resume, optional Google Drive backup):
colab_b46b_cifar100.py (from kaggle_dino_b46b.py) and colab_b47_in100_vits.py (from kaggle_dino_b30.py, the script whose
worker produced the ViT-S ImageNet-100 rows of Table 1)."""
import re
B43 = open("kaggle_dino_b43a.py").read()
OLD_LAUNCH = '''procs = [subprocess.Popen([sys.executable, f"{OUT}/worker.py"],
                          env={**os.environ, "WORKER": str(i), "NWORKERS": str(ng), "CUDA_VISIBLE_DEVICES": str(i),
                               "SESSION_T0": str(SESSION_T0), "SESSION_BUDGET": str(SESSION_BUDGET)})
         for i in range(ng)]
rc = [p.wait() for p in procs]
print("worker return codes", rc, flush=True)
'''
i = B43.index("import threading\nRC = {}"); j = B43.index('print("process return codes", RC, flush=True)\n') + len('print("process return codes", RC, flush=True)\n')
B43_LAUNCH = B43[i:j]
def colab_launch(batch):
    return '''import threading, shutil
RC = {}
BK = os.environ.get("BACKUP", "/content/drive/MyDrive/dino_colab/%s")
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
    for c in [c for k, c in enumerate(configs) if c.get("gpu", k %% ng) == i]:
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
''' % batch
def rep(s, a, c, n=1):
    assert s.count(a) == n, (s.count(a), a[:80]); return s.replace(a, c)
# ---------------------------------------------------------------- CIFAR-100
s = open("kaggle_dino_b46b.py").read()
i = s.index("configs = []\nconfigs += [K32("); j = s.index("def cost(c):")
order = [("ema", 1), ("ours", 1), ("ema", 2), ("ours", 2), ("fixedm0.8", 1), ("fixedm0.8", 2), ("SK", 1), ("fixedm0.5", 1), ("noscale", 1), ("SK", 2), ("fixedm0.5", 2), ("noscale", 2)]
s = s[:i] + "configs = [K32('c10', 'SK', 2, 0),   # the one CIFAR-10 run that B46a's time limit left out\n           " + ",\n           ".join(f"K32('c100', '{k}', {sd}, 0)" for k, sd in order) + "]\n" + s[j:]
s = rep(s, B43_LAUNCH, colab_launch("b46b_cifar100"))
s = rep(s, "SESSION_BUDGET = 7.5 * 3600", 'SESSION_BUDGET = float(os.environ.get("BUDGET_H", "23")) * 3600')
s = "# COLAB (one GPU): third seeds for the CIFAR-100 row of Table 1, and the last CIFAR-10 run (SK, seed 2). Run:  !python -u colab_b46b_cifar100.py 2>&1 | tee /content/b46b.log\n#  Optional: mount Google Drive first for a backup after every run; BUDGET_H (default 23) caps the session. Resumes from results.jsonl.\n" + s
open("colab_b46b_cifar100.py", "w").write(s)
# ---------------------------------------------------------------- ImageNet-100 ViT-S (AdamW and LAMB rows)
s = open("kaggle_dino_b30.py").read()
s = rep(s, 'configs = [c for i, c in enumerate(json.load(open(f"{OUT}/configs.json"))) if c.get("gpu", i % NW) == GPU]\n',
        'configs = [c for i, c in enumerate(json.load(open(f"{OUT}/configs.json"))) if c.get("gpu", i % NW) == GPU]\n'
        'if os.environ.get("ONLY"): configs = [c for c in configs if c["name"] == os.environ["ONLY"]]   # one run per process\n')
s = rep(s, OLD_LAUNCH, colab_launch("b47_in100_vits"))
i = s.index("def VL(name, m, beta, gpu, norm=\"center\"):"); j = s.index("def cost(c):")
cfg = '''def VS(kind, opt, seed):
    """ViT-S/12, ImageNet-100 at 96 px, 16x: batch 4096 (32 x 128), lr 5e-4 x 4, 30 epochs, tau_t .04, as B17, B19, B20, B22, B29, B30."""
    m, beta, norm = {'ema': (0.9, B16, 'center'), 'ours': (0.9 ** 16, B16, 'center'), 'noscale': (0.9, 0.996, 'center'),
                     'SK': (0.9, B16, 'sk'), 'fixedm0.8': (0.8, B16, 'center'), 'fixedm0.5': (0.5, B16, 'center')}[kind]
    return G(f'B47_vits16x_{kind}_{opt}_s{seed}', 0.04, m, beta, 30, seed=seed, norm=norm, arch="vits96", data="in100", bs=4096, micro=128,
             lr_mult=4.0, opt=opt, gpu=0)
ALTS = ('SK', 'fixedm0.5', 'fixedm0.8', 'noscale')
# order of priority: the standard rule and ours with LAMB (one seed so far), then the alternatives, seed 1 before seed 2
configs = [VS('ema', 'lamb', 1), VS('ours', 'lamb', 1), VS('ema', 'lamb', 2), VS('ours', 'lamb', 2)]
configs += [VS(k, 'lamb', 1) for k in ALTS] + [VS(k, 'adamw', 1) for k in ALTS]
configs += [VS(k, 'lamb', 2) for k in ALTS] + [VS(k, 'adamw', 2) for k in ALTS]
if os.environ.get("START"): configs = configs[int(os.environ["START"]):]   # START=k skips the first k (to split the list over runtimes)
if os.environ.get("RUNS"): configs = configs[:int(os.environ["RUNS"])]   # RUNS=n then keeps the next n
'''
s = s[:i] + cfg + s[j:]
m = re.search(r"SESSION_BUDGET = [\d.]+ \* 3600", s); s = s.replace(m.group(0), 'SESSION_BUDGET = float(os.environ.get("BUDGET_H", "23")) * 3600')
s = "# COLAB (one GPU): seeds 1 and 2 for the two ViT-S ImageNet-100 rows of Table 1 (20 runs in order of priority). Run:\n#  !python -u colab_b47_in100_vits.py 2>&1 | tee /content/b47.log     (START=k skips the first k, RUNS=n keeps the next n; BUDGET_H caps the session; resumes)\n" + s
open("colab_b47_in100_vits.py", "w").write(s)
print("built")
