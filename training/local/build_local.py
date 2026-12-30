"""Build the scripts for a local single GPU (RTX 4060, 8 GB) from the Colab seed scripts, which already ran end to end:
local_b51_cifar_k48_k64.py  (from colab_b46b_cifar100.py) seeds 1 and 2 at the momenta of 48x and 64x, ours and fixed m .5,
                            B45's sweep recipe (ResNet-18, CIFAR-10, batch 256, 20 epochs); B45 has seed 0 of each
local_b47_in100_vits.py     (from colab_b47_in100_vits.py) the remaining B47 runs, same names, centring runs at micro-batch 64
Changes for a local machine, and only these: every /kaggle/ path becomes ./kaggle/ under the folder the script is started in;
the ImageNet-100 download uses threads instead of processes (a process pool re-runs the script on Windows); no session budget;
the run list. The worker code is unchanged."""
def rep(s, a, c, n=1):
    assert s.count(a) == n, (s.count(a), a[:80]); return s.replace(a, c)
def localise(s):
    assert "kaggle.com" not in s
    s = s.replace("/kaggle/", "./kaggle/")
    s = s.replace('SESSION_BUDGET = float(os.environ.get("BUDGET_H", "23")) * 3600', 'SESSION_BUDGET = float(os.environ.get("BUDGET_H", "10000")) * 3600')
    s = s.replace("    from multiprocessing import Pool\n", "    from multiprocessing.pool import ThreadPool as Pool   # threads: a process pool re-runs this script on Windows\n")
    s = rep(s, 'OUT = "./kaggle/working"\nSMOKE', 'OUT = os.environ.get("OUT", "./kaggle/working")\nSMOKE')
    return s
# ------------------------------------------------------------------ B51: CIFAR-10 at the momenta of 48x and 64x
s = localise(open("colab_b46b_cifar100.py").read())
i = s.index("configs = [K32('c10', 'SK', 2, 0),"); j = s.index("def cost(c):")
s = s[:i] + '''def LK(k, kind, seed):   # exactly B45's LK: B21's sweep recipe (20 epochs, constant beta, tau_t .04, batch 256, AdamW lr 5e-4) at the momenta of a k-fold scale-up
    b = round(0.996 ** k, 8)
    m, norm = {'ours': (0.9 ** k, 'center'), 'fixedm0.5': (0.5, 'center'), 'ema': (0.9, 'center'), 'SK': (0.9, 'sk')}[kind]
    return dict(G(f"B51_k{k}_{kind}_s{seed}", 0.04, m, b, 20, seed=seed, norm=norm), gpu=0)
# 48x first: the paper's claim that a fixed centre momentum of .5 collapses at 48x while ours stays healthy rests on B45's seed 0
configs = [LK(48, 'ours', 1), LK(48, 'fixedm0.5', 1), LK(48, 'ours', 2), LK(48, 'fixedm0.5', 2),
           LK(64, 'ours', 1), LK(64, 'fixedm0.5', 1), LK(64, 'ours', 2), LK(64, 'fixedm0.5', 2)]
if os.environ.get("START"): configs = configs[int(os.environ["START"]):]
if os.environ.get("RUNS"): configs = configs[:int(os.environ["RUNS"])]
''' + s[j:]
s = rep(s, 'BK = os.environ.get("BACKUP", "/content/drive/MyDrive/dino_colab/b46b_cifar100")', 'BK = os.environ.get("BACKUP", "/content/drive/MyDrive/dino_colab/b51")')
s = "# LOCAL single GPU: B51, seeds 1 and 2 at the momenta of 48x and 64x (ours and fixed m .5; B45's recipe). Built by build_local.py.\n#  Run from an empty folder:  python -u local_b51_cifar_k48_k64.py > b51.log 2>&1   Results: ./kaggle/working/results.jsonl (resumes).\n" + s
open("local_b51_cifar_k48_k64.py", "w").write(s)
# ------------------------------------------------------------------ B47 on 8 GB
s = localise(open("colab_b47_in100_vits.py").read())
s = rep(s, '''bs=4096, micro=128,
             lr_mult=4.0, opt=opt, gpu=0)''', '''bs=4096, micro=(128 if kind == 'SK' else int(os.environ.get("MICRO", "64"))),
             lr_mult=4.0, opt=opt, gpu=0)   # micro-batch only splits the batch for memory: the centre and teacher update once per batch of 4096''')
i = s.index("configs = [VS('ema', 'lamb', 1), VS('ours', 'lamb', 1)"); j = s.index('if os.environ.get("START"): configs')
s = s[:i] + '''# B47_vits16x_ema_lamb_s1 is done (Colab, 29 Dec). Order: complete the LAMB row's standard rule and ours, then the centring
# alternatives. SK normalises within each micro-batch of 128 and does not fit in 8 GB, so its runs are left to a 16 GB GPU (SK=1 adds them).
CEN = ('fixedm0.5', 'fixedm0.8', 'noscale')
configs = [VS('ours', 'lamb', 1), VS('ema', 'lamb', 2), VS('ours', 'lamb', 2)]
configs += [VS(k, 'lamb', 1) for k in CEN] + [VS(k, 'lamb', 2) for k in CEN]
# the AdamW alternatives and all SK runs are planned for Kaggle (kaggle_dino_b47k*.py); ADAMW=1 / SK=1 add them here instead
if os.environ.get('ADAMW') == '1': configs += [VS(k, 'adamw', 1) for k in CEN] + [VS(k, 'adamw', 2) for k in CEN]
if os.environ.get("SK") == "1": configs += [VS('SK', o, sd) for sd in (1, 2) for o in ('lamb', 'adamw')]
''' + s[j:]
s = "# LOCAL single GPU (8 GB): the remaining B47 runs (ViT-S/12, ImageNet-100, 16x). Built by build_local.py from colab_b47_in100_vits.py.\n#  Run from a folder with about 20 GB free:  python -u local_b47_in100_vits.py > b47.log 2>&1   MICRO=32 if 64 runs out of memory. Resumes.\n" + s
open("local_b47_in100_vits.py", "w").write(s)
print("built")
