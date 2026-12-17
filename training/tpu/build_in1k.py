"""Build kaggle_in1k_b18.py from tpu_launcher_template.py (session flow, install, probe, pinning helpers) with an
ImageNet-1k prep step and a one-run-per-chip science phase; the worker is tpu_worker_in1k.py."""
t = open("tpu_launcher_template.py").read()
def cut(a, b):
    i = t.index(a); j = t.index(b, i); return i, j
# 1. header
i = t.index("import os, sys, json"); t = '''# Kaggle TPU v5e-8 session, batch 18 of the DINO feedback-loop study (pre-registered in FINDINGS as B18):
#  ImageNet-1k (Kaggle "imagenet-object-localization-challenge", 1.28M train / 50k val) at 64 px, early-training (5 ep)
#  stability test of the 16x batch-scaling rules from DINO's default centre momentum: ViT-B/8 and ViT-S/8, our rule
#  (m -> m^16) vs the existing EMA rule (beta -> beta^16 only), plus 1x references. One run per chip.
# Everything lands in /kaggle/working/tpu_out (launcher.log, runs/w*.log, runs/results_w*.jsonl, summary.json).
''' + t[i:]
t = t.replace('BUDGET_S = float(os.environ.get("BUDGET_S", 7.5 * 3600))', 'BUDGET_S = float(os.environ.get("BUDGET_S", 8.5 * 3600))')
t = t.replace('STALL_S = float(os.environ.get("STALL_S", 2400))', 'STALL_S = float(os.environ.get("STALL_S", 5400))   # an ImageNet-1k ViT-B epoch is ~40 min')
t = t.replace('for d_ in (OUT, DATA, f"{OUT}/bench", f"{OUT}/parity", f"{OUT}/pin"): os.makedirs(d_, exist_ok=True)',
              'for d_ in (OUT, f"{OUT}/runs", f"{OUT}/pin"): os.makedirs(d_, exist_ok=True)')
# 2. prep script
i, j = cut("PREP_SRC = r'''", "CHECK_SRC = r'''")
t = t[:i] + open("in1k_prep_src.py").read() + "\n" + t[j:]
# 3. configs
i, j = cut("# ---------------------------------------------------------------- configs", "# ---------------------------------------------------------------- process helpers")
t = t[:i] + '''# ---------------------------------------------------------------- configs (pre-registered in FINDINGS B18)
EP = int(os.environ.get("IN1K_EPOCHS", "5"))
def V(name, arch, m, beta, bs, lr_mult, seed, worker):
    return dict(name=name, tau0=0.04, tau1=0.04, warm_ep=0, m=round(m, 8), beta=round(beta, 8), smin=0.4, epochs=EP, seed=seed,
                norm="center", tau_s=0.1, arch=arch, data="in1k", aug="default", bs=bs, micro=128, lr_mult=lr_mult, worker=worker)
B16 = 0.996 ** 16
CFGS = [V("B18_vitb16x_ours_s0", "vitb64", 0.9 ** 16, B16, 4096, 4.0, 0, 0), V("B18_vitb16x_ema_s0", "vitb64", 0.9, B16, 4096, 4.0, 0, 1),
        V("B18_vitb16x_ours_s1", "vitb64", 0.9 ** 16, B16, 4096, 4.0, 1, 2), V("B18_vitb16x_ema_s1", "vitb64", 0.9, B16, 4096, 4.0, 1, 3),
        V("B18_vitb1x_s0", "vitb64", 0.9, 0.996, 256, 1.0, 0, 4),
        V("B18_vits16x_ours_s0", "vits64", 0.9 ** 16, B16, 4096, 4.0, 0, 5), V("B18_vits16x_ema_s0", "vits64", 0.9, B16, 4096, 4.0, 0, 6),
        V("B18_vits1x_s0", "vits64", 0.9, 0.996, 256, 1.0, 0, 7)]
# without one-process-per-chip pinning: one chip, sequential, in this order (the session cannot fit all 8)
SEQ = ["B18_vits16x_ours_s0", "B18_vits16x_ema_s0", "B18_vitb16x_ours_s0", "B18_vitb16x_ema_s0", "B18_vits1x_s0", "B18_vitb1x_s0"]

''' + t[j:]
# 4. choose the data directory (needs ~17 GB at 64 px) before the prep process starts
a = "    prep = subprocess.Popen([sys.executable, f\"{OUT}/prep.py\"], env={**os.environ, \"DATA\": DATA, \"TMPD\": TMPD},"
assert t.count(a) == 1
t = t.replace(a, '''    need = 18e9 if not LOCAL else 1e8
    for cand in (f"{TMPD}/data", "/dev/shm/in1k", f"{WORK}/../in1k_data"):
        try:
            os.makedirs(cand, exist_ok=True); free = shutil.disk_usage(cand).free; log("data dir candidate", cand, "free GB", round(free / 1e9, 1))
            if free >= need: DATA = cand; break
        except Exception as e: log("data dir candidate failed", cand, repr(e)[:200])
    else: finish(f"no data directory with {need / 1e9:.0f} GB free"); sys.exit(0)
    log("DATA", DATA)
''' + a)
# 5. replace everything from the data phase to the end of the try block
i = t.index("    # ------------------------------------------------------------ 5. data")
j = t.index("except SystemExit:")
t = t[:i] + open("in1k_body_src.py").read() + t[j:]
t = t.replace('for f in sorted(glob.glob(f"{OUT}/parity/*/*.log")) + sorted(glob.glob(f"{OUT}/bench/r*/*.log")):',
              'for f in sorted(glob.glob(f"{OUT}/runs/*.log")):')
w = open("tpu_worker_in1k.py").read(); assert "'''" not in w
assert t.count("r'''__WORKER__'''") == 1
t = t.replace("r'''__WORKER__'''", "r'''" + w + "'''")
open("kaggle_in1k_b18.py", "w").write(t); print("built kaggle_in1k_b18.py", len(t))
