# B49: seeds for the ViT-B/12 ImageNet-100 row of Table 1 (96 px, 30 epochs, batch 4,096 as 16x). NOT YET RUN.
# Run in one cell of a Colab TPU v5e-1 runtime, after putting training/tpu/colab_tpu_setup.py at /content/colab_tpu_setup.py.
# Built from b31_queue_cell.py, which produced the row's alternatives: same base settings, worker and environment; only the
# run list, the folder name and how the setup file arrives differ (b31 received it as base64 chunks; here it is the file itself).
# START=k skips the first k runs and RUNS=n keeps the next n, to split the list over sessions (set them before running the cell).
import json, os, subprocess, hashlib
assert hashlib.md5(open("/content/colab_tpu_setup.py", "rb").read()).hexdigest() == "538867204994d80778ea14b5be55cd6d", "wrong colab_tpu_setup.py"
os.makedirs("/content/b49", exist_ok=True); os.makedirs("/content/tpu_work", exist_ok=True); os.makedirs("/content/tmp", exist_ok=True)
base = dict(tau0=0.04, tau1=0.04, warm_ep=0, smin=0.4, tau_s=0.1, data="in100", aug="default", micro=128, worker=0, epochs=30,
            arch="vitb96", bs=4096, lr_mult=4.0)
B16 = 0.996 ** 16
KIND = {"ema": dict(m=0.9, beta=B16, norm="center"), "ours": dict(m=0.9 ** 16, beta=B16, norm="center"),
        "SK": dict(m=0.9, beta=B16, norm="sk"), "noscale": dict(m=0.9, beta=0.996, norm="center"),
        "fixedm0.8": dict(m=0.8, beta=B16, norm="center"), "fixedm0.5": dict(m=0.5, beta=B16, norm="center")}
# order of priority: third seed of the standard rule and ours (seeds 0 and 1 exist), then seeds 1 and 2 of the alternatives
ORDER = [("ema", 2), ("ours", 2)] + [(k, 1) for k in ("SK", "fixedm0.5", "fixedm0.8", "noscale")] + [(k, 2) for k in ("SK", "fixedm0.5", "fixedm0.8", "noscale")]
cfgs = [dict(base, name=f"B49_vitb16x_{k}_s{s}", seed=s, **KIND[k]) for k, s in ORDER]
cfgs = cfgs[int(os.environ.get("START", "0")):]
if os.environ.get("RUNS"): cfgs = cfgs[:int(os.environ["RUNS"])]
json.dump(cfgs, open("/content/b49/configs.json", "w"))
open("/content/b49/run_queue.sh", "w").write("""#!/bin/bash
until grep -q "SETUP DONE" /content/setup.log 2>/dev/null; do sleep 20; done
cp /content/tpu_work/tpu_out/worker.py /content/b49/worker.py
cd /content/b49 && exec env BACKEND=tpu PREC=medium TPU_MODE=defer TORCH_TPU_DEFER_AND_FUSE=1 SYNC_EVERY=1 SYNC_MICRO=1 \\
  DATA=/content/tmp/data OUT=/content/b49 CONFIGS=/content/b49/configs.json /content/tmp/venv/bin/python -u worker.py > /content/b49/b49.log 2>&1
""")
os.chmod("/content/b49/run_queue.sh", 0o755)
p = subprocess.Popen("cd /content && WORK=/content/tpu_work TMPD=/content/tmp NCHIP=1 exec python3 -u colab_tpu_setup.py > /content/setup.log 2>&1", shell=True)
q = subprocess.Popen("nohup /content/b49/run_queue.sh > /dev/null 2>&1 &", shell=True)
print("setup pid", p.pid)
for c in cfgs: print(c["name"], round(c["m"], 6), round(c["beta"], 8), c["norm"], c["arch"], c["bs"], c["lr_mult"], "seed", c["seed"])
