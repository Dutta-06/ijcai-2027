# LOCAL single GPU (8 GB): B49, the third seed of the standard rule and ours on the ViT-B/12 ImageNet-100 row of Table 1
# (96 px, 30 epochs, batch 4,096 as 16x). Runs training/tpu/tpu_worker.py, the worker that produced this row on the TPU, in its CUDA mode.
# Run it from the folder where local_b47_in100_vits.py ran, which holds the prepared ImageNet-100 in ./kaggle/tmp/data:
#   python -u <repo>/training/local/local_b49_vitb.py > b49.log 2>&1
# Settings are those of b31_queue_cell.py / b49_queue_cell.py. Two differences from the TPU runs: float32 matrix products use TF32
# (the TPU runs used 1-pass bf16), and each batch of 4,096 is split into micro-batches of 32 (MICRO) to fit in 8 GB; centre and
# teacher update once per batch. ALTS=1 adds the eight alternatives' seeds (SK at micro-batch 128, which may not fit in 8 GB).
# Resumes: a run already in ./b49/results_w0.jsonl is skipped.
import os, sys, json, subprocess, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "..", "tpu", "tpu_worker.py")
DATA = os.path.abspath("./kaggle/tmp/data"); OUT = os.path.abspath("./b49"); os.makedirs(OUT, exist_ok=True)
assert os.path.exists(WORKER), f"tpu_worker.py not found at {WORKER}"
# the GPU scripts store ImageNet-100 as .npz; the TPU worker reads memory-mapped .npy (split names train / test)
for split, src in (("train", "in100_train.npz"), ("test", "in100_val.npz")):
    if not os.path.exists(f"{DATA}/in100_{split}_y.npy"):
        assert os.path.exists(f"{DATA}/{src}"), f"{DATA}/{src} missing: run local_b47_in100_vits.py in this folder first (it prepares ImageNet-100)"
        d = np.load(f"{DATA}/{src}"); np.save(f"{DATA}/in100_{split}_x.npy", d["x"]); np.save(f"{DATA}/in100_{split}_y.npy", d["y"])
        print("converted", src, d["x"].shape, flush=True)
base = dict(tau0=0.04, tau1=0.04, warm_ep=0, smin=0.4, tau_s=0.1, data="in100", aug="default", worker=0, epochs=30,
            arch="vitb96", bs=4096, lr_mult=4.0)
B16 = 0.996 ** 16
KIND = {"ema": dict(m=0.9, beta=B16, norm="center"), "ours": dict(m=0.9 ** 16, beta=B16, norm="center"),
        "SK": dict(m=0.9, beta=B16, norm="sk"), "noscale": dict(m=0.9, beta=0.996, norm="center"),
        "fixedm0.8": dict(m=0.8, beta=B16, norm="center"), "fixedm0.5": dict(m=0.5, beta=B16, norm="center")}
ORDER = [("ema", 2), ("ours", 2)]
if os.environ.get("ALTS") == "1":
    ORDER += [(k, s) for s in (1, 2) for k in ("fixedm0.5", "fixedm0.8", "noscale", "SK")]
MICRO = int(os.environ.get("MICRO", "32"))
cfgs = [dict(base, name=f"B49_vitb16x_{k}_s{s}", seed=s, micro=(128 if k == "SK" else MICRO), **KIND[k]) for k, s in ORDER]
def done():
    f = f"{OUT}/results_w0.jsonl"
    return {json.loads(l)["cfg"]["name"] for l in open(f) if l.strip()} if os.path.exists(f) else set()
boot = ("import torch, runpy, sys; torch.set_float32_matmul_precision('high'); "
        "sys.argv = [sys.argv[1]]; runpy.run_path(sys.argv[0], run_name='__main__')")
for c in cfgs:
    if c["name"] in done(): print("ALREADY DONE", c["name"], flush=True); continue
    json.dump([c], open(f"{OUT}/configs_{c['name']}.json", "w"))
    env = {**os.environ, "BACKEND": os.environ.get("BACKEND", "cuda"), "DATA": DATA, "OUT": OUT,
           "CONFIGS": f"{OUT}/configs_{c['name']}.json", "WORKER": "0", "NWORKERS": "1"}
    t1 = time.time(); rc = subprocess.run([sys.executable, "-u", "-c", boot, WORKER], env=env).returncode
    print(f"PROCESS {c['name']} rc {rc} in {time.time() - t1:.0f}s", flush=True)
print("done:", sorted(done()), flush=True)
