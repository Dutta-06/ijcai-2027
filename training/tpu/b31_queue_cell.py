# Run on the Colab v5e-1 after the setup bundle is uploaded to /content/setup.b64 (3 chunks, md5 156d3132...).
import json, os, subprocess, base64, gzip, hashlib
assert hashlib.md5(open("/content/setup.b64", "rb").read()).hexdigest() == "156d3132e3865434069d1e253d406cdf"
src = gzip.decompress(base64.b64decode(open("/content/setup.b64").read()))
assert hashlib.md5(src).hexdigest() == "538867204994d80778ea14b5be55cd6d"
open("/content/colab_tpu_setup.py", "wb").write(src)
os.makedirs("/content/b31", exist_ok=True); os.makedirs("/content/tpu_work", exist_ok=True); os.makedirs("/content/tmp", exist_ok=True)
base = dict(tau0=0.04, tau1=0.04, warm_ep=0, smin=0.4, tau_s=0.1, data="in100", aug="default", micro=128, worker=0, epochs=30,
            arch="vitb96", bs=4096, lr_mult=4.0, seed=0)
B16 = 0.996 ** 16
cfgs = [dict(base, name="B31_vitb16x_SK", m=0.9, beta=B16, norm="sk"),
        dict(base, name="B31_vitb16x_noscale", m=0.9, beta=0.996, norm="center"),
        dict(base, name="B31_vitb16x_fixedm0.8", m=0.8, beta=B16, norm="center"),
        dict(base, name="B31_vitb16x_fixedm0.5", m=0.5, beta=B16, norm="center")]
json.dump(cfgs, open("/content/b31/configs.json", "w"))
open("/content/b31/run_queue.sh", "w").write("""#!/bin/bash
until grep -q "SETUP DONE" /content/setup.log 2>/dev/null; do sleep 20; done
cp /content/tpu_work/tpu_out/worker.py /content/b31/worker.py
cd /content/b31 && exec env BACKEND=tpu PREC=medium TPU_MODE=defer TORCH_TPU_DEFER_AND_FUSE=1 SYNC_EVERY=1 SYNC_MICRO=1 \\
  DATA=/content/tmp/data OUT=/content/b31 CONFIGS=/content/b31/configs.json /content/tmp/venv/bin/python -u worker.py > /content/b31/b31.log 2>&1
""")
os.chmod("/content/b31/run_queue.sh", 0o755)
p = subprocess.Popen("cd /content && WORK=/content/tpu_work TMPD=/content/tmp NCHIP=1 exec python3 -u colab_tpu_setup.py > /content/setup.log 2>&1", shell=True)
q = subprocess.Popen("nohup /content/b31/run_queue.sh > /dev/null 2>&1 &", shell=True)
print("setup pid", p.pid)
for c in cfgs: print(c["name"], round(c["m"], 6), round(c["beta"], 8), c["norm"], c["arch"], c["bs"], c["lr_mult"])
