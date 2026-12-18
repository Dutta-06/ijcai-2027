# B32 on a Colab A100: the four ImageNet-1k alternatives (pre-registered in FINDINGS B31/B32). Run once on a fresh A100
# runtime AFTER the user's notebook cell has saved their Kaggle token to /root/.kaggle/access_token (needed for the
# ImageNet-1k download). Same worker, data and settings as B23 (tpu_worker_in1k.py md5 36004ed6 on CUDA, bf16).
import os, json, time, subprocess, hashlib, urllib.request
A = "/content/b32"
for d in ("data", "runs", "zip"): os.makedirs(f"{A}/{d}", exist_ok=True)
RAW = "https://raw.githubusercontent.com/Dutta-06/ijcai-2027/main/training"
for url, dst, h in ((f"{RAW}/tpu/tpu_worker_in1k.py", f"{A}/worker.py", "36004ed6"),
                    (f"{RAW}/a100/prep_in1k.py", f"{A}/prep_in1k.py", "324e1e8c")):
    b = urllib.request.urlopen(url, timeout=30).read(); assert hashlib.md5(b).hexdigest()[:8] == h, (dst, hashlib.md5(b).hexdigest())
    open(dst, "wb").write(b)
assert os.path.exists("/root/.kaggle/access_token"), "run the Kaggle-token cell first"
open(f"{A}/data.sh", "w").write('''#!/bin/bash
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"
cd /tmp; echo "$(date -u +%T) download start"
kaggle competitions download -c imagenet-object-localization-challenge -p /content/b32/zip -q > /content/b32/kaggle_dl.out 2>&1 || exit 1
echo "$(date -u +%T) download done"
Z=$(ls /content/b32/zip/*.zip | head -1)
cd /tmp && ZIP="$Z" DATA=/content/b32/data NPROC=10 python3 -u /content/b32/prep_in1k.py > /content/b32/prep_in1k.log 2>&1
echo "$(date -u +%T) prep rc=$?"
''')
os.chmod(f"{A}/data.sh", 0o700)
jobs = r'''
import os, json, time, subprocess
A = "/content/b32"; DATA = f"{A}/data"
def V(name, m, beta, norm="center"):
    return dict(name=name, tau0=0.04, tau1=0.04, warm_ep=0, m=round(m, 8), beta=round(beta, 8), smin=0.4, epochs=5, seed=0,
                norm=norm, tau_s=0.1, arch="vits64", data="in1k", aug="default", bs=4096, micro=512, lr_mult=4.0, worker=0)
B16 = 0.996 ** 16
JOBS = [V("B32_in1k_vits16x_noscale", 0.9, 0.996), V("B32_in1k_vits16x_SK", 0.9, B16, "sk"),
        V("B32_in1k_vits16x_fixedm0.8", 0.8, B16), V("B32_in1k_vits16x_fixedm0.5", 0.5, B16)]
def log(*a):
    with open(f"{A}/jobs.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")
log("start", [c["name"] for c in JOBS])
while not os.path.exists(f"{DATA}/in1k_test_y.npy"): time.sleep(30)
for cfg in JOBS:
    if os.path.exists(f"{A}/STOP"): log("STOP"); break
    P = f"{A}/runs/{cfg['name']}"; os.makedirs(P, exist_ok=True); json.dump([cfg], open(f"{P}/configs.json", "w"))
    env = {**os.environ, "BACKEND": "cuda", "AUTOCAST": "bf16", "DATA": DATA, "OUT": P, "CONFIGS": f"{P}/configs.json", "WORKER": "0",
           "NWORKERS": "1", "SYNC_EVERY": "0", "KNN_N": "50000", "LIN_SUB": "50000"}
    log("run", cfg["name"]); t0 = time.time()
    with open(f"{P}/w0.log", "w") as f: rc = subprocess.run(["python3", "-u", f"{A}/worker.py"], env=env, stdout=f, stderr=subprocess.STDOUT, cwd="/tmp").returncode
    log("end", cfg["name"], "rc", rc, f"{time.time() - t0:.0f}s")
log("done")
'''
open(f"{A}/b32_jobs.py", "w").write(jobs)
subprocess.Popen(f"nohup {A}/data.sh > {A}/data.log 2>&1 &", shell=True, cwd="/tmp")
subprocess.Popen(f"nohup python3 -u {A}/b32_jobs.py > {A}/b32_jobs.out 2>&1 &", shell=True, cwd="/tmp")
time.sleep(20); print(time.strftime("%H:%M:%S UTC", time.gmtime()), open(f"{A}/data.log").read()[-300:], open(f"{A}/jobs.log").read()[-300:])
