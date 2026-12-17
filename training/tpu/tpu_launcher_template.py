# Kaggle TPU v5e-8 session for the DINO feedback-loop study (pre-registered in FINDINGS as TPU-P1):
#  1. installs TorchTPU (isolated venv), probes it, and finds how to run one independent process per chip;
#  2. benchmarks strict vs deferred ("defer-and-fuse") eager mode at medium/high matmul precision, for ViT-S and ViT-B;
#  3. runs the GPU-parity test: ImageNet-100 ViT-S/12 tau_t .04 at x = 2.5 and 0.75, seeds 0/1, at medium and high precision,
#     one run per chip, and scores it against the GPU (T4) results with the pre-registered rule.
# Everything lands in /kaggle/working/tpu_out (logs, probe/pin/bench json, results_w*.jsonl, summary.json).
import os, sys, json, subprocess, time, glob, shutil, signal, traceback
T0 = time.time()
LOCAL = os.environ.get("LOCAL_TEST") == "1"           # CPU rehearsal of the whole session flow
WORK = os.environ.get("WORK", "/kaggle/working"); TMPD = os.environ.get("TMPD", "/kaggle/tmp")
OUT = f"{WORK}/tpu_out"; DATA = f"{TMPD}/data"
BUDGET_S = float(os.environ.get("BUDGET_S", 7.5 * 3600))
NCHIP = int(os.environ.get("NCHIP", "8"))
BENCH_STEPS = int(os.environ.get("BENCH_STEPS", "40"))
STALL_S = float(os.environ.get("STALL_S", 2400))   # watchdog: kill a phase whose logs stop growing
for d_ in (OUT, DATA, f"{OUT}/bench", f"{OUT}/parity", f"{OUT}/pin"): os.makedirs(d_, exist_ok=True)
LOGF = open(f"{OUT}/launcher.log", "a")
def log(*a):
    s = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()
def sh(cmd, timeout=None, env=None):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        o = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return -9, o, "TIMEOUT"
def save(name, obj): json.dump(obj, open(f"{OUT}/{name}", "w"), indent=1, default=str)
def left(): return BUDGET_S - (time.time() - T0)

WORKER_SRC = r'''__WORKER__'''

PIN_SRC = r'''
import os, json, time, glob
_ref = os.environ.get("RANK_ENV_FILE")
if _ref:
    _rk = os.environ.get("WORKER", os.environ.get("LOCAL_RANK", "0"))
    os.environ.update({k: str(v) for k, v in json.load(open(_ref)).get(_rk, {}).items()})
BACKEND = os.environ.get("BACKEND", "tpu")
import torch
r = {"w": os.environ.get("WORKER", os.environ.get("LOCAL_RANK", "?")),
     "env": {k: v for k, v in os.environ.items() if k.startswith(("TPU_", "TORCH_TPU", "CLOUD_TPU", "ALLOW_MULTIPLE", "LOCAL_RANK", "WORLD_SIZE"))}}
t = time.time()
try:
    if os.environ.get("DIST_INIT") == "1":
        import torch.distributed as dist; dist.init_process_group("tpu_dist" if BACKEND == "tpu" else "gloo")
    if BACKEND == "tpu":
        n = torch.accelerator.device_count(); r["n"] = n
        d = torch.device("tpu", int(r["w"]) if (n > 1 and os.environ.get("PIN_BY_INDEX") == "1") else 0); sync = torch.accelerator.synchronize
    elif BACKEND == "xla":
        import torch_xla.core.xla_model as xm; d = xm.xla_device(); sync = xm.mark_step; r["n"] = -1
    else:
        d = torch.device("cpu"); sync = lambda: None; r["n"] = 1
    N = 4096 if BACKEND != "cpu" else 256
    x = torch.randn(N, N, device=d); y = x @ x; sync()
    pdir = os.environ.get("PIN_DIR"); pn = int(os.environ.get("PIN_N", "1"))
    if pdir:
        open(f"{pdir}/ready_{r['w']}", "w").close(); tw = time.time()
        while len(glob.glob(f"{pdir}/ready_*")) < pn and time.time() - tw < 180: time.sleep(0.2)
    it = 0; t1 = time.time()
    while time.time() - t1 < 6:
        for _ in range(10): y = (y @ x) * (N ** -0.5)   # variance-preserving: no underflow to denormals
        sync(); it += 10
    r["tflops"] = round(2 * N ** 3 * it / (time.time() - t1) / 1e12, 2); r["ok"] = True
except Exception as e:
    import traceback; r["ok"] = False; r["err"] = traceback.format_exc()[-1500:]
r["t"] = round(time.time() - t, 1)
print("PIN " + json.dumps(r), flush=True)
'''

PROBE_SRC = r'''
import os, sys, time, json, math
BACKEND = os.environ.get("BACKEND", "tpu")
import torch, torch.nn as nn, torch.nn.functional as F
res = dict(torch=torch.__version__, python=sys.version.split()[0])
if BACKEND == "tpu":
    dev = torch.device("tpu"); sync = torch.accelerator.synchronize
    res["n"] = torch.accelerator.device_count()
    try:
        p = torch.tpu.get_device_properties(0)
        res["props"] = {k: str(getattr(p, k, None)) for k in ("name", "version", "hbm_bytes_per_chip", "devices_per_chip", "topology", "bf16_flops_per_chip")}
    except Exception as e: res["props_err"] = repr(e)[:300]
    try: import torch_tpu; res["torch_tpu"] = getattr(torch_tpu, "__version__", "?")
    except Exception as e: res["torch_tpu"] = repr(e)[:200]
elif BACKEND == "xla":
    import torch_xla.core.xla_model as xm; dev = xm.xla_device(); sync = xm.mark_step
else:
    dev = torch.device("cpu"); sync = lambda: None
def T(name, fn):
    t0 = time.time()
    try: v = fn(); sync(); res[name] = ["ok", round(time.time() - t0, 3), v]
    except Exception as e: res[name] = ["ERR", round(time.time() - t0, 3), repr(e)[:300]]
    print(name, res[name], flush=True)
N = 4096 if BACKEND != "cpu" else 256
def tflops(prec):
    old = torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision(prec)
    try:
        x = torch.randn(N, N, device=dev); y = x @ x; sync()
        it = 0; t1 = time.time()
        while time.time() - t1 < 3:
            for _ in range(10): y = (y @ x) * (N ** -0.5)   # variance-preserving: no underflow to denormals
            sync(); it += 10
        return round(2 * N ** 3 * it / (time.time() - t1) / 1e12, 2)
    finally: torch.set_float32_matmul_precision(old)
for p_ in ("medium", "high", "highest"): T(f"tflops_{p_}", lambda p_=p_: tflops(p_))
def relerr(prec=None, ctx=False):
    old = torch.get_float32_matmul_precision()
    if prec: torch.set_float32_matmul_precision(prec)
    try:
        g = torch.Generator().manual_seed(0); a = torch.randn(256, 384, generator=g); b = torch.randn(384, 256, generator=g)
        ref = a.double() @ b.double()
        if ctx:
            with torch.tpu.precision("highest"): got = (a.to(dev) @ b.to(dev)).cpu().double()
        else: got = (a.to(dev) @ b.to(dev)).cpu().double()
        return float((got - ref).abs().max() / ref.abs().max())
    finally: torch.set_float32_matmul_precision(old)
for p_ in ("medium", "high", "highest"): T(f"relerr_{p_}", lambda p_=p_: relerr(p_))
if BACKEND == "tpu": T("relerr_ctx_highest_under_medium", lambda: relerr("medium", ctx=True))
x8 = torch.randint(0, 256, (4, 3, 8, 8), dtype=torch.uint8)
T("uint8_h2d_float", lambda: float((x8.to(dev).float() / 255).sum().cpu()))
T("rand_default_gen", lambda: float(torch.rand(4, device=dev).sum().cpu()))
T("rand_custom_gen", lambda: float(torch.rand(4, device=dev, generator=torch.Generator(device=dev).manual_seed(0)).sum().cpu()))
T("grid_sample", lambda: float(F.grid_sample(torch.rand(2, 3, 8, 8, device=dev), torch.rand(2, 8, 8, 2, device=dev) * 2 - 1, align_corners=False).sum().cpu()))
T("foreach_mul_tensor", lambda: float(torch._foreach_mul([torch.ones(3, device=dev)], torch.tensor(2.0, device=dev))[0].sum().cpu()))
T("foreach_div_tensor", lambda: float(torch._foreach_div([torch.ones(3, device=dev)], torch.tensor(2.0, device=dev))[0].sum().cpu()))
T("foreach_lerp", lambda: float(torch._foreach_lerp([torch.ones(3, device=dev)], [torch.zeros(3, device=dev)], 0.5)[0].sum().cpu()))
T("pow_scalar_tensor", lambda: float((0.9 ** torch.tensor(3.0, device=dev)).cpu()))
T("int32_onehot", lambda: float((torch.arange(5, device=dev, dtype=torch.int32) == torch.tensor([[2]], device=dev, dtype=torch.int32)).float().sum().cpu()))
def mha(train=True):
    m = nn.MultiheadAttention(64, 4, batch_first=True).to(dev)
    if not train: m.eval()
    x = torch.randn(2, 10, 64, device=dev, requires_grad=train)
    with torch.set_grad_enabled(train):
        y, _ = m(x, x, x, need_weights=False)
        if train: y.sum().backward(); return float(x.grad.abs().sum().cpu())
        return float(y.sum().cpu())
T("mha_fwd_bwd", mha); T("mha_eval_fastpath", lambda: mha(False))
T("float64", lambda: float(torch.randn(4, device=dev, dtype=torch.float64).sum().cpu()))
T("bincount", lambda: int(torch.bincount(torch.tensor([1, 2, 2], device=dev), minlength=5).max().cpu()))
T("unique", lambda: int(torch.tensor([1, 2, 2], device=dev).unique().numel()))
T("logsumexp", lambda: float(torch.logsumexp(torch.randn(4, 5, device=dev), 1).sum().cpu()))
def clip():
    m = nn.Linear(8, 8).to(dev); m(torch.randn(4, 8, device=dev)).sum().backward()
    return float(torch.nn.utils.clip_grad_norm_(m.parameters(), 0.1).cpu())
T("clip_grad_norm", clip)
def ac():
    a = torch.randn(64, 64, device=dev); b = torch.randn(64, 64, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16): y = a @ b
    return str(y.dtype)
T("autocast_bf16_matmul_dtype", ac)
def comp():
    m = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 8)).to(dev)
    cm = torch.compile(m, backend={"tpu": "tpu", "xla": "openxla"}.get(BACKEND, "eager"), dynamic=False)
    x = torch.randn(16, 64, device=dev); y = cm(x); y.sum().backward()
    return float((y - m(x)).abs().max().detach().cpu())
T("compile_fwd_bwd", comp)
print("PROBE " + json.dumps(res), flush=True)
'''

PREP_SRC = r'''
import os, sys, time, io, urllib.request, numpy as np
from multiprocessing import Pool
DATA = os.environ["DATA"]; TMPD = os.environ["TMPD"]; LOCAL = os.environ.get("LOCAL_TEST") == "1"
def shard(args):
    """Download one HF parquet shard, decode, resize the short side to 96, centre-crop 96x96 (same as the GPU batches)."""
    import pandas as pd
    from PIL import Image
    path, tmp = args
    for attempt in range(5):
        try: urllib.request.urlretrieve(f"https://huggingface.co/datasets/clane9/imagenet-100/resolve/main/{path}", tmp); break
        except Exception:
            if attempt == 4: raise
            time.sleep(10 * (attempt + 1))
    df = pd.read_parquet(tmp); os.remove(tmp)
    xs = []
    for b in df["image"]:
        im = Image.open(io.BytesIO(b["bytes"])).convert("RGB"); w, h = im.size; sc = 96 / min(w, h)
        im = im.resize((max(96, round(w * sc)), max(96, round(h * sc))), Image.BILINEAR); w, h = im.size
        l, t = (w - 96) // 2, (h - 96) // 2; xs.append(np.asarray(im.crop((l, t, l + 96, t + 96)), dtype=np.uint8).transpose(2, 0, 1))
    return np.stack(xs), df["label"].values.astype(np.int64)
if __name__ == "__main__":
    t0 = time.time()
    if os.path.exists(f"{DATA}/in100_test_y.npy"): print("in100 present", flush=True); sys.exit(0)
    if LOCAL:
        rng = np.random.default_rng(0)
        x = rng.integers(0, 256, (1024, 3, 96, 96), dtype=np.uint8); y = rng.integers(0, 100, 1024)
        xv = rng.integers(0, 256, (500, 3, 96, 96), dtype=np.uint8); yv = np.repeat(np.arange(100), 5)
    else:
        tr = [f"data/train-{i:05d}-of-00017.parquet" for i in range(17)]
        with Pool(min(17, max(2, (os.cpu_count() or 4) // 4))) as pool:
            parts = pool.map(shard, [(p, f"{TMPD}/in100_{i}.parquet") for i, p in enumerate(tr)])
            xv, yv = pool.map(shard, [("data/validation-00000-of-00001.parquet", f"{TMPD}/in100_val.parquet")])[0]
        x = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]); del parts
        assert x.shape == (126689, 3, 96, 96) and len(np.unique(y)) == 100, (x.shape, len(np.unique(y)))
        assert xv.shape == (5000, 3, 96, 96) and (np.bincount(yv, minlength=100) == 50).all(), (xv.shape, np.bincount(yv))
    np.save(f"{DATA}/in100_train_x.npy", x); np.save(f"{DATA}/in100_train_y.npy", y)
    np.save(f"{DATA}/in100_test_x.npy", xv); np.save(f"{DATA}/in100_test_y.npy", yv)
    print(f"ImageNet-100 prepared: train {x.shape}, val {xv.shape} in {time.time() - t0:.0f}s", flush=True)
'''

CHECK_SRC = r'''
import json, torch
a = torch.accelerator.current_accelerator() if hasattr(torch, "accelerator") else None
print(json.dumps(dict(torch=torch.__version__, acc=str(a), n=torch.accelerator.device_count() if a is not None else 0)))
'''

for n_, s_ in (("worker.py", WORKER_SRC), ("pin.py", PIN_SRC), ("probe.py", PROBE_SRC), ("prep.py", PREP_SRC), ("check.py", CHECK_SRC)):
    open(f"{OUT}/{n_}", "w").write(s_)

# ---------------------------------------------------------------- configs (same definitions as the GPU batches)
def G(name, tau1, m, beta, epochs, seed=0, norm="center", tau_s=0.1, arch="vits96", data="in100", smin=0.4, aug="default", **kw):
    return dict(name=name, tau0=kw.pop("tau0", tau1), tau1=tau1, warm_ep=kw.pop("warm_ep", 0), m=round(m, 8), beta=beta, smin=smin,
                epochs=epochs, seed=seed, norm=norm, tau_s=tau_s, arch=arch, data=data, aug=aug, **kw)
def X(b, x): return 1 - (1 - b) * x
def I(name, tau, x, seed=0, arch="vits96"):
    return G(name, tau, X(0.996, x), 0.996, 10, seed=seed, arch=arch, data="in100", micro=128)
# GPU (Kaggle/Colab T4, fp16 autocast) reference results for the parity cells (B8 seed 0, B13 seed 1)
REF = {"x2.5_s0": dict(nproto=479, label="H", knn=0.064, lin=0.139), "x2.5_s1": dict(nproto=467, label="H", knn=0.064, lin=0.135),
       "x0.75_s0": dict(nproto=16, label="P", knn=0.045, lin=None), "x0.75_s1": dict(nproto=5, label="P", knn=0.037, lin=0.094)}
THR = 92   # tau .04 healthy cut-off used for B8/B13 (0.4 x reference nproto)

# ---------------------------------------------------------------- process helpers
PROCS = []
def launch(script, env, logf):
    p = subprocess.Popen([PY, script], env=env, stdout=open(logf, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    PROCS.append(p); return p
def launch_cmd(cmd, env, logf):
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=open(logf, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    PROCS.append(p); return p
def kill(p):
    try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        try: p.kill()
        except Exception: pass
def wait_all(procs, timeout, logdir=None, stall=None):
    """Wait for procs; kill them at the timeout, or when no log file in logdir has grown for `stall` seconds (hung workers)."""
    t = time.time()
    while any(p.poll() is None for p in procs) and time.time() - t < timeout:
        time.sleep(5)
        if all(p.poll() is not None for p in procs): break
        if logdir and stall:
            mt = max([os.path.getmtime(f) for f in glob.glob(f"{logdir}/*.log")] or [t])
            if time.time() - max(mt, t) > stall:
                log(f"WATCHDOG: no log progress in {logdir} for {stall}s -> killing"); break
    for p in procs:
        if p.poll() is None: kill(p)
    time.sleep(2)
    return [p.poll() for p in procs]
def clean_tpu():
    for p in PROCS:
        if p.poll() is None: kill(p)
    if not LOCAL: sh("rm -f /tmp/libtpu_lockfile", timeout=30)
def tagged(files, tag):
    out = []
    for f in files:
        for l in open(f, errors="replace"):
            if l.startswith(tag + " "):
                try: out.append(json.loads(l[len(tag) + 1:]))
                except Exception: pass
    return out

STATE = dict(phase="start")
def finish(note=""):
    clean_tpu()
    STATE["note"] = note; STATE["elapsed_s"] = round(time.time() - T0); save("state.json", STATE)
    for f in sorted(glob.glob(f"{OUT}/parity/*/*.log")) + sorted(glob.glob(f"{OUT}/bench/r*/*.log")):
        txt = open(f, errors="replace").read()
        if "FAILED" in txt or "Traceback" in txt:
            log(f"---- tail of {f}\n" + txt[-3000:])
    log("SESSION END", note)

try:
    # ------------------------------------------------------------ 0. environment
    STATE["phase"] = "env"
    log("python", sys.version.split()[0], "cpus", os.cpu_count(), "LOCAL" if LOCAL else "")
    for c in ("free -g | head -2", f"df -h {WORK} {TMPD} 2>/dev/null | tail -2", "ls /dev | grep -i -E 'accel|vfio' | head -12",
              f"{sys.executable} -m pip list 2>/dev/null | grep -i -E '^(torch|torchvision|jax|jaxlib|libtpu|libtpu-nightly|torch.xla|torch.tpu|numpy|pandas|pyarrow|pillow) '"):
        log("$", c, "\n" + sh(c, timeout=120)[1])
    # ------------------------------------------------------------ 1. ImageNet-100 in the background (CPU + network only)
    prep = subprocess.Popen([sys.executable, f"{OUT}/prep.py"], env={**os.environ, "DATA": DATA, "TMPD": TMPD},
                            stdout=open(f"{OUT}/prep.log", "w"), stderr=subprocess.STDOUT)
    # ------------------------------------------------------------ 2. TorchTPU in an isolated venv (system Python untouched)
    STATE["phase"] = "install"
    PY = sys.executable; BACKEND = None; info = None
    def install_and_check(py, cmd):
        rc, o, e = sh(cmd, timeout=1800); log("install rc", rc, "\n" + (o[-1500:] + "\n" + e[-3000:]))
        rc, o, e = sh(f"{py} {OUT}/check.py", timeout=900); log("check rc", rc, o[-600:], e[-3000:])
        try: return json.loads(o.strip().splitlines()[-1]) if rc == 0 else None
        except Exception: return None
    if LOCAL:
        BACKEND = "cpu"
    else:
        vpy = f"{TMPD}/venv/bin/python"
        rc, o, e = sh(f"{sys.executable} -m pip install -q uv", timeout=600); log("pip uv rc", rc, e[-500:])
        pyspec = sys.executable if sys.version_info >= (3, 11) else "3.12"
        rc, o, e = sh(f"{sys.executable} -m uv venv {TMPD}/venv --python {pyspec} --seed", timeout=900); log("uv venv rc", rc, o[-300:], e[-1500:])
        if not os.path.exists(vpy):
            rc, o, e = sh(f"{sys.executable} -m venv {TMPD}/venv", timeout=600); log("venv rc", rc, e[-800:])
        if os.path.exists(vpy):
            info = install_and_check(vpy, f"{sys.executable} -m uv pip install --python {vpy} --index-strategy unsafe-best-match "
                                          f"torch_tpu numpy --extra-index-url https://download.pytorch.org/whl/cpu")
            if not (info and "tpu" in info.get("acc", "")):
                info = install_and_check(vpy, f"{vpy} -m pip install torch_tpu numpy --extra-index-url https://download.pytorch.org/whl/cpu")
            if info and "tpu" in info.get("acc", ""): BACKEND = "tpu"; PY = vpy
            log("venv packages:\n" + sh(f"{sys.executable} -m uv pip list --python {vpy} 2>/dev/null | grep -i -E 'torch|libtpu|jax|numpy'", timeout=120)[1])
        if BACKEND is None:
            rc, o, e = sh(f"{sys.executable} -c \"import torch, torch_xla; print(torch.__version__, torch_xla.__version__)\"", timeout=600)
            log("torch_xla fallback check rc", rc, o, e[-1500:])
            if rc == 0: BACKEND = "xla"; PY = sys.executable
    STATE.update(backend=BACKEND, py=PY, install=info); save("state.json", STATE)
    log("BACKEND", BACKEND, "PY", PY, info)
    if BACKEND is None:
        finish("no TPU backend could be installed"); sys.exit(0)
    # ------------------------------------------------------------ 3. single-process probe
    STATE["phase"] = "probe"
    rc, o, e = sh(f"BACKEND={BACKEND} PJRT_DEVICE=TPU {PY} {OUT}/probe.py", timeout=1500)
    open(f"{OUT}/probe.log", "w").write(o + "\n" + e)
    probe = next((json.loads(l[6:]) for l in o.splitlines() if l.startswith("PROBE ")), {"rc": rc, "err": e[-3000:]})
    save("probe.json", probe); log("PROBE", json.dumps(probe)[:3000])
    t_single = (probe.get("tflops_medium") or [None, None, None])[2]
    single_ok = isinstance(t_single, (int, float))
    clean_tpu()
    # ------------------------------------------------------------ 4. one process per chip: which mechanism works?
    STATE["phase"] = "pin"
    def pin_env(recipe, i):
        b = {"TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1", "TPU_PROCESS_BOUNDS": "1,1,1", "TPU_PROCESS_PORT": str(8476 + i),
             "TPU_PROCESS_ADDRESSES": f"localhost:{8476 + i}", "CLOUD_TPU_TASK_ID": "0", "ALLOW_MULTIPLE_LIBTPU_LOAD": "1"}
        if recipe == "visible_devices": return {"TPU_VISIBLE_DEVICES": str(i)}
        if recipe == "visible_devices_bounds": return {"TPU_VISIBLE_DEVICES": str(i), **b}
        if recipe == "visible_chips_bounds": return {"TPU_VISIBLE_CHIPS": str(i), **b}
        return {}
    TPU_DIST_ENV = {}
    if BACKEND == "tpu":
        rc, o, e = sh(f"{PY} -m torch.tpu.distributed", timeout=300); log("torch.tpu.distributed env rc", rc, o[-1500:], e[-800:])
        for l in o.splitlines():
            l = l.strip()
            if l.startswith("export "): l = l[7:]
            if "=" in l and not l.startswith("#"):
                k, v = l.split("=", 1); TPU_DIST_ENV[k.strip()] = v.strip().strip("'\"")
    BASE = {**os.environ, "BACKEND": BACKEND, "PJRT_DEVICE": "TPU", "DATA": DATA}
    BASE.pop("TORCH_TPU_DEFER_AND_FUSE", None)
    def pin_test(recipe, n, dist_init=False, timeout=420):
        clean_tpu()
        tr = recipe == "torchrun"
        pdir = f"{OUT}/pin/{recipe}{'_di' if dist_init else ''}_{n}"; shutil.rmtree(pdir, ignore_errors=True); os.makedirs(pdir)
        base = {**BASE, "PIN_DIR": pdir, "PIN_N": str(n), "NWORKERS": str(n)}
        if dist_init: base["DIST_INIT"] = "1"
        if tr:
            procs = [launch_cmd(f"{PY} -m torch.distributed.run --nproc_per_node={n} --master_port={29500 + n + (7 if dist_init else 0)} {OUT}/pin.py",
                                {**base, **TPU_DIST_ENV}, f"{pdir}/torchrun.txt")]
        else:
            procs = [launch(f"{OUT}/pin.py", {**base, **pin_env(recipe, i), "WORKER": str(i)}, f"{pdir}/w{i}.txt") for i in range(n)]
        rc = wait_all(procs, timeout)
        recs = tagged(glob.glob(f"{pdir}/*.txt"), "PIN")
        good = [r for r in recs if r.get("ok")]; tf = [r["tflops"] for r in good]
        res = dict(recipe=recipe, dist_init=dist_init, n=n, rc=rc, ok=len(good), tflops=tf, single=t_single)
        res["distinct"] = bool(len(good) == n and (not single_ok or min(tf) >= 0.5 * t_single))
        if len(good) < n: res["tail"] = {os.path.basename(f): open(f, errors="replace").read()[-1200:] for f in glob.glob(f"{pdir}/*.txt")}
        log("PIN TEST", json.dumps(res)[:2500]); return res
    PIN = None; pin_log = []
    if BACKEND == "cpu":
        r_ = pin_test("cpu", NCHIP); pin_log.append(r_); PIN = ("cpu", False) if r_["ok"] == NCHIP else None
    elif NCHIP == 1:
        pin_log.append({"note": "single chip: no pinning needed, runs are sequential"})
    else:
        for recipe in ("visible_devices", "visible_devices_bounds", "visible_chips_bounds"):
            r2 = pin_test(recipe, 2, timeout=300); pin_log.append(r2)
            if r2["distinct"]:
                r8 = pin_test(recipe, NCHIP); pin_log.append(r8)
                if r8["distinct"]: PIN = (recipe, False); break
        if PIN is None and BACKEND == "tpu" and TPU_DIST_ENV:
            for di in (False, True):
                r8 = pin_test("torchrun", NCHIP, dist_init=di); pin_log.append(r8)
                if r8["distinct"]: PIN = ("torchrun", di); break
    if os.environ.get("FORCE_NOPIN") == "1": PIN = None          # rehearsal of the single-chip path
    STATE["pin"] = PIN; save("pin.json", pin_log); save("state.json", STATE); log("PIN CHOSEN", PIN)
    clean_tpu()
    # ------------------------------------------------------------ 5. data
    STATE["phase"] = "data"
    t_ = time.time()
    while prep.poll() is None and time.time() - t_ < 3600: time.sleep(10)
    log("prep rc", prep.returncode, "\n" + open(f"{OUT}/prep.log", errors="replace").read()[-1500:])
    if not os.path.exists(f"{DATA}/in100_test_y.npy"): finish("ImageNet-100 preparation failed"); sys.exit(0)

    def mode_env(mode):
        if mode == "defer": return {"TPU_MODE": "defer", "TORCH_TPU_DEFER_AND_FUSE": "1", "SYNC_EVERY": "1"}
        if mode == "strict": return {"TPU_MODE": "strict", "SYNC_EVERY": "10"}       # defer-and-fuse variable left unset
        if mode == "compile": return {"TPU_MODE": "compile", "COMPILE": "1", "SYNC_EVERY": "10"}
        if mode == "compile_defer": return {"TPU_MODE": "compile_defer", "COMPILE": "1", "TORCH_TPU_DEFER_AND_FUSE": "1", "SYNC_EVERY": "1"}
        if mode == "lazy": return {"TPU_MODE": "lazy", "SYNC_EVERY": "1"}
        return {"TPU_MODE": mode, "SYNC_EVERY": "0"}
    MODES = ["strict", "defer", "compile", "compile_defer"] if BACKEND == "tpu" else (["lazy"] if BACKEND == "xla" else ["eager", "compile"])
    ARMS = {"medium": {"PREC": "medium"}, "bf16": {"PREC": "medium", "AUTOCAST": "bf16"}, "high": {"PREC": "high"}}
    def run_phase(phase, cfgs, per_worker_env, timeout, extra=None):
        """Run cfgs (each with a 'worker' index) on one process per chip (or sequentially on one chip if pinning failed)."""
        clean_tpu()
        pdir = f"{OUT}/{phase}"; os.makedirs(pdir, exist_ok=True); cpath = f"{pdir}/configs.json"
        workers = sorted({c["worker"] for c in cfgs})
        if PIN is None:   # one chip, one process, configs in order; arm/mode of the first config's worker
            cfgs = [dict(c, worker=0) for c in cfgs]; json.dump(cfgs, open(cpath, "w"))
            env = {**BASE, **per_worker_env(workers[0]), **(extra or {}), "OUT": pdir, "CONFIGS": cpath, "NWORKERS": "1", "WORKER": "0"}
            return wait_all([launch(f"{OUT}/worker.py", env, f"{pdir}/w0.log")], timeout, pdir, STALL_S)
        json.dump(cfgs, open(cpath, "w"))
        nw = max(workers) + 1
        common = {**BASE, **(extra or {}), "OUT": pdir, "CONFIGS": cpath, "NWORKERS": str(nw)}
        if PIN[0] == "torchrun":
            rmap = {str(w): per_worker_env(w) for w in range(nw)}
            json.dump(rmap, open(f"{pdir}/rank_env.json", "w"))
            env = {**common, **TPU_DIST_ENV, "RANK_ENV_FILE": f"{pdir}/rank_env.json", **({"DIST_INIT": "1"} if PIN[1] else {})}
            env.pop("WORKER", None)
            return wait_all([launch_cmd(f"{PY} -m torch.distributed.run --nproc_per_node={nw} --master_port=29599 {OUT}/worker.py",
                                        env, f"{pdir}/torchrun.log")], timeout, pdir, STALL_S)
        procs = [launch(f"{OUT}/worker.py", {**common, **pin_env(PIN[0], w), **per_worker_env(w), "WORKER": str(w)}, f"{pdir}/w{w}.log")
                 for w in range(nw)]
        return wait_all(procs, timeout, pdir, STALL_S)
    # ------------------------------------------------------------ 6. benchmark: precision arm x execution mode (ViT-S)
    STATE["phase"] = "bench"
    def bench_round(name, combos):
        """combos: (arch, arm, mode) tuples, one process per chip, in rounds; returns the BENCH records."""
        nslot = NCHIP if PIN is not None else 1; out = []
        for k in range(0, len(combos), nslot):
            rd = combos[k:k + nslot]; rname = f"bench/{name}{k // nslot}"
            cfgs = [dict(I(f"BENCH_{a}_{arm}_{m}", .04, 2.5, 0, arch=a), worker=j, arm=arm, mode=m) for j, (a, arm, m) in enumerate(rd)]
            envs = {j: {**ARMS[arm], **mode_env(m)} for j, (a, arm, m) in enumerate(rd)}
            rc = run_phase(rname, cfgs, lambda w, envs=envs: envs.get(w, {}), timeout=min(2400, max(600, left() - 3600)),
                           extra={"BENCH": str(BENCH_STEPS)})
            got = tagged(glob.glob(f"{OUT}/{rname}/*.log"), "BENCH"); out += got
            log("BENCH", rname, "rc", rc, json.dumps(got)[:3000])
            if left() < 3 * 3600: log("bench: session time short, skipping further rounds"); break
        return out
    combos = [("vits96", arm, m) for arm in ("medium", "bf16") for m in MODES]
    if PIN is None: combos = [c for c in combos if c[2] in ("defer", "compile", "lazy", "eager")]
    bench = bench_round("s", combos); save("bench.json", bench)
    best = {}
    for arm in ("medium", "bf16"):
        cand = [b for b in bench if b.get("arch") == "vits96" and b.get("arm") == arm]
        if cand: best[arm] = min(cand, key=lambda b: b["step_ms"])["mode"]
    if "medium" in best: best["high"] = best["medium"]     # same code path as medium, only the matmul precision differs
    STATE["best_mode"] = best; save("state.json", STATE); log("BEST MODE per arm (ViT-S)", best)
    if not best: finish("no benchmark run succeeded"); sys.exit(0)
    # ------------------------------------------------------------ 7. parity runs (round a: medium + bf16; round b: high, only if neither passes)
    STATE["phase"] = "parity"
    cells = [(2.5, 0), (2.5, 1), (0.75, 0), (0.75, 1)]
    def parity_round(tag, arms):
        par = []
        for ai, arm in enumerate(arms):
            for ci, (xx, sd) in enumerate(cells):
                par.append(dict(I(f"TPU_{arm}_I_PD_x{xx}_s{sd}", .04, xx, sd), worker=4 * ai + ci, arm=arm, cell=f"x{xx}_s{sd}"))
        if LOCAL: par = [dict(c, worker=j) for j, c in enumerate([next(c for c in par if c["arm"] == a) for a in arms][:NCHIP])]
        penv = {c["worker"]: {**ARMS[c["arm"]], **mode_env(best[c["arm"]])} for c in par}
        STATE.setdefault("parity_cfgs", []).extend(c["name"] for c in par); save("state.json", STATE)
        log("PARITY", tag, "launch", [(c["name"], c["worker"], penv[c["worker"]]) for c in par])
        # one process per chip; without pinning (single chip), one sequential process per arm (precision/mode are per process)
        groups = [par] if PIN is not None else [[c for c in par if c["arm"] == a] for a in arms]
        for gi, grp in enumerate(g for g in groups if g):
            rc = run_phase(f"parity/{tag}{gi}", grp, lambda w: penv.get(w, {}), timeout=max(600, left() - 900),
                           extra={"EPOCHS": os.environ["PARITY_EPOCHS"]} if os.environ.get("PARITY_EPOCHS") else None)
            log("PARITY", tag, gi, "rc", rc)
        R = []
        for f in glob.glob(f"{OUT}/parity/{tag}*/results_w*.jsonl"): R += [json.loads(l) for l in open(f) if l.strip()]
        return R
    def label(fi):
        if fi is None: return None
        if fi["top"] >= 0.9: return "D"
        if fi["Hind"] > 0.8: return "U"
        return "H" if fi["nproto"] >= THR else "P"
    def score(R):
        rows = []
        for r in sorted(R, key=lambda r: r["cfg"]["name"]):
            c = r["cfg"]; fi = r.get("final"); ref = REF[c["cell"]]
            lab = label(fi); okq = True
            if ref["label"] == "H": okq = fi is not None and 284 <= fi["nproto"] <= 662 and r["knn"] >= 0.050
            ep_s = [round(h["ep_train_s"]) for h in r["hist"]]
            rows.append(dict(name=c["name"], arm=c["arm"], cell=c["cell"], label=lab, ref_label=ref["label"], nproto=fi and fi["nproto"],
                             ref_nproto=ref["nproto"], top=fi and round(fi["top"], 3), Hind=fi and round(fi["Hind"], 3), knn=r["knn"],
                             ref_knn=ref["knn"], lin=r.get("lin"), ref_lin=ref["lin"], loss=fi and round(fi["loss"], 3), gamma=r.get("gamma"),
                             ep_train_s=ep_s, run_s=round(r["hist"][-1]["sec"]) if r["hist"] else None,
                             pass_label=lab == ref["label"], pass_quant=okq))
        verdict = {}
        for arm in sorted({x["arm"] for x in rows}):
            rp = [x for x in rows if x["arm"] == arm]; eps = sorted(e for x in rp for e in x["ep_train_s"][1:]) or [float("inf")]
            verdict[arm] = dict(n=len(rp), passed=len(rp) == 4 and all(x["pass_label"] and x["pass_quant"] for x in rp),
                                median_epoch_s=eps[len(eps) // 2])
        return rows, verdict
    arms_a = [a for a in ("medium", "bf16") if a in best]
    if len(arms_a) < 2 and "high" in best: arms_a.append("high")      # spare chips: run the fallback arm right away
    R = parity_round("a", arms_a); rows, verdict = score(R)
    passing = [a for a, v in verdict.items() if v["passed"]]
    run_max = max([x["run_s"] or 0 for x in rows] or [3600])
    if not passing and "high" in best and "high" not in arms_a and not LOCAL:
        if left() > 1.5 * run_max + 1200:
            R += parity_round("b", ["high"]); rows, verdict = score(R); passing = [a for a, v in verdict.items() if v["passed"]]
        else: log("no time left for the high-precision fallback round")
    decision = min(passing, key=lambda a: verdict[a]["median_epoch_s"]) if passing else "none"
    summary = dict(rows=rows, verdict=verdict, decision=decision, best_mode=best, pin=PIN, backend=BACKEND, probe_torch=probe.get("torch"),
                   bench=bench, elapsed_s=round(time.time() - T0))
    save("summary.json", summary)
    log(f"{'name':<30}{'label':>6}{'ref':>5}{'nproto':>7}{'ref':>5}{'top':>6}{'Hind':>6}{'knn':>7}{'ref':>6}{'lin':>7}{'loss':>7}{'run_s':>7}")
    for x in rows:
        log(f"{x['name']:<30}{str(x['label']):>6}{x['ref_label']:>5}{str(x['nproto']):>7}{x['ref_nproto']:>5}{str(x['top']):>6}{str(x['Hind']):>6}"
            f"{x['knn']:7.3f}{x['ref_knn']:6.3f}{(x['lin'] or float('nan')):7.3f}{str(x['loss']):>7}{str(x['run_s']):>7}")
    log("VERDICT", json.dumps(verdict), "DECISION", decision)
    # ------------------------------------------------------------ 9. ViT-B timing for planning B14 (informational, if time allows)
    STATE["phase"] = "bench_vitb"
    if left() > 2700 and not LOCAL:
        bench_b = bench_round("b", [("vitb96", arm, best[arm]) for arm in ("medium", "bf16") if arm in best])
        bench += bench_b; summary["bench"] = bench; save("bench.json", bench); save("summary.json", summary)
    finish("ok")
except SystemExit:
    raise
except Exception:
    log("LAUNCHER ERROR\n" + traceback.format_exc())
    finish("launcher error")
