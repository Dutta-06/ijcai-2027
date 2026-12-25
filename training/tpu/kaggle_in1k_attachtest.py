# CPU-only check of the attached-data path of kaggle_in1k_b35f.py: same PREP_SRC, with the ImageNet competition data and the
# output of dino-in1k-prep64 attached as in the TPU session. Finds the arrays, copies them to local disk, verifies, deletes.
import os, sys, json, time, subprocess, shutil
T0 = time.time()
PREP_SRC = r'''
import os, sys, time, glob, csv, numpy as np
from multiprocessing import Pool
DATA = os.environ["DATA"]; RES = int(os.environ.get("IN1K_RES", "64")); PER = int(os.environ.get("IN1K_PER_CLASS", "0"))
LOCAL = os.environ.get("LOCAL_TEST") == "1"
def find_root():
    for pat in ("/kaggle/input/*/ILSVRC", "/kaggle/input/*/*/ILSVRC", "/kaggle/input/*/*/*/ILSVRC"):
        for p in sorted(glob.glob(pat)):
            if os.path.isdir(f"{p}/Data/CLS-LOC/train"): return os.path.dirname(p)
    raise FileNotFoundError("ILSVRC/Data/CLS-LOC/train not found under /kaggle/input")
def load(path):
    """Decode (JPEG DCT draft mode for speed), resize the short side to RES, centre-crop RES x RES (as the ImageNet-100 prep)."""
    from PIL import Image
    im = Image.open(path); im.draft("RGB", (RES, RES)); im = im.convert("RGB"); w, h = im.size; sc = RES / min(w, h)
    im = im.resize((max(RES, round(w * sc)), max(RES, round(h * sc))), Image.BILINEAR); w, h = im.size
    l, t = (w - RES) // 2, (h - RES) // 2
    return np.asarray(im.crop((l, t, l + RES, t + RES)), dtype=np.uint8).transpose(2, 0, 1)
def work(a):
    fn, i0, paths = a
    X = np.load(fn, mmap_mode="r+"); bad = 0
    for k, p in enumerate(paths):
        try: X[i0 + k] = load(p)
        except Exception: X[i0 + k] = 0; bad += 1
    X.flush(); del X
    return len(paths), bad
def build(fn, paths, nproc, tag):
    X = np.lib.format.open_memmap(fn, mode="w+", dtype=np.uint8, shape=(len(paths), 3, RES, RES)); del X
    C = 500; jobs = [(fn, i, paths[i:i + C]) for i in range(0, len(paths), C)]
    done = bad = 0; t0 = time.time(); nxt = 0.05
    with Pool(nproc) as pool:
        for n, b in pool.imap_unordered(work, jobs):
            done += n; bad += b
            if done / len(paths) >= nxt:
                print(f"{tag}: {done}/{len(paths)} in {time.time() - t0:.0f}s ({bad} bad)", flush=True); nxt += 0.05
    return bad
if __name__ == "__main__":
    t0 = time.time()
    if LOCAL and os.environ.get("PREP_SLEEP"): time.sleep(float(os.environ["PREP_SLEEP"]))   # rehearsal only
    if os.path.exists(f"{DATA}/in1k_test_y.npy"): print("in1k present", flush=True); sys.exit(0)
    ATT = os.environ.get("IN1K_ATTACH", "/kaggle/input"); NAMES = ("in1k_train_x.npy", "in1k_test_x.npy", "in1k_train_y.npy", "in1k_test_y.npy")
    hits = []      # shallow, non-recursive: a recursive glob walks the 2M-file competition tree and never returned on the TPU machine (B35e)
    for pat in ("", "*/", "*/*/", "*/*/*/", "*/*/*/*/"):
        hits += glob.glob(f"{ATT}/{pat}in1k_test_y.npy")
    print("attached-data search under", ATT, "->", hits, f"in {time.time() - t0:.1f}s", flush=True)
    for hit in sorted(hits):                                                     # arrays prepared by the CPU-only kernel
        src = os.path.dirname(hit)
        try:
            xs = np.load(f"{src}/in1k_train_x.npy", mmap_mode="r"); xv = np.load(f"{src}/in1k_test_x.npy", mmap_mode="r")
            ys = np.load(f"{src}/in1k_train_y.npy"); yv = np.load(hit); shp = (xs.shape, xv.shape, ys.shape, yv.shape)
            ok = xs.shape[1:] == (3, RES, RES) and xv.shape[1:] == (3, RES, RES) and len(ys) == len(xs) and len(yv) == len(xv) \
                and (LOCAL or PER or (len(xs) == 1281167 and len(xv) == 50000))
            del xs, xv
            if not ok: print("attached data rejected", src, shp, flush=True); continue
            print("attached data found", src, shp, flush=True)
            for f in NAMES:                                        # test_y last = completion marker
                n = os.path.getsize(f"{src}/{f}"); done = 0; nxt = 2e9
                with open(f"{src}/{f}", "rb") as fi, open(f"{DATA}/{f}.part", "wb") as fo:
                    while True:
                        b = fi.read(1 << 26)
                        if not b: break
                        fo.write(b); done += len(b)
                        if done >= nxt: print(f"copy {f}: {done / 1e9:.1f}/{n / 1e9:.1f} GB in {time.time() - t0:.0f}s", flush=True); nxt += 2e9
                assert done == n, (f, done, n); os.replace(f"{DATA}/{f}.part", f"{DATA}/{f}")
            print(f"ImageNet-1k copied from attached data {src}: train {shp[0]}, val {shp[1]}; {time.time() - t0:.0f}s", flush=True); sys.exit(0)
        except Exception as e:
            print("attached data failed, falling back to own preparation:", src, repr(e)[:300], flush=True)
            for f in NAMES:
                for g in (f"{DATA}/{f}", f"{DATA}/{f}.part"):
                    if os.path.exists(g): os.remove(g)
    if LOCAL:   # fake ImageNet-1k for the CPU rehearsal: 2 train / 1 val image per class
        rng = np.random.default_rng(0)
        np.save(f"{DATA}/in1k_train_x.npy", rng.integers(0, 256, (2000, 3, RES, RES), dtype=np.uint8))
        np.save(f"{DATA}/in1k_train_y.npy", rng.permutation(np.repeat(np.arange(1000), 2)).astype(np.int64))
        np.save(f"{DATA}/in1k_test_x.npy", rng.integers(0, 256, (1000, 3, RES, RES), dtype=np.uint8))
        np.save(f"{DATA}/in1k_test_y.npy", np.arange(1000, dtype=np.int64))
        print("ImageNet-1k (FAKE, LOCAL_TEST) prepared", flush=True); sys.exit(0)
    root = find_root(); print("root", root, "cpus", os.cpu_count(), flush=True)
    wnids = [l.split()[0] for l in open(f"{root}/LOC_synset_mapping.txt") if l.strip()]
    assert len(wnids) == 1000, len(wnids); cls = {w: i for i, w in enumerate(wnids)}
    tr = []
    for w in wnids:
        fs = sorted(os.listdir(f"{root}/ILSVRC/Data/CLS-LOC/train/{w}"))
        if PER: fs = fs[:PER]
        tr += [(f"{root}/ILSVRC/Data/CLS-LOC/train/{w}/{f}", cls[w]) for f in fs]
    print(f"listed {len(tr)} train images in {time.time() - t0:.0f}s", flush=True)
    perm = np.random.default_rng(0).permutation(len(tr)); tr = [tr[i] for i in perm]   # stored SHUFFLED (kNN/probe use prefixes)
    va = []
    with open(f"{root}/LOC_val_solution.csv") as f:
        for row in csv.DictReader(f):
            va.append((f"{root}/ILSVRC/Data/CLS-LOC/val/{row['ImageId']}.JPEG", cls[row["PredictionString"].split()[0]]))
    va.sort()
    yv = np.array([y for _, y in va], dtype=np.int64); yt = np.array([y for _, y in tr], dtype=np.int64)
    assert len(va) == 50000 and (np.bincount(yv, minlength=1000) == 50).all(), (len(va), np.bincount(yv).min())
    assert PER or len(tr) == 1281167, len(tr)
    nproc = int(os.environ.get("NPROC", max(4, (os.cpu_count() or 8) - 2)))
    bad_v = build(f"{DATA}/in1k_test_x.npy", [p for p, _ in va], nproc, "val")
    bad_t = build(f"{DATA}/in1k_train_x.npy", [p for p, _ in tr], nproc, "train")
    assert bad_t + bad_v < 200, (bad_t, bad_v)
    np.save(f"{DATA}/in1k_train_y.npy", yt); np.save(f"{DATA}/in1k_test_y.npy", yv)    # test_y last = completion marker
    print(f"ImageNet-1k prepared: train ({len(tr)}, 3, {RES}, {RES}), val ({len(va)}, 3, {RES}, {RES}); "
          f"bad {bad_t}/{bad_v}; {time.time() - t0:.0f}s", flush=True)
'''
print(subprocess.run("nproc; free -g | head -2; df -h /kaggle/tmp /kaggle/working /tmp 2>/dev/null; find /kaggle/input -maxdepth 4 2>/dev/null | head -40", shell=True, capture_output=True, text=True).stdout, flush=True)
D = next(d for d in ("/kaggle/tmp", "/tmp") if os.path.isdir(d) or d == "/tmp") + "/in1k_copy"; os.makedirs(D, exist_ok=True)
free = shutil.disk_usage(D).free / 1e9; print("copy dir", D, "free GB", round(free, 1), flush=True)
open("/tmp/prep_check.py", "w").write(PREP_SRC)
env = {**os.environ, "DATA": D}
if free < 18: env["IN1K_ATTACH_DRY"] = "1"
rc = subprocess.run([sys.executable, "-u", "/tmp/prep_check.py"], env=env, timeout=3 * 3600).returncode if free >= 18 else None
print("prep rc", rc, f"{time.time() - T0:.0f}s", flush=True)
import numpy as np
if rc == 0:
    for f in ("in1k_train_x.npy", "in1k_test_x.npy", "in1k_train_y.npy", "in1k_test_y.npy"):
        a = np.load(f"{D}/{f}", mmap_mode="r"); print("COPIED", f, a.shape, a.dtype, os.path.getsize(f"{D}/{f}"), float(np.asarray(a[:2000], dtype=np.float64).mean()), flush=True)
shutil.rmtree(D, ignore_errors=True)
print("CHECK DONE", f"{time.time() - T0:.0f}s", flush=True)
