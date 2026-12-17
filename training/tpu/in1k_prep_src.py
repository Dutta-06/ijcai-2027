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
    if os.path.exists(f"{DATA}/in1k_test_y.npy"): print("in1k present", flush=True); sys.exit(0)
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
    nproc = max(4, (os.cpu_count() or 8) - 2)
    bad_v = build(f"{DATA}/in1k_test_x.npy", [p for p, _ in va], nproc, "val")
    bad_t = build(f"{DATA}/in1k_train_x.npy", [p for p, _ in tr], nproc, "train")
    assert bad_t + bad_v < 200, (bad_t, bad_v)
    np.save(f"{DATA}/in1k_train_y.npy", yt); np.save(f"{DATA}/in1k_test_y.npy", yv)    # test_y last = completion marker
    print(f"ImageNet-1k prepared: train ({len(tr)}, 3, {RES}, {RES}), val ({len(va)}, 3, {RES}, {RES}); "
          f"bad {bad_t}/{bad_v}; {time.time() - t0:.0f}s", flush=True)
'''
