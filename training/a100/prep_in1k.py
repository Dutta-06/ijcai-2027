
# ImageNet-1k (Kaggle "imagenet-object-localization-challenge" zip) -> in1k_{train,test}_{x,y}.npy at 64 px, read straight
# from the zip (no extraction). Same image transform as B18 (JPEG draft decode, short side 64 bilinear, centre crop 64),
# train stored SHUFFLED with seed 0, val sorted by image id, labels from LOC_synset_mapping order.
import os, sys, io, csv, time, zipfile, threading, numpy as np
from concurrent.futures import ThreadPoolExecutor
ZIP = os.environ["ZIP"]; DATA = os.environ["DATA"]; RES = 64
def load(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b)); im.draft("RGB", (RES, RES)); im = im.convert("RGB"); w, h = im.size; sc = RES / min(w, h)
    im = im.resize((max(RES, round(w * sc)), max(RES, round(h * sc))), Image.BILINEAR); w, h = im.size
    l, t = (w - RES) // 2, (h - RES) // 2
    return np.asarray(im.crop((l, t, l + RES, t + RES)), dtype=np.uint8).transpose(2, 0, 1)
_Z = {}
def _init(zp, fn):
    _Z["z"] = zipfile.ZipFile(zp); _Z["X"] = np.load(fn, mmap_mode="r+")
def _work(args):
    i0, chunk = args; z = _Z["z"]; X = _Z["X"]; bad = 0
    for k, n in enumerate(chunk):
        try: X[i0 + k] = load(z.read(n))
        except Exception: X[i0 + k] = 0; bad += 1
    return len(chunk), bad
def build(fn, names, tag):
    from multiprocessing import Pool
    X = np.lib.format.open_memmap(fn, mode="w+", dtype=np.uint8, shape=(len(names), 3, RES, RES)); del X
    jobs = [(i, names[i:i + 1000]) for i in range(0, len(names), 1000)]; t0 = time.time(); done = bad = 0; nxt = 0.05
    with Pool(int(os.environ.get("NPROC", "10")), initializer=_init, initargs=(ZIP, fn)) as pool:
        for n, b in pool.imap_unordered(_work, jobs):
            done += n; bad += b
            if done / len(names) >= nxt: print(f"{tag}: {done}/{len(names)} {time.time() - t0:.0f}s bad {bad}", flush=True); nxt += 0.05
    return bad
if __name__ == "__main__":
    t0 = time.time()
    if os.path.exists(f"{DATA}/in1k_test_y.npy"): print("in1k present"); sys.exit(0)
    z = zipfile.ZipFile(ZIP); names = z.namelist(); print("zip entries", len(names), f"{time.time() - t0:.0f}s", flush=True)
    pre = next(n[:n.index("LOC_synset_mapping.txt")] for n in names if n.endswith("LOC_synset_mapping.txt"))
    wnids = [l.split()[0] for l in z.read(pre + "LOC_synset_mapping.txt").decode().splitlines() if l.strip()]
    assert len(wnids) == 1000; cls = {w: i for i, w in enumerate(wnids)}
    trp = pre + "ILSVRC/Data/CLS-LOC/train/"
    tr = sorted((n, cls[n[len(trp):].split("/")[0]]) for n in names if n.startswith(trp) and n.endswith(".JPEG"))
    print("train images", len(tr), flush=True)
    perm = np.random.default_rng(0).permutation(len(tr)); tr = [tr[i] for i in perm]
    rows = list(csv.DictReader(io.StringIO(z.read(pre + "LOC_val_solution.csv").decode())))
    va = sorted((pre + f"ILSVRC/Data/CLS-LOC/val/{r['ImageId']}.JPEG", cls[r["PredictionString"].split()[0]]) for r in rows)
    print("val images", len(va), flush=True); z.close()
    bv = build(f"{DATA}/in1k_test_x.npy.tmp.npy", [n for n, _ in va], "val")
    bt = build(f"{DATA}/in1k_train_x.npy.tmp.npy", [n for n, _ in tr], "train")
    np.save(f"{DATA}/in1k_train_y.npy", np.array([c for _, c in tr], dtype=np.int64))
    os.rename(f"{DATA}/in1k_train_x.npy.tmp.npy", f"{DATA}/in1k_train_x.npy"); os.rename(f"{DATA}/in1k_test_x.npy.tmp.npy", f"{DATA}/in1k_test_x.npy")
    np.save(f"{DATA}/in1k_test_y.npy", np.array([c for _, c in va], dtype=np.int64))   # written last: the job queue waits for it
    print(f"ImageNet-1k prepared: train {len(tr)} (bad {bt}), val {len(va)} (bad {bv}) in {time.time() - t0:.0f}s", flush=True)
