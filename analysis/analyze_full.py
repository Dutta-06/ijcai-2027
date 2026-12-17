"""Score the real-scale Kaggle run against the pre-registered predictions.
usage: python3 -I analyze_full.py RESULTS_JSONL [PIXEL_RHO_JSON]"""
import json, sys, math

TAU_S = 0.1
R = {}
for line in open(sys.argv[1]):
    r = json.loads(line); R[r["cfg"]["name"]] = r
pix = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}


def label(r):
    f = r.get("final") or {}
    if r.get("diverged"): return "NaN"
    if f.get("Hind", 0) > 0.8: return "U"          # uniform collapse
    if f.get("Hmean", 1) < 0.12: return "D"        # dominant collapse
    if f.get("Hmean", 1) < 0.6: return "P"         # partial prototype collapse
    return "ok"


def row(n):
    r = R[n]; f = r.get("final") or {}
    g = r.get("gamma")
    return (f"{n:<22}{label(r):>4}{r['knn']:7.3f}{f.get('Hind', math.nan):6.2f}{f.get('Hmean', math.nan):7.2f}"
            f"{f.get('nproto', -1):7d}{f.get('top', math.nan):6.2f}"
            f"{r['rho_init_backbone']:8.3f}{r['rho_init_z']:7.3f}{r['rho_end_backbone']:8.3f}{r['rho_end_z']:7.3f}"
            f"{(g if g is not None else math.nan):7.2f}")


hdr = f"{'name':<22}{'lab':>4}{'knn':>7}{'Hind':>6}{'Hmean':>7}{'nproto':>7}{'top':>6}{'rho0_bb':>8}{'rho0_z':>7}{'rhoE_bb':>8}{'rhoE_z':>7}{'gamma':>7}"
print(f"{len(R)} runs finished; pixel rho: {pix}\n")
print(hdr)
for n in sorted(R): print(row(n))

base = "RB_b0.996_m0.9"   # tau=0.04, smin=0.4, beta=0.996, m=0.9 -- shared base of all three blocks

# ---------- RA: constant-tau threshold vs rho*tau_s ----------
print("\n=== RA: constant tau_t, uniform-collapse threshold ===")
for s in ("0.4", "0.14"):
    runs = []
    for n, r in R.items():
        c = r["cfg"]
        if (n.startswith("RA_s" + s + "_") or (s == "0.4" and n == base)) and c["warm_ep"] == 0:
            runs.append((c["tau1"], label(r), r))
    runs.sort(key=lambda x: x[0])
    if not runs: continue
    print(f" smin={s}: " + "  ".join(f"{t}:{l}" for t, l, _ in runs))
    ok = [t for t, l, _ in runs if l == "ok"]; bad = [t for t, l, _ in runs if l == "U"]
    lo, hi = (max(ok) if ok else None), (min([t for t in bad if not ok or t > max(ok)]) if bad else None)
    r0 = runs[0][2]
    pred = dict(pixel=pix.get(s, pix.get(float(s), math.nan)) if isinstance(pix, dict) else math.nan,
                init_z=r0["rho_init_z"], init_bb=r0["rho_init_backbone"], end_z=r0["rho_end_z"], end_bb=r0["rho_end_backbone"])
    print(f"   observed threshold in ({lo}, {hi}]")
    print("   predicted rho*tau_s: " + ", ".join(f"{k}={v * TAU_S:.4f}" for k, v in pred.items() if isinstance(v, float)))

# ---------- RW: warm-up ceiling ----------
print("\n=== RW: warm-up 0.04 -> tau over 6 ep; prediction survive iff tau < rho_trained*tau_s ===")
if base in R:
    ceil_z, ceil_bb = R[base]["rho_end_z"] * TAU_S, R[base]["rho_end_backbone"] * TAU_S
    print(f"   ceiling from base run: z {ceil_z:.4f}, backbone {ceil_bb:.4f}")
    for n in sorted(x for x in R if x.startswith("RW_")):
        t = R[n]["cfg"]["tau1"]; l = label(R[n])
        pz = "survive" if t < ceil_z else "collapse"
        print(f"   {n}: tau={t} -> {l:<3} predicted(z)={pz}  {'OK' if (l == 'ok') == (pz == 'survive') else 'MISS'}")

# ---------- RB: centering boundary m* = 1-(1-beta)(gamma-1) ----------
print("\n=== RB: centering boundary m* = 1 - (1-beta)(gamma-1) ===")
for b in ("0.99", "0.996"):
    ns = sorted((x for x in R if x.startswith(f"RB_b{b}_")), key=lambda x: R[x]["cfg"]["m"])
    if not ns: continue
    healthy = [R[x]["gamma"] for x in ns if label(R[x]) == "ok" and R[x].get("gamma")]
    g = healthy[0] if healthy else None
    mstar = 1 - (1 - float(b)) * (g - 1) if g else None
    print(f" beta={b}: gamma(lowest-m healthy run)={g}  ->  m*={mstar}")
    for x in ns:
        m = R[x]["cfg"]["m"]; l = label(R[x])
        if mstar is None: print(f"   m={m}: {l}"); continue
        p = "ok" if m < mstar else "fail"
        print(f"   m={m:<6} -> {l:<3} gamma={R[x].get('gamma')}  predicted={p}  {'OK' if (l == 'ok') == (p == 'ok') else 'MISS'}")
