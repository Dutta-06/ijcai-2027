"""Score B40m (CPU mini-experiment: does the optimiser's b1 move the collapse boundary?) against M1-M4 as registered."""
import json, sys
R = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else "b40m.jsonl"):
    r = json.loads(l); c = r["cfg"]; R[(c["ratio"], c["b1"])] = r
xs = sorted({k[0] for k in R}); bs = sorted({k[1] for k in R})
fin = lambda r: r["hist"][-1]
print("prototypes in use at the last epoch (top share, Hind); * = not healthy against the same-b1 reference at x/x* = 3; + = not healthy against the b1 = 0 reference")
ref0 = fin(R[(3.0, 0.0)])["nproto"] if (3.0, 0.0) in R else None
lab = {}
for b in bs:
    ref = fin(R[(3.0, b)])["nproto"] if (3.0, b) in R else None; row = []
    for x in xs:
        if (x, b) not in R: row.append("      -      "); continue
        h = fin(R[(x, b)]); ok = lambda rf: rf is not None and h["top"] < 0.9 and h["Hind"] <= 0.8 and h["nproto"] >= 0.4 * rf
        lab[(x, b)] = (ok(ref), ok(ref0), h["nproto"])
        row.append(f"{h['nproto']:4d}{'' if ok(ref) else '*'}{'' if ok(ref0) else '+'} ({h['top']:.2f},{h['Hind']:.2f})")
    print(f"  b1={b:<5} ref {ref}: " + "   ".join(f"x/x*={x}: {c}" for x, c in zip(xs, row)))
print("\nearly epochs (prototypes at epochs 1, 2, 3, 5, 8, 11, 14):")
for b in bs:
    for x in xs:
        if (x, b) in R: print(f"  b1={b:<5} x/x*={x:<5}", [R[(x, b)]["hist"][e - 1]["nproto"] for e in (1, 2, 3, 5, 8, 11, 14) if e <= len(R[(x, b)]["hist"])], " max top share in epochs 1-5:", max(h["top"] for h in R[(x, b)]["hist"][:5]))
g = lambda x, b: lab.get((x, b), (None, None, None))
print("\nM1 (b1 = 0 healthy at x/x* 1.45 and 2.0):", g(1.45, 0.0)[0], g(2.0, 0.0)[0])
print("M2a (prototypes do not increase with b1 at x/x* 1.15, 1.45, 2.0):", {x: [g(x, b)[2] for b in bs] for x in (1.15, 1.45, 2.0)})
low = {b: min([x for x in xs if g(x, b)[0]], default=None) for b in bs}
print("M2b (lowest healthy x/x* per b1, same-b1 reference):", low, "| against the b1 = 0 reference:", {b: min([x for x in xs if g(x, b)[1]], default=None) for b in bs})
print("M3 (at 1.45: b1 = 0 healthy and b1 = .95 not): same-b1 reference:", g(1.45, 0.0)[0], "and not", g(1.45, 0.95)[0], "| b1 = 0 reference:", g(1.45, 0.0)[1], "and not", g(1.45, 0.95)[1])
