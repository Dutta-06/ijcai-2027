import sys, re, torch, copy
sys.path.insert(0, sys.argv[2])
from timm.optim.lamb import Lamb as TimmLamb
src = open(sys.argv[1]).read()
code = src[src.index("class Lamb(torch.optim.Optimizer):"):src.index("def run(cfg):")]
ns = {"torch": torch}; exec(code, ns); Lamb = ns["Lamb"]
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.LayerNorm(64), torch.nn.Linear(64, 10))
a, b = copy.deepcopy(net), copy.deepcopy(net)
def groups(m): return [{"params": [p for p in m.parameters() if p.ndim > 1], "weight_decay": 0.04},
                       {"params": [p for p in m.parameters() if p.ndim <= 1], "weight_decay": 0.0}]
oa = Lamb(groups(a), lr=2e-3)
ob = TimmLamb(groups(b), lr=2e-3, betas=(0.9, 0.999), eps=1e-6, max_grad_norm=None, trust_clip=False, always_adapt=False)
for it in range(50):
    x = torch.randn(16, 32); y = torch.randint(0, 10, (16,))
    for m, o in ((a, oa), (b, ob)):
        o.zero_grad(); torch.nn.functional.cross_entropy(m(x), y).backward(); o.step()
d = max((pa - pb).abs().max().item() for pa, pb in zip(a.parameters(), b.parameters()))
print("max |ours - timm| after 50 steps:", d)
