import time, torch, torch.nn as nn, torch.nn.functional as F, copy, sys
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
def net(w, K=4096, hid=1024):
    def blk(i, o, s): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                           nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    return nn.Sequential(blk(3, w, 1), blk(w, 2 * w, 2), blk(2 * w, 4 * w, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(4 * w, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 256), nn.Linear(256, K, bias=False))
for w, px, bs in [(32, 32, 128), (16, 32, 128), (32, 16, 128), (16, 16, 128), (24, 16, 128), (16, 16, 256)]:
    s = net(w); t = copy.deepcopy(s); opt = torch.optim.AdamW(s.parameters(), 1e-3)
    x = torch.randn(2 * bs, 3, px, px)
    for i in range(4):
        if i == 1: t0 = time.time()
        with torch.no_grad(): q = torch.softmax(t(x) / 0.04, 1)
        loss = -(q * F.log_softmax(s(x) / 0.1, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"width {w} px {px} batch {bs}: {(time.time() - t0) / 3:.2f} s/step", flush=True)
