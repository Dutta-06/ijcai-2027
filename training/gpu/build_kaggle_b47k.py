"""Build the Kaggle 2xT4 sessions for the ViT-S ImageNet-100 runs that are not planned for the local 8 GB GPU: all SK runs (SK normalises
within each micro-batch of 128, which needs the T4's 16 GB) and the AdamW centring alternatives. From colab_b47_in100_vits.py, which ran
on Colab; changes: the run list, the two GPUs used in turn, and an 8-hour session guard. Same run names as on Colab and locally."""
def rep(s, a, c, n=1):
    assert s.count(a) == n, (s.count(a), a[:80]); return s.replace(a, c)
SESS = {"a": [("SK", "lamb", 1), ("SK", "adamw", 1), ("SK", "lamb", 2), ("SK", "adamw", 2)],
        "b": [("fixedm0.5", "adamw", 1), ("fixedm0.8", "adamw", 1), ("noscale", "adamw", 1), ("fixedm0.5", "adamw", 2)],
        "c": [("fixedm0.8", "adamw", 2), ("noscale", "adamw", 2)]}
src = open("colab_b47_in100_vits.py").read()
for k, runs in SESS.items():
    s = rep(src, 'OUT = "/kaggle/working"\nSMOKE', 'OUT = os.environ.get("OUT", "/kaggle/working")\nSMOKE')
    s = rep(s, 'SESSION_BUDGET = float(os.environ.get("BUDGET_H", "23")) * 3600', 'SESSION_BUDGET = float(os.environ.get("BUDGET_H", "8")) * 3600')
    i = s.index("configs = [VS('ema', 'lamb', 1), VS('ours', 'lamb', 1)"); j = s.index('if os.environ.get("START"): configs')
    lst = ", ".join(f"dict(VS('{a}', '{o}', {sd}), gpu={n % 2})" for n, (a, o, sd) in enumerate(runs))
    s = s[:i] + f"configs = [{lst}]   # two runs per T4, one after the other\n" + s[j:]
    names = [f"B47_vits16x_{a}_{o}_s{sd}" for a, o, sd in runs]
    s = (f"# KAGGLE 2xT4, session {k} of 3: ViT-S/12 ImageNet-100 seeds (batch B47): {', '.join(names)}.\n"
         "#  Built by build_kaggle_b47k.py from colab_b47_in100_vits.py. Internet on, GPU T4 x2, Save & Run All. About 3.4 h per run.\n") + s
    open(f"kaggle_dino_b47k{k}.py", "w").write(s); print(k, names)
