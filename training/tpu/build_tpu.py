"""Inline tpu_worker.py into tpu_launcher_template.py -> kaggle_tpu_p1.py (one self-contained Kaggle script)."""
w = open("tpu_worker.py").read(); t = open("tpu_launcher_template.py").read()
assert "'''" not in w, "worker must not contain triple single quotes"
assert t.count("r'''__WORKER__'''") == 1
open("kaggle_tpu_p1.py", "w").write(t.replace("r'''__WORKER__'''", "r'''" + w + "'''"))
print("built kaggle_tpu_p1.py", len(open("kaggle_tpu_p1.py").read()), "chars")
