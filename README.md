# Centring must outpace the teacher: collapse in DINO-style self-distillation

Code, run records and research notes for a stability analysis of DINO's anti-collapse mechanisms (centring,
sharpening and the EMA teacher), treated as one feedback loop. The paper itself is kept separately.

**Start here:** `HANDOVER.md` says what was done, what was found and where the paper stands. `TODO.md` lists what is
left; each remaining task has its own `todo/...` branch with instructions (`TASK.md`) and scripts.

## The result in brief

- **The m–β condition.** The centring loop is stable only if the centre is faster than the teacher:

  `x = (1 - m) / (1 - beta)  >  x* = tau_s / tau_t - 1`

  where `m` is the centre momentum and `beta` the teacher momentum. Below the line, training ends in partial or
  dominant prototype collapse. The condition is parameter-free.
- **The temperature condition.** Training leaves the uniform state only if `tau_t < rho * tau_s`, where `rho <= 1` is
  the largest fraction of a readout's variance that survives augmentation. It does not involve the centring, so it
  still applies when centring is replaced by Sinkhorn–Knopp (DINOv2/v3).
- **Batch scaling.** When the teacher momentum is scaled with the batch (`beta -> beta^kappa`), scale the centre
  momentum too (`m -> m^kappa`). Scaling only the teacher fails at 16× and is catastrophic at 24–32× from DINO's
  defaults; the coupled rule stays healthy.
- **A stability checker** (`checker/stability_checker.py`) makes these calls before training. For fast teachers it uses the required ratio
  `X(beta, beta1)` derived from the momentum of the student's optimiser (Lemma 1 of the supplement; `--beta1`, default 0.9),
  which replaces an earlier margin of 1.35 x* that had been calibrated on the runs.

About 540 real-scale runs test these predictions: ten backbones (ResNet-18, MobileNetV3, ConvNeXt-T, Swin-T, MaxViT-T,
an MLP-Mixer and ViT-Tiny to ViT-B), nine datasets (CIFAR-10/100, STL-10, Tiny-ImageNet, ImageNet-100, ImageNet-1k,
PathMNIST, EuroSAT, Food-101), AdamW and LAMB, and scale-ups of 1× to 32× (momenta up to 128×). The lab log
`notes/FINDINGS.md` records every batch with its settings and results, in the order they were run.

| Claim | Outcome |
|---|---|
| m–β condition, no fitted constants | 96% of 148 runs (98% with slow teachers, `1 - beta <= 0.03`) |
| Required ratio for fast teachers, derived from the optimiser's momentum (no fitted constant) | 98% of 148 runs, all 16 fast-teacher runs; 26/28 held out |
| Checker, held out (batches 12–17) | confident verdicts 25/26 correct (centring and Sinkhorn–Knopp runs) |
| Batch scaling, CIFAR-10 32× | teacher-only rule kNN .301 / .301; coupled rule .834 / .836 |
| Batch scaling, ViT-B ImageNet-100 16× | teacher-only rule collapses to 1 prototype (2/2 seeds); coupled rule healthy (2/2) |
| Sinkhorn–Knopp temperature threshold | in (.07, .085] on two seeds; predicted ≈ .0775 |
| Scale-up comparison of six methods, 13 settings | coupled rule healthy in all 30 runs, ahead of the teacher-only rule on 13 of 13 settings, never more than 1.4 points behind the best method |
| Three seeds (seven settings) | standard deviation of the coupled rule at most 1.9 points; up to 8.5 for the teacher-only rule |
| Batch scaling, CIFAR-100 32×, three seeds | teacher-only rule diverges in all three (kNN 7.7%); coupled rule healthy in all three (41.8%) |
| Checker on the cells of that comparison, from the configuration alone | 36 of 36 confident verdicts right; 12 of the 13 cells it flags as at risk collapse |
| Real batch of 16,384 from DINO's base of 1,024, ImageNet-1k (ViT-S/8, 64 px, 20 epochs) | teacher-only rule collapses in both seeds (once onto one prototype for the whole run); coupled rule healthy in both and the most accurate of five methods (kNN 1.9% against 0.5%) |
| Beyond 32× (momenta of a 48× scale-up, CIFAR-10) | coupled rule healthy at 57.1%; a fixed centre momentum of 0.5 collapses to 5 prototypes at 40.4% |

`notes/MASTER_TABLE.md` has every claim, batch and headline number up to batch B17 in one place; later batches are in
`notes/FINDINGS.md`.

## Try the checker

Needs only Python 3.

```bash
python3 checker/stability_checker.py --m 0.9 --beta 0.996 --tau-t 0.04
```

```bash
python3 checker/stability_checker.py --m 0.9 --beta 0.996 --tau-t 0.04 --tau-t-end 0.07 --warmup-epochs 30 --beta-schedule cosine --epochs 100 --batch-scale 32 --scale-rule ema
```

```bash
python3 checker/stability_checker.py --table
```

The second call reports that DINO's recipe scaled 32× with only the teacher rescaled is unstable at onset, and
suggests `m -> m^kappa`.

## Layout

```
checker/            stability_checker.py: the pre-training checker
theory/             numerical checks of the theorems and the toy model (JAX/NumPy)
  lemma_check/      step-by-step numerical and symbolic checks of the fast-teacher lemma
  results/          toy-experiment outputs (E2–E9)
training/gpu/       one self-contained script per batch, as run on Kaggle / Colab GPUs
training/tpu/       TorchTPU worker, launcher and builders (Colab / Kaggle TPU v5e), CPU equivalence tests
training/colab/     single-GPU seed scripts with resume, as run on Colab
training/tests/     LAMB implementation check against timm
analysis/           scripts that turn the logs into every reported number and figure
results/logs/       per-epoch training logs (stdout of every session)
results/records/    per-run result records (JSONL) and the TPU parity summary
results/analysis/   saved outputs of the analysis scripts
notes/              FINDINGS (lab log, chronological), THEORY, MASTER_TABLE
  literature/       literature review and novelty check behind the positioning
```

## Reproduce the numbers

The analysis needs Python 3 and NumPy; the figures need Matplotlib. Run from the repository root:

```bash
python3 -I analysis/validate_checker.py
```

```bash
python3 -I analysis/simple_rules.py
```

```bash
python3 -I analysis/heldout_checker.py
```

```bash
python3 -I analysis/sensitivity.py
```

```bash
python3 -I analysis/make_figs.py /tmp/figs
```

Each script's output matches the copy saved in `results/analysis/` byte for byte.

## Batches, scripts and logs

Training scripts were run as Kaggle or Colab sessions; each one downloads its own data. Labels: **H** healthy,
**P** partial, **D** dominant, **U** uniform (definitions in `notes/FINDINGS.md`).

| Batch | Question | Script | Log / records |
|---|---|---|---|
| R, R2 | real-scale check; sharp test | `training/gpu/kaggle_dino.py`, `kaggle_dino_fu.py` | `kaggle_full_stdout.txt`, `kaggle_followup_stdout.txt` |
| B1–B3 | phase diagram; temperature shift; fast teachers, augmentation | `kaggle_dino_b1.py` – `b3.py` | `kaggle_b1/b2/b3_stdout.txt` |
| B4 | seeds, K, 2× batch scaling, Sinkhorn at low τ, kick test | `kaggle_dino_b4*.py` | `kaggle_b4a/b4b_stdout.txt` |
| B5–B7 | DINO recipe; recovery timing; 8–32× scale-up | `kaggle_dino_b5*.py` – `b7.py` | `kaggle_b5a … b7_stdout.txt` |
| B8 | ImageNet-100, ViT-S | `kaggle_dino_b8*.py` | `kaggle_b8a/b8b_stdout.txt` |
| B9, B12 | DINOv2-style recipe (SK + iBOT + KoLeo), modern ViT-S | `kaggle_dino_b9.py`, `colab_dino_b12*.py` | `kaggle_b9_stdout.txt`, `colab_b12_*` |
| B10 | Sinkhorn–Knopp at fast teachers and 32× | `kaggle_dino_b10.py`, `colab_dino_b10.py` | `colab_b10_*progress.txt` |
| B11 | Gram anchoring (null result, not claimed) | `kaggle_gram_b11.py` | `kaggle_b11_stdout.txt` |
| B13 | seed replicates; CIFAR break point | `colab_dino_b13.py` | `colab_b13_*` |
| TPU-P1 | TPU parity against T4 | `training/tpu/kaggle_tpu_p1.py`, `colab_tpu_setup.py` | `tpu_parity_*` |
| B14, B14b–d | ViT-B at 16×; 1× reference; DINO-default design | `training/tpu/tpu_worker.py` | `b14_progress.txt`, `b14_results.jsonl` |
| B15 | coupled rule seed 1; Sinkhorn at τ .085 | `kaggle_dino_b15.py` | `kaggle_b15_stdout.txt` |
| B16 | 30-epoch ImageNet-100 | `training/tpu/tpu_worker.py` | `b16_*` |
| B17 | AdamW vs LAMB, ViT-S 16× | `kaggle_dino_b17.py` | `kaggle_b17_stdout.txt` |
| B18 | ImageNet-1k, early training (superseded by B23, B32 and B35) | `training/tpu/kaggle_in1k_b18.py` | `kaggle_b18d_stdout.txt` |
| B19 | seeds, 8× and 24×, fixed centre momenta, CIFAR-100 | `kaggle_dino_b19.py` | `kaggle_b19_stdout.txt` |
| B20 | no scaling; Sinkhorn–Knopp on ViT-S | `kaggle_dino_b20.py` | `kaggle_b20_stdout.txt` |
| B21, B22 | sweep at fast teachers; third seeds; Sinkhorn–Knopp at τ .085 for 30 epochs | `kaggle_dino_b21.py`, `b22.py` | `kaggle_b21/b22_stdout.txt` |
| B23, B24 | ImageNet-1k pair; 100-epoch ImageNet-100; ViT-S under DINO's schedules | `training/tpu/tpu_worker_in1k.py` | `colab_b23_*`, `colab_b24_*` |
| B25–B27 | MobileNetV3, MLP-Mixer, ConvNeXt-T, Swin-T, MaxViT-T on five further datasets | `kaggle_dino_b25.py` – `b27.py` | `kaggle_b25/b26/b27_stdout.txt` |
| B28–B31 | the alternatives (no scaling, fixed centre momenta, Sinkhorn–Knopp) on CIFAR-100, ViT-S and ViT-B | `kaggle_dino_b28.py` – `b30.py`, `training/tpu/b31_queue_cell.py` | `kaggle_b28 … b30_stdout.txt`, `colab_b31_*` |
| B32, B35 | ImageNet-1k alternatives and the ViT-B pair | `training/a100/b32*_launch_cell.py`, `training/tpu/kaggle_in1k_b35f.py` | `colab_b32_results.json`, `kaggle_b35f_stdout.txt` |
| B33, B34, B37, B43 | alternatives and seeds 1 and 2 for the five further families | `kaggle_dino_b33*.py`, `b34.py`, `b37*.py`, `b43a/b.py` | `colab_b33_results.json`, `kaggle_b33k … b43b_stdout.txt` |
| B36 | untrained networks under the same evaluation | `kaggle_dino_b36.py` | `kaggle_b36_stdout.txt` |
| B38 | real batches of 4,096 and 8,192 from a base of 256 | `kaggle_dino_b38.py` | `kaggle_b38_stdout.txt` |
| B39–B42 | student's gain late and early in training; optimiser momentum; size of the neglected coupling | `kaggle_dino_b39.py` – `b42.py` | `kaggle_b39 … b42_stdout.txt`, `b40m*` |
| B44 | real batch 1,024 → 16,384 on ImageNet-1k | `training/tpu/kaggle_in1k_b44.py` | `kaggle_b44_stdout.txt` |
| B45 | coupled rule against a fixed centre momentum of 0.5 at the momenta of 48× to 128× | `kaggle_dino_b45.py` | `kaggle_b45_stdout.txt` |
| B46 | further seeds for the CIFAR-10 and CIFAR-100 rows | `kaggle_dino_b46a.py`, `training/colab/colab_b46b_cifar100.py` | `kaggle_b46a_stdout.txt`, `colab_b46b_results.jsonl` |
| B47 | seeds 1 and 2 for the ViT-S ImageNet-100 rows (1 of 20 runs done; branch `todo/in100-vits-seeds`) | `training/colab/colab_b47_in100_vits.py` | `colab_b47_results.jsonl` |
| B48–B50 | remaining seeds on ImageNet-1k and ViT-B ImageNet-100 (not yet run; branches `todo/in1k-seeds`, `todo/in100-vitb-seeds`, `todo/real16k-seeds`) | on those branches | — |

## Scope and known limits

The analysis concerns full collapse (uniform or dominant) and the partial collapse in prototype usage just past the
boundary; it does not explain prototype redundancy at stable settings. The linear results are local; the global
Lyapunov certificate covers the reduced (slow-teacher) centring loop only. Fast teachers (`1 - beta > 0.03`) need a
stricter `x` than the formula. The largest completed settings are ViT-B/8 on ImageNet-1k at 64 px for 5 epochs and ViT-B/12 on ImageNet-100 at 96 px; the
scale-ups start from base batches of 64 to 256, except one short run from DINO's own base of 1,024 to 16,384 (B44). Results that go against a claim are reported with the others in `notes/FINDINGS.md`.

## Licence

No licence has been chosen yet.
