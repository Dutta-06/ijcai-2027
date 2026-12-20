# Centring must outpace the teacher: collapse in DINO-style self-distillation

Code, run records and research notes for a stability analysis of DINO's anti-collapse mechanisms (centring,
sharpening and the EMA teacher), treated as one feedback loop. The paper itself is kept separately.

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

About 290 real-scale runs test these predictions: six backbones (ResNet-18 to ViT-B), four datasets (CIFAR-10/100,
Tiny-ImageNet, ImageNet-100), AdamW and LAMB, batch scale-ups of 1× to 32×. **Every batch was pre-registered**:
predictions and pass rules were written into `notes/FINDINGS.md` before launch, and misses are recorded as misses.

| Claim | Outcome |
|---|---|
| m–β condition, no fitted constants | 96% of 148 runs (98% with slow teachers, `1 - beta <= 0.03`) |
| Required ratio for fast teachers, derived from the optimiser's momentum (no fitted constant) | 98% of 148 runs, all 16 fast-teacher runs; 26/28 held out |
| Checker, held out (batches 12–17) | confident verdicts 25/26 correct (centring and Sinkhorn–Knopp runs) |
| Batch scaling, CIFAR-10 32× | teacher-only rule kNN .301 / .301; coupled rule .834 / .836 |
| Batch scaling, ViT-B ImageNet-100 16× | teacher-only rule collapses to 1 prototype (2/2 seeds); coupled rule healthy (2/2) |
| Sinkhorn–Knopp temperature threshold | in (.07, .085] on two seeds; predicted ≈ .0775 |

`notes/MASTER_TABLE.md` has every claim, batch, headline number and miss in one place.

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
  results/          toy-experiment outputs (E2–E9)
training/gpu/       one self-contained script per batch, as run on Kaggle / Colab GPUs
training/tpu/       TorchTPU worker, launcher and builders (Colab / Kaggle TPU v5e), CPU equivalence tests
training/tests/     LAMB implementation check against timm
analysis/           scripts that turn the logs into every reported number and figure
results/logs/       per-epoch training logs (stdout of every session)
results/records/    per-run result records (JSONL) and the TPU parity summary
results/analysis/   saved outputs of the analysis scripts
notes/              FINDINGS (pre-registrations and results, chronological), THEORY, MASTER_TABLE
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
| B18 | ImageNet-1k, early training (pre-registered, not yet run) | `training/tpu/kaggle_in1k_b18.py` | — |
| B19 | more batch-scaling comparisons (pre-registered, running) | `kaggle_dino_b19.py` | — |
| B20 | no-scaling and ViT-S Sinkhorn–Knopp baselines (pre-registered, queued) | `kaggle_dino_b20.py` | — |

## Scope and known limits

The analysis concerns full collapse (uniform or dominant) and the partial collapse in prototype usage just past the
boundary; it does not explain prototype redundancy at stable settings. The linear results are local; the global
Lyapunov certificate covers the reduced (slow-teacher) centring loop only. Fast teachers (`1 - beta > 0.03`) need a
stricter `x` than the formula. The largest completed setting is ViT-B on ImageNet-100 at 96 px. See
`notes/MASTER_TABLE.md`, section 5, for every miss.

## Licence

No licence has been chosen yet.
