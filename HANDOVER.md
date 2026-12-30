# Handover: what was done, what was found, what is left

Status on 29 December 2026, 18:40 UTC. Nothing is running: the last Colab runtime was disconnected after the first run of
batch B47 was saved. This file is the short version; `notes/FINDINGS.md` is the full lab log, in the order
things happened. The paper and its supplement are kept outside this repository.

## 1. The project in one paragraph

DINO avoids collapse with three parts: a centre (a running mean of the teacher's outputs, momentum `m`), a sharper
teacher temperature, and an EMA teacher (momentum `beta`). We treat the three as one feedback loop and ask when it is
stable. The answer is a condition with no fitted constants, a fix for large-batch training that follows from it, and
a checker that reads a configuration and says before training whether it will collapse.

## 2. What was done

1. **Theory.** Linearised DINO's last layer around the uniform state and split it into a part that differs between
   images and a part shared by all images. This gave
   - the temperature condition `tau_t < rho * tau_s` for leaving uniform collapse (Theorem 1),
   - the speed condition `x = (1 - m) / (1 - beta) > x* = tau_s / tau_t - 1` against dominant collapse (Theorem 2),
   - a Lyapunov result for the reduced, slow-teacher loop (Theorem 3),
   - a stricter required ratio `X(beta, beta1, r)` for fast teachers, derived from the optimiser's momentum (Lemma 1).
   Numerical and symbolic checks are in `theory/`.
2. **The fix.** The standard EMA scaling rule raises the teacher momentum to the power `k` when the batch grows `k`
   times (`beta -> beta^k`). That lowers `x`. Scaling the centre the same way (`m -> m^k`) keeps `x` high.
3. **The checker.** `checker/stability_checker.py` gives a verdict (stable, near, at risk, unstable) from the
   configuration alone.
4. **Experiments.** 539 training runs in about fifty batches (R, R2, B1 to B47) on Kaggle GPUs (T4 x2), Kaggle and Colab TPUs
   (v5e) and Colab GPUs (T4, L4, A100): ten backbones, nine datasets, AdamW and LAMB, scale-ups from 1x to 32x,
   momenta up to 128x, and one real batch of 16,384 on ImageNet-1k. Every script is in `training/`, every log in
   `results/logs/`.
5. **The paper.** An IJCAI-27 main-track submission, "Stability and Centre-Momentum Scaling in DINO
   Self-Distillation": 7 pages of content plus references, with a 14-page supplement. Current versions are
   `main_v117` and `supplement_v53`.
6. **Simulated reviews.** 28 rounds with a fresh reviewer each time, used to find wording problems and unanswered
   objections. The overall score stayed at 5 or 6 out of 10 in every round, whatever changed, so the number is treated
   as noise and only the objections are used (section 5).

## 3. Findings so far

### The boundary

| Claim | Result |
|---|---|
| `x > x*`, no fitted constants | right on 96% of 148 boundary runs (98% with slow teachers) |
| Required ratio `X` for fast teachers | right on 98% of the 148 runs and on 26 of 28 held-out runs |
| Sinkhorn-Knopp temperature threshold | found in (.07, .085] on two seeds; predicted about .0775 |
| Checker on the cells of Table 1 | 36 of 36 confident verdicts right; 12 of the 13 cells flagged at risk collapse |

### Scaling up (Table 1 of the paper)

Nearest-neighbour accuracy in percent after a `k`-fold scale-up. D dominant, P partial, U uniform, inf diverged;
no mark means healthy. Rows marked 3 have three seeds for every method and show means.

| Row | k | Standard | No scaling | Fixed .5 | Fixed .8 | SK | Ours | Seeds |
|---|---|---|---|---|---|---|---|---|
| ResNet-18, CIFAR-10 | 32x | 28.8 inf | 49.3 U | 83.0 | 30.7 inf | 83.5 | 83.5 | 3 |
| ResNet-18, CIFAR-100 | 32x | 7.7 inf | 15.1 U | 39.7 | 6.4 inf | 43.2 | 41.8 | 3 |
| ViT-B/12, ImageNet-100 | 16x | 1.7 D | 3.8 | 4.1 | 3.2 | 4.5 | 4.5 | 1 to 2 |
| ViT-S/12, ImageNet-100, AdamW | 16x | 2.2 P | 3.8 | 5.2 | 4.6 | 4.7 | 5.2 | 1 to 3 |
| ViT-S/12, ImageNet-100, LAMB | 16x | 2.6 P | 5.4 | 6.6 | 6.2 | 7.4 | 6.4 | 1 to 2 |
| ViT-S/8, ImageNet-1k (5 epochs, 64 px) | 16x | 1.9 P | 1.9 | 2.4 | 2.5 | 1.7 | 3.0 | 1 |
| ViT-B/8, ImageNet-1k (5 epochs, 64 px) | 16x | 0.3 D | - | - | - | - | 2.0 | 1 to 2 |
| ViT-S/8, ImageNet-1k, real batch 16,384 | 16x | 0.5 D | 1.0 | 1.4 | - | 1.6 | 1.9 | 1 to 2 |
| MobileNetV3, PathMNIST | 16x | 58.1 U | 61.6 U | 78.1 | 74.8 | 75.5 | 77.4 | 3 |
| MLP-Mixer, EuroSAT | 16x | 71.0 P | 71.7 U | 81.7 | 80.7 | 76.7 U | 82.5 | 3 |
| ConvNeXt-T, STL-10 | 16x | 42.1 P | 39.5 U | 51.1 | 49.2 | 48.6 | 49.7 | 3 |
| Swin-T, Tiny-ImageNet | 16x | 4.0 P | 4.1 U | 6.5 | 6.3 | 6.5 | 6.4 | 3 |
| MaxViT-T, Food-101 | 16x | 4.5 | 5.3 U | 6.5 | 5.0 | 7.9 | 6.6 | 3 |

What the table shows:

- **Our rule is healthy in every one of its 30 runs** and more accurate than the standard rule on all 13 rows, by 1.1
  to 55 points.
- **It is never far from the best method.** It has the best mean rank, is best or within a point of the best on 8 of
  the 11 complete rows, and is at most 1.4 points behind.
- **The alternatives each fail somewhere.** The standard rule is not healthy on 10 of 11 rows, no scaling on 7, a
  fixed centre momentum of 0.8 on 2, SK on 1. A fixed centre momentum of 0.5 is healthy on every row and trails by up
  to 3.5 points.
- **Outcomes repeat across seeds.** On the seven three-seed rows our rule's standard deviation is at most 1.9 points,
  against up to 7.2 for a fixed 0.8 and 8.5 for the standard rule.

### Beyond Table 1

- **Real batch of 16,384 from DINO's own base of 1,024** (ImageNet-1k, ViT-S/8, 64 px, 20 epochs, batch B44): the
  standard rule collapses in both seeds, once onto a single prototype for the whole run. Ours is healthy in both and
  the most accurate of five methods.
- **Beyond 32x** (momenta of 48x to 128x, CIFAR-10, batch B45): a fixed centre momentum of 0.5 collapses at 48x (5
  prototypes, 40.4%) where ours stays healthy (57.1%). So choosing a safe fixed value already needs the condition.
- **Prior work.** Busbridge et al. (the standard EMA rule) kept DINO's centre momentum fixed, scaled DINO only to 4x
  with a gradual batch increase, and called collapse above a batch of 1,024 an open problem. At 4x their setting is
  well inside our condition.

### Limits that are known and stated

- Accuracies on the ImageNet rows are low because the runs are short and at 64 or 96 pixels. At 16,384 ours reaches
  1.9% against 7.8% at the base batch, so healthy does not mean the base accuracy is recovered.
- A fixed centre momentum of 0.5 and SK are close to our rule on most rows.
- 60 of the 66 failures among the boundary runs end in partial collapse, which starts as the analysis predicts and
  then settles outside its linear range. The paper names this as future work.
- The 16x failure is flagged by Lemma 1 as at risk, not by Theorem 2, which says stable at 1.07 `x*`.

## 4. State of the paper

- `main_v117`: 9 pages, the Conclusion ends on page 7, abstract 199 words, builds with no errors. Page 7 has no spare
  lines, so any added words need an equal cut and a rebuild.
- `supplement_v53`: 14 pages. Appendix C has the checker on Table 1, Appendix D the list of experiments, Appendix E
  all results, per-seed numbers and standard deviations.
- Not yet in the paper: a Use of AI statement (the author adds it), a final anonymity pass, and a check of four
  references written from memory. See the branch `todo/paper-polish`.

## 5. What reviewers keep objecting to

In order of how often it came up, with what answers it:

1. **Only one real large-batch run, short and at low resolution.** Answered partly by B44. More seeds: branch
   `todo/real16k-seeds`. A full-resolution, 100-epoch run is beyond the compute available.
2. **No standard deviations on every row.** Seven of 13 rows have three seeds. The rest: branches
   `todo/in100-vits-seeds`, `todo/in100-vitb-seeds`, `todo/in1k-seeds`.
3. **The rule does not clearly beat a fixed 0.5 or SK.** Answered by B45 and by the framing: one rule that is never
   more than 1.4 points behind, where every alternative fails somewhere.
4. **The healthy label depends on a reference run.** The supplement scores two other labels, one of which ignores `x`.
5. **Most failures are partial, the theory is about dominant collapse.** Now stated as future work.

## 6. What is left

Seed runs on six rows of Table 1 and two scales of the beyond-32x test, and a checklist for the paper. `TODO.md` lists
them with where each runs (the local RTX 4060 now, Kaggle GPU and TPU from 2 January 2027) and a schedule. Each task
has its own `todo/...` branch with a `TASK.md` and its scripts.

## 7. Where things are

```
checker/        the stability checker
theory/         numerical and symbolic checks of the theorems
training/gpu/   Kaggle and Colab GPU scripts, one per batch
training/tpu/   TPU worker, launchers and builders
training/colab/ single-GPU seed scripts with resume
analysis/       scripts that turn logs into the reported numbers (table1_checker.py, b43_three_seed.py, apply_*.py)
results/logs/   the stdout of every session and the Colab result files
notes/          FINDINGS.md (lab log), THEORY.md, MASTER_TABLE.md (claims up to batch B17)
```

Not in the repository: the paper and supplement, and the small helper scripts that launched Kaggle sessions (they
hold an account name).

## 8. Practical notes for whoever runs the rest

- **Kaggle quotas** are weekly: 45 GPU hours (43.7 used, reset 2 January 2027 00:00 UTC) and 20 TPU hours (9.4 used).
  At most two GPU sessions run at once. A session lasts at most 9 hours.
- **Kaggle TPU sessions can wait a long time in the queue.** B44 waited 47 hours. Launch and check back.
- **A Kaggle log is readable only after the session ends.** Download it and put it in `results/logs/`.
- **Colab is no longer available** for this project. The Colab scripts remain in `training/colab/` because the
  local and Kaggle scripts were built from them.
- **Colab runtimes disconnect.** The Colab scripts skip runs already in `results.jsonl`, and copy it to Google Drive
  after each run if Drive is mounted. Mount Drive, or copy the file out after every run.
- **Labels.** A run is healthy if its largest prototype share is below 0.9, its mean normalised entropy is at most
  0.8, and it uses at least the row's cut-off of prototypes (0.4 times the row's reference run). Cut-offs are given in
  each `TASK.md`.
- **Report what a result shows.** Earlier batches in the lab log carry predictions written before the run. That
  practice was dropped on 27 December 2026; results are now reported as they are.
