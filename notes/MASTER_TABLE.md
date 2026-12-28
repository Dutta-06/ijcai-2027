# Master table: DINO centring / sharpening as a feedback loop (status 2026-12-14)

> This table covers batches R to B17. Later batches (B18 onwards) are recorded in `FINDINGS.md`.

Source of truth: `FINDINGS_v0.md` (every batch pre-registered before launch unless marked post hoc).
Health labels at the final epoch: **D** dominant (top share >= .9), **U** uniform (Hind > .8), **H** healthy
(prototypes in use >= 0.4 x a same-setting reference), **P** partial (otherwise).
x = (1 - m) / (1 - beta); x* = tau_s / tau_t - 1 (1.5 at tau_t .04, tau_s .1).

---

## 1. Claims and the evidence behind them

| # | Claim | Evidence (batches) | Status |
|---|-------|--------------------|--------|
| C1 | **m-beta condition.** Centring is stable iff x > x* = tau_s/tau_t - 1 (parameter-free); below it training ends in partial or dominant prototype collapse | R, R2, B1-B4, B8, B12, B13, B16; 4 betas, 5 temperatures (.03-.07), 3 K values, ResNet-18 / ViT-Tiny / ViT-S / modern ViT-S, CIFAR-10/100, Tiny-ImageNet, ImageNet-100 | Holds: 0.96 of 148 runs (0.98 in scope); bootstrap 95% CI [.926, .986] |
| C1a | Partial collapse below x* is persistent, not slow convergence | B3 L1 (flat 61 prototypes, epochs 20-100), B16 (still P at 30 epochs, ImageNet-100) | Holds |
| C1b | Under schedules, collapse lifts when x(t) crosses x*(t) (recovery-timing law) | B5, B6 | Holds in rank and to within a few epochs (5 of 6 onsets in the window) |
| C1c | Scope: slow teachers (1 - beta <= .03). Fast teachers need a stricter x | B3, B4 (beta .95 boundary in (1.75, 2.0]) | Real deviation, quantified empirically (checker band) |
| C2 | **Temperature condition (Theorem A).** Escape from the uniform state iff tau_t < rho x tau_s; critical slowing down near the threshold | R, R2, B1 (SK), B2 (tau_s sweep), B3 (augmentation), B5 (Tiny-ImageNet), B9, B12, B15 | Holds: threshold lives in the ratio tau_t/tau_s (6/6); moves with augmentation as predicted (strong aug: (.065, .08]); SK threshold in (.07, .085] vs predicted .0775 |
| C2a | Point prediction of the threshold from rho | Baselines (post hoc) | Not better than the naive ratio rule (40/48 either way); presented as an interval plus a direction |
| C3 | **Batch-scaling rule.** Scaling only the teacher EMA (beta -> beta^kappa) breaks centring; scaling the centre too (m -> m^kappa) keeps x and prevents it | B4 (2x), B6/B7/B13/B15 (8-32x CIFAR), B14/B14c/B14d (16x ViT-B), B17 (16x ViT-S, AdamW and LAMB) | Holds. Existing rule: fine at 8x, onset collapse at 16x, catastrophic at 24-32x. Our rule: healthy at 16x and 32x (2 seeds each on CIFAR; 2 seeds ViT-B at DINO defaults; ViT-S with 2 optimisers) |
| C3a | The rule does not remove the large-batch accuracy cost at equal epochs | B14b (ViT-B 1x reference) | Stated plainly: kNN .086 at 1x vs .044-.046 at 16x (ours) vs .016-.018 (existing rule) |
| C3b | Not optimiser-specific | B17 (AdamW vs LAMB) | Holds; LAMB also adds +25% kNN for our rule at 16x |
| C4 | **Sinkhorn-Knopp (DINOv2/v3) removes the m-beta loop but not the temperature condition** | B1 (P5, P6), B4 (SKL), B9, B10, B12, B15, B16 | Holds: SK healthy at fast teachers and at 32x under the existing rule; still uniform at tau_t .10 and .085 |
| C5 | **Stability checker** predicts the outcome before training | Validation (148 runs), held-out B12-B17 (34 runs) | Confident verdicts: 130/131 on training runs, **24/24 held out**; beats every simple rule |
| X  | Gram anchoring (DINOv3) as sampled-data feedback | B11 | Inconclusive (design failure); dropped as a claim, toy-validated theory only |
| X  | Reduced model describes relaxation at the trained state (kick test) | B4 KICK | Fails quantitatively; reported as a limitation (onset regime only) |

---

## 2. Every batch, with its pre-registered score

| Batch | Question | Setting | Runs | Pre-registered predictions | Outcome |
|-------|----------|---------|------|----------------------------|---------|
| Toy (E2-E9) | Go/no-go; theory checks | JAX toy, 10 Gaussian clusters | many | exploratory | GO: rho-based threshold matches 5 augmentation levels; m-beta boundary; warm-up ceiling; partial collapse below boundary |
| R | Real-scale check | ResNet-18, CIFAR-10, 20 ep | 27 | RB m-beta boundary; RA critical slowing | RB 12/12; RA inside predicted interval; RW consistent |
| R2 | Sharp test + near-threshold escapes | as R, 3 seeds | 9 | S (sharp m-beta test), L (escape ordering), warm-up | **All held**; beta .99 vs .996 at m .99: kNN .42-.44 vs .52-.54, non-overlapping |
| B1 | Phase diagram over beta | 4 betas x 5 x, + SK | 36 | P1-P6 | **5/6**. P1 24/24; P2 (gamma-1 rule) failed 2/4 -> parameter-free x* adopted (27/28); P3-P6 held |
| B2 | Boundary moves with tau_t; tau_s scaling; new backbone/dataset | ResNet/ViT-Tiny, CIFAR-10/100 | 35 | T1, T2, S1, VC1-VC3 | **6/6**. Decisive flip: x 1.25 fails 8/8 at tau .04, healthy at tau .06; competing gamma-1 rule 3/10 |
| B3 | Fast teacher; augmentation vs rho; (tau, x) window; persistence | ResNet-18, CIFAR-10 | 23 | F1, F2, A1-A3, W, L1 | Mixed: F1 7/8, F2 held, A1 1/2, A2 5/6, A3 1/2, W 3/4, **L1 held** (partial collapse flat for 100 ep) |
| B4 | Seeds, K, batch scaling, SK low tau, kick | ResNet-18, CIFAR-10 | 62 | S1, S2, KK, BS, SKL, K1-K5 | S1 16/16 cells (47/48 runs); S2 1/2; KK 9/9; **BS 5/5**; SKL 4/4; **KICK failed** quantitatively (qualitative undershoot 9/9) |
| B5 | Standard DINO recipe; Tiny-ImageNet | ResNet-18 100 ep; ViT-Tiny/8 Tiny-ImageNet | 16 | R1-R3, T1-T3 | R1 narrow, **R2 failed** (collapse recovered -> recovery-timing law), R3 held; T1 6/6, T2 3/3, T3 held |
| B6 | Recovery-timing law; 32x scale-up | DINO recipe, CIFAR-10 | 7 | RT1-RT3, KB1-KB3 | RT1 3/4, RT2 4/4, RT3 one pair inverted; KB1 onset held / recovery **failed** (permanent); KB2, KB3 held (+53 kNN) |
| B7 | Break point of the existing EMA rule | DINO recipe, 8/16/24/32x | 5 | KB8, KB16, KB24/32, KB32 ours, KB1', KB-perm | All held by outcome; "nproto >= 20 from ep 3" failed by the letter for ours (definition flaw, fixed) |
| B8 | ImageNet-100 | torchvision ViT-S/12, 96 px, 10 ep | 8 | I1, I2, I3 | **I1 5/5, I2 3/3, I3 held** |
| B9 | DINOv2-style recipe on a modern ViT | ModernViT-S, SK + iBOT + KoLeo, ImageNet-100 | 4 | D1-D3 (D4 exploratory) | **All held** (D3 flagged: reference skipped) |
| B10 | SK at fast teachers and 32x | ResNet-18, CIFAR-10, SK | 6 | K-SK, F-SK | **K-SK 2/2, F-SK 4/4** |
| B11 | Gram anchoring (DINOv3) | ModernViT-Tiny, CIFAR-10 | 11 | P1-P6 | **Null / inconclusive** (no drift to anchor against); claim dropped |
| B12 | Seed replicates of B9 | ModernViT-S, ImageNet-100 | 6 | Q1-Q3 | **6/6** |
| B13 | Seed replicates of B8 + CIFAR break point | ViT-S IN-100; CIFAR recipe 8x/16x | 9 | J1-J3 | **J1 6/6, J2 held, J3 held** (our rule at 16x: kNN .849 vs .831) |
| TPU-P1 | TPU parity vs T4 | Colab v5e-1, ViT-S IN-100 | 8 | label + nproto + kNN pass rule | **medium arm passes 4/4** (bf16 arm also passes); runs bit-reproducible across sessions |
| B14 | ViT-B at 16x, thin margin (base m .99) | ViT-B/12, IN-100, 30 ep, TPU | 4 | P1-P3 x 2 seeds | Existing rule collapses 2/2 (held); **ours: onset < .4 missed 0/2, healthy 1/2, kNN > EMA 1/2** (checker: near-boundary, seed-dependent) |
| B14b | Small-batch reference | ViT-B 1x | 1 | R1, R2 | **Both held** (H 471, kNN .086) |
| B14c | ViT-B 16x from DINO's default m .9 | ViT-B, TPU | 2 | C1-C3 | **3/3** |
| B14d | Seed 1 of B14c | ViT-B, TPU | 2 | D1-D3 | **3/3** |
| B15 | Our rule 16x seed 1; SK tau .085 | CIFAR recipe; ModernViT-S | 3 | J3b, S1 | **Both held** (SK threshold confirmed in (.07, .085]) |
| B16 | 30-epoch ImageNet-100 | ViT-S / ModernViT-S, TPU | 3 | L1-L4 | **4/4** (healthy improves, partial stays partial, SK best) |
| B17 | Optimiser robustness (AdamW vs LAMB) | ViT-S 16x DINO defaults, Kaggle 2xT4 | 4 | O1-O3 | **3/3** |

---

## 3. Headline numbers

### 3a. The m-beta boundary (selected cells; label(prototypes))
| Setting | below x* | above x* |
|---------|----------|----------|
| ResNet-18 CIFAR-10, tau .04, 3 seeds x 3 betas | x 1.25: P (35-89) | x 1.75: H (160-265) |
| ResNet-18 CIFAR-10, tau .06 | x 0.4: P (20-118) | x 0.85: H (525-826) |
| ResNet-18 CIFAR-10, tau .07 | x 0.25: P (60-70) | x 0.6: H (978-1061) |
| ViT-Tiny CIFAR-10 / ResNet CIFAR-100 | x 1.25: P (87 / 70) | x 2.5: H (483 / 381) |
| ViT-Tiny/8 Tiny-ImageNet | x 1.25: P (94, 88) | x 2.5: H (493, 478) |
| ViT-S ImageNet-100, tau .04, 2 seeds | x 0.75: P (16, 5) | x 2.5: H (479, 467) |
| ViT-S ImageNet-100, tau .06, 2 seeds | x 0.4: P (84, 95) | x 0.85: H (619, 677) |
| ModernViT-S ImageNet-100, 2 seeds | x 1.25: P (105, 95) | x 4.0: H (504, 520) |
| ViT-S ImageNet-100, 30 epochs | x 0.75: P (42), kNN .061 | x 2.5: H (447), kNN .090 |

### 3b. Batch scaling (kNN; label)
| Setting | Existing EMA rule (beta^kappa, m fixed) | Our rule (m^kappa too) | Sinkhorn-Knopp, existing rule |
|---------|------------------------------------------|------------------------|-------------------------------|
| CIFAR ResNet-18, 8x | .858 / .859 (H) | - | - |
| CIFAR, 16x | .810 / .831 (onset collapse, recovered) | **.849 / .853** (no onset collapse) | - |
| CIFAR, 24x | .283 (D, NaN) | - | - |
| CIFAR, 32x | .301 / .301 (D) | **.834 / .836** (H) | .832 / .837 (H) |
| ViT-B IN-100, 16x, DINO default m .9 (2 seeds) | .018 / .016 (D, 1 prototype) | **.044 / .046** (H, 310 / 361) | - |
| ViT-S IN-100, 16x, AdamW | .021 (D) | **.051** (H) | - |
| ViT-S IN-100, 16x, LAMB | .025 (P) | **.064** (H) | - |
| ViT-B IN-100, 16x, base m .99 (thin margin) | .027 / .037 (D) | .040 (H) / .022 (P) | - |
| ViT-B IN-100, 1x reference | .086 (H) | | |

### 3c. Temperature condition (Theorem A)
| Setting | escapes | stays uniform | threshold bracket |
|---------|---------|---------------|-------------------|
| ResNet CIFAR-10, centring, default aug | tau .04 (ep 3), .06 (6), .08 (20), .085 (31) | .09+ (> 40 ep) | (.085, .09] |
| tau_s sweep (.05 / .1 / .2) | ratio .6, .8 | ratio 1.0 | lives in tau_t/tau_s (6/6) |
| Strong / weak augmentation | strong .05; weak .085 | strong .08; weak .095 | strong (.065, .08]; weak (.085, .095] |
| ModernViT-S IN-100, SK + iBOT + KoLeo (2 seeds) | tau .04, .07 | tau .085 (2/2), .10 (2/2) | (.07, .085]; predicted ~.0775 |

### 3d. Stability checker
| Test | Result |
|------|--------|
| 148 training runs (m-beta) | STABLE 70/71 healthy; UNSTABLE 0/60 healthy; NEAR 9/11; AT RISK 3/6 |
| **Held out: batches 12-17 (34 runs)** | **STABLE 17/17, UNSTABLE 7/7 (24/24)**; NEAR 2/5 healthy; AT RISK 1/5 healthy |
| vs simple rules, 148 runs (fitted thresholds, LOO) | checker .96 / near boundary .96; best simple rule .84 / .73; DINO default rule .51 |
| vs simple rules, 28 held-out centring runs (thresholds not refitted) | checker 26/28; plain x > x* 23/28; x > 1.5 22/28; DINO default 15/28 |
| vs early-training diagnostics (148 runs) | zero-training formula .96-.98 beats every single diagnostic up to epoch 10 (<= .86 by epoch 5) |
| Batch scale-up calls (CIFAR 8/16/24/32x) | 5/5 consistent |

---

## 4. Post hoc analyses (not pre-registered)
| Analysis | Finding |
|----------|---------|
| Baselines vs early diagnostics | The parameter-free formula, with no training, beats every single early diagnostic through half the run |
| Temperature point rules | Theorem A's point estimate is no better than tau_t < tau_s (40/48); its content is the ratio law and the augmentation direction |
| Threshold sensitivity | Robust for relative cut-off f <= .4 (accuracy .978-1.000 in scope); dominance/uniform thresholds irrelevant; absolute cut-offs worse (.78-.92) |
| Checker vs simple rules | See 3d |
| Checker held out (B12-B17) | See 3d; SK tau .085 misses come from the fixed ratio band (.85); rho-based Theorem A got it right |

---

## 5. Misses and limitations (all reported)
| Item | Where | How it is handled |
|------|-------|-------------------|
| gamma-1 boundary refinement fails across beta | B1 P2 | Replaced by the parameter-free x* (27/28) |
| Fast teachers (1 - beta > .03) need a stricter x | B3, B4, B7 | Stated scope; empirical AT RISK band in the checker |
| Recovery after onset collapse not predicted; 24-32x standard-rule runs diverged | B5 R2, B6 KB1 | Became the recovery-timing law. CORRECTION 12-17: the 24x and 32x standard-rule runs diverged after 5-10 epochs (numbers are from the state at divergence), so permanence was not observed |
| Kick test (relaxation at trained state) | B4 | Limitation: theory covers onset only |
| Gram anchoring | B11 | Null; dropped as a claim |
| ViT-B thin margin: onset dips; seed 1 stuck partial | B14 | Claim narrowed to "prevents persistent / dominant collapse"; checker flags this setting as seed-dependent |
| Large-batch accuracy cost at equal epochs | B14b | Stated plainly; our rule addresses collapse, not the step deficit (LAMB recovers part of it) |
| Accuracy at 10 epochs barely separates partial from healthy | B8, B12 | 30-epoch runs (B16) widen the gap; verdict rests on prototype usage |
| Theory is local for the full loop | THEORY | Linear results (Thms A, B) are local; Thm B-NL gives a global Lyapunov certificate for the REDUCED (slow-teacher, frozen sample logits) centring loop; a global result for the full system is future work |
| Largest scale is ViT-B on ImageNet-100 at 96 px | all | ImageNet-1k is future work |

---

## 6. Scale of the evidence
- Backbones: ResNet-18, ViT-Tiny/4, ViT-Tiny/8, ViT-S/12, ModernViT-S/12 (registers, RoPE, SwiGLU), ViT-B/12.
- Datasets: CIFAR-10, CIFAR-100, Tiny-ImageNet, ImageNet-100.
- Normalisers: softmax centring, Sinkhorn-Knopp (+ iBOT + KoLeo).
- Optimisers: AdamW, LAMB. Batch scale: 1x to 32x.
- Hardware: Kaggle 2xT4, Colab T4, Colab TPU v5e-1 (parity-tested, bit-reproducible).
- About 290 completed real-scale runs (R to B17, plus the toy), all but the toy and post hoc analyses pre-registered.
