# DINO centring/sharpening as a feedback loop: go/no-go findings v0 (2026-12-02)
Toy: toy.py / toy2.py (JAX, CPU). 2-layer GELU encoder, l2-normalised head, weight-normalised prototypes K=64,
tau_s=0.1, EMA teacher, symmetric cross-view CE, Adam lr 1e-3. Data: 10 Gaussian clusters in R^32.
Novelty check: no stability/Lyapunov analysis of DINO centring+sharpening found (closest: static Jensen reading 2605.11870).

## Theory sketch
- Sample-specific modes around the uniform state: gain r = rho * tau_s / tau_t, where rho is the cross-view/self-view
  variance ratio (only augmentation-invariant signal is amplified). Uniform collapse is stable iff tau_t > rho_max * tau_s.
  Centring does not act on these modes.
- Common (batch-mean) mode: gain tau_s/tau_t > 1, unaffected by augmentation, hence unstable without centring
  (dominant collapse). Centring = integral feedback on that mode only. Linear loop (common_mode.py):
  stable iff 1-m > ~ a (1/tau_t - 1/tau_s) (modified by teacher EMA beta).

## Results
E3 (a-priori threshold, ZERO fitted parameters; rho_max computed from data + augmentation only):
| aug sigma | rho_max | predicted tau* | observed boundary |
| 0.4 | 0.871 | 0.087 | 0.09-0.10 |
| 0.8 | 0.708 | 0.071 | 0.08-0.09 |
| 1.2 | 0.544 | 0.054 | 0.05-0.06 |
| 1.6 | 0.411 | 0.041 | ~0.04 (split) |
| 2.4 | 0.244 | 0.024 | < 0.03 |
Prediction slightly conservative at weak augmentation, as expected: input-space linear readout lower-bounds the
invariance a nonlinear encoder can reach.

E2 (dominant collapse, overlapping clusters): m=0.999 and m=1 (no centring) -> dominant collapse; m=0.9, 0.99 healthy.
Same pattern as DINO App. D (0.999 collapses). The linear loop with a = lr = 1e-3 and beta = 0.99 gives m* = 0.991 (tau_t = 0.04),
0.9955 (0.06). Without the teacher EMA (beta=0), m=0.99 degrades, in line with the loop's larger required 1-m* (0.985).
a = lr is an identification, not derived yet.

E4 (hysteresis/warm-up): constant tau_t=0.10 collapses, warm-up 0.04->0.10 survives (2/2 seeds); 0.11+ collapses either way.
Real but narrow window, same order as DINO (const 0.08 collapses; warm-up to 0.07 is the default).

## Verdict: GO
Open issues: derive rho in feature space (encoder NTK), derive a from the optimiser, Lyapunov/global result for the
clustered state and the hysteresis (bifurcation type), K-dependence, Sinkhorn vs EMA centring, real-scale check.

# Update (theory round 1)
Theory: THEORY_v0.md (Thm A, Thm B, B-NL global Lyapunov, Cor C window). Checks: verify_thm.py, cqlf.py.

E5 (centring law, slow teachers, 20k steps): onset of degradation scales 2x when (1-beta) doubles, as predicted.
  tau_t=0.06 brackets match the prediction at both beta; tau_t=0.04 looked ~2x off at 20k steps.
E6 (rho in feature space): rho_enc_init < rho_input (fixed random features are a poorer class than the trainable net);
  rho_trained >> rho_init (0.46 -> 0.73 at sig 1.2).
E7 (warm-up ceiling, prediction tau_final < rho_trained * tau_s): respected in 3/3 augmentation strengths, tight in 2/3:
  sig 0.8: ceiling 0.090, warm survives 0.09 (const fails), fails 0.10.
  sig 1.2: ceiling 0.073, warm survives 0.07 (const fails), fails 0.08.
  sig 1.6: ceiling 0.055, warm fails at 0.05 (bound respected, not tight).
  Failed warm runs keep invariant features (rho_end 0.90 at sig 0.8) yet collapse at 0.10 > 0.090: Thm A at a trained state.
E8 (state-dependent gain gamma = lambda_max(J_s^-1 J_t) at the trained state): 2.64 / 1.86 / 2.59 / 1.72 vs r = 2.5 / 1.67.
  gamma-based 1-m* = 0.00164, 0.00086, 0.00319, 0.00143.
E9 (long horizon, beta=0.999, tau_t=0.04, gamma-critical 1-m* = 0.00164):
  1-m=0.004: healthy (H_mean 0.99).  1-m=0.002 (just above critical): H_mean 0.80 -> 0.94 by 60k, i.e. slow recovery.
  1-m=0.001 (below critical): stuck at H_mean 0.59 (~12 of 64 prototypes in use), not full collapse.
  => the tau_t=0.04 "2x gap" in E5 was a slow transient; the gamma-based boundary is right.
  Below the boundary the nonlinear loop saturates in PARTIAL prototype collapse, not total collapse. This may connect to the
  documented partial-prototype-collapse failure mode (2410.14060, 2510.20108). [to verify]

## R: Real-scale check (Kaggle 2xT4, CIFAR-10, ResNet-18, K=4096, 20 epochs, 1 seed, 27 runs, ~3.5 h)
Raw log: kaggle_full_stdout.txt.  Pixel rho: 0.888 (smin 0.4), 0.872 (smin 0.14).
Network rho at init (backbone/z): 0.755/0.709 (smin 0.4), 0.695/0.652 (smin 0.14); at end of healthy runs ~0.975 / ~0.944.
Healthy runs kNN 0.52-0.55; partial collapse 0.42-0.48; full collapse 0.33-0.41.

RB (centering boundary, tau_t=0.04): prediction m* = 1-(1-beta)(gamma-1), gamma from the healthy m=0.9 run.
  beta=0.99 : gamma 2.47 -> m* 0.985.  m=0.9 ok, 0.98 ok | 0.99 PARTIAL (19 protos, kNN .42), 0.995/0.998/0.999 DOMINANT.
  beta=0.996: gamma 2.82 -> m* 0.993.  m=0.9/0.98/0.99 ok | 0.995 PARTIAL (66 protos, kNN .48), 0.998/0.999 DOMINANT.
  12/12 match. The pre-registered sharp test passes: m=0.99 fails at beta=0.99 (kNN .42) and works at beta=0.996 (kNN .52).
  Robust to the gamma spread (2.3-3.2 over the healthy runs). The failure mode just past the boundary is partial collapse
  with slow drift upward (as in E9); further past it, dominant collapse.

RA (constant tau_t, uniform-collapse threshold): CRITICAL SLOWING DOWN. The epoch at which Hind first drops below 0.9:
  smin 0.4 : tau .04 -> 3, .06 -> 6, .08 -> 20 (barely), .09/.10/.12 never.
  smin 0.14: tau .04 -> 3, .06 -> 8, .08/.09/.10/.12 never.
  Extrapolating the escape rate to 0: tau*(0.4) ~ 0.086-0.093 (linear in tau or in 1/tau). That lies inside the pre-registered
  [rho_init, rho_end]*tau_s = [0.0755, 0.0975]; pixel 0.0888 also fits.
  tau*(0.14) ~ 0.072-0.086 (2 points, weak), inside [0.0695, 0.094]. Stronger cropping escapes later at every tau
  (direction confirmed). The magnitude of the shift is not resolved by this grid.

RW (warm-up 0.04->tau over 6 ep): .08 escapes at ep 9 (constant .08 took 20: warm-up helps); .09 slowly escaping
  (Hind 0.97->0.93); .10 and .11 stuck uniform. Ceiling in (0.09, 0.10]; predicted rho_end*tau_s = 0.097. Consistent.
  Caveat: the network is still near-uniform when warm-up ends (the base run only escapes at ep 3-6), so this is a weak test
  of the "trained-rho" ceiling.

Caveats: 1 seed. 20 epochs is too short to label runs near a threshold (they are slow, exactly as the theory says).
The tau grid is coarse. The Kaggle dataset attach failed, so CIFAR was downloaded (~25 min of wasted GPU time).

## R2: Follow-up run (Kaggle dino-feedback-followup, launched 2026-12-02 ~19:05 UTC). PRE-REGISTERED before any output.
Configs: (S) RB sharp test, seeds 1 and 2: beta in {0.99, 0.996}, m=0.99, tau=0.04, smin 0.4, 20 ep.
         (L) 40 epochs near uniform-collapse thresholds: const tau 0.085 and 0.09 (smin 0.4); 0.07 and 0.08 (smin 0.14);
             warm-up 0.04 -> 0.09 (smin 0.4).
Predictions:
 S: both seeds, beta=0.99/m=0.99 FAILS (partial or dominant collapse, kNN clearly below the healthy ~0.52);
    beta=0.996/m=0.99 healthy (kNN ~0.52, Hmean > 0.6). Theory margin: m* = 0.985 vs 0.993.
 L, smin 0.4 (tau* estimated 0.086-0.093): escape epochs are ordered t(0.08)=20 < t(0.085) < t(0.09).
    0.085 escapes (Hind < 0.9) within 40 ep if tau* is near 0.093, not if near 0.086; this run tells the two forms apart.
 L, smin 0.14 (tau* estimated 0.072-0.086): tau 0.07 escapes within 40 ep, later than tau 0.06 (ep 8).
    tau 0.08 is the discriminating run.
 L, warm-up to 0.09: Hind keeps falling (0.93 at ep 20) and crosses 0.9 within 40 ep (ceiling predicted 0.097).
 General: every near-threshold escape is slow and monotone (critical slowing), with no sudden collapse after escape.

### R2 results (completed ~21:10 UTC; raw log kaggle_followup_stdout.txt). Every pre-registered prediction held.
 S, sharp test over 3 seeds (seed 0 from R plus seeds 1 and 2):
   beta=0.99,  m=0.99: kNN .422/.444/.431, prototypes 19/18/21, Hmean .35/.29/.31 -> FAILS (partial collapse) 3/3
   beta=0.996, m=0.99: kNN .522/.539/.532, prototypes 326/386/366, Hmean .67/.69/.68 -> healthy 3/3
   The groups don't overlap; the kNN gap (~0.1) is ~10x the seed spread.
 L, escape epoch from the uniform state (first Hind < 0.9), combining R and R2:
   smin 0.4 : tau .04:3  .06:6  .08:20  .085:31  .09:>40 (Hind 0.97 and falling)
   smin 0.14: tau .04:3  .06:8  .07:15  .08:35
   Monotone in tau with an apparent divergence (critical slowing down). Stronger cropping is slower at every tau.
   tau=0.085 escaped, so the 1/tau-type fit is favored: tau*(0.4) ~ 0.094-0.099, tau*(0.14) ~ 0.087 (>0.08 for sure).
   Both lie in the pre-registered [rho_init, rho_end]*tau_s intervals, near the top. Pixel rho*tau_s gives 0.0888/0.0872:
   very good for smin 0.14, slightly low for 0.4.
 Warm-up 0.04 -> 0.09: escapes at ep 28 (constant 0.09 has not escaped by 40); kNN .565 vs .474. Warm-up raises the
   ceiling, as predicted.
 All escapes are slow and monotone, with no re-collapse.
 Infra note: /kaggle/input was empty in both runs (the dataset source isn't honored by save_notebook), so CIFAR was downloaded.

## B1: Batch 1 (Kaggle dino-batch1). PRE-REGISTERED before launch, 2026-12-03.
Setup as R (ResNet-18/CIFAR-10, K=4096, tau_s=0.1, smin 0.4). 36 runs, 450 epochs per GPU, ~11 GPU-h.
Health criterion, fixed in advance (eval batch of 2048, final epoch):
  healthy iff nproto >= 150 and Hind < 0.5; dominant iff top >= 0.9; otherwise partial (or uniform if Hind > 0.8).
  R/R2 healthy runs: nproto 215-513; failed runs: 1-66, so the criterion separates them with a wide gap.

PD, phase diagram over beta in {0.98, 0.99, 0.996, 0.999} (a 50x range of 1-beta) and x = (1-m)/(1-beta) in
{0.75, 1.25, 1.75, 2.5, 4}. tau_t=0.04. 20 ep (30 for beta=0.999). Seed 1 repeats at x=1.25 and 2.5.
  Theory: the boundary is x* = gamma - 1, independent of beta given gamma.
  P1: x = 0.75 and 1.25 FAIL at every beta (12 runs). x = 2.5 and 4 are HEALTHY at every beta (12 runs).
      (R/R2 gamma 2.4-3.2 -> x* in [1.4, 2.2].)
  P2: x = 1.75 is scored against the per-beta x* = gamma - 1, with gamma measured on that beta's x=4 run.
  P3: the failure mode is partial collapse near x*, with dominant collapse more likely at x = 0.75.
  P4 (the figure): the outcomes collapse onto one vertical boundary in x across all four betas.
SK, Sinkhorn-Knopp (3 iterations, DINOv2-style) replacing centring:
  Theory: Theorem A does not involve the centring, so the uniform-collapse threshold is unchanged. With no slow
  centring state there is no m-beta boundary.
  P5: SK at beta=0.996, tau in {.04, .06, .08, .09, .10}, 40 ep. tau .04 and .06 escape (Hind < 0.9) within 15 ep.
      tau .10 has not escaped by 40 ep. The escape epochs are within ~2x of centring's (3, 6, 20, 31, >40), with the
      same threshold bracket (0.08-0.10).
  P6: SK at tau=0.04 is healthy at every beta in {0.98, 0.99, 0.996, 0.999}, where centring at x <= 1.25 fails.
uniqW (Govindarajan's weight-level unique prototypes, cosine distance < 0.025): EXPLORATORY, not scored. Question: does
  the instability past x* also produce weight-level duplicates, or only usage-level collapse?

### B1 results (run completed 2026-12-04; 36/36 runs finished, 0 FAILED; log in kaggle_b1_stdout.txt, parser parse_b1.py)
Labels use the pre-registered criterion. H = healthy, P = partial, D = dominant. Cells show label(nproto); x = (1-m)/(1-beta).

| beta  | x=0.75   | x=1.25       | x=1.75  | x=2.5        | x=4     | gamma (x=4 run) | gamma-1 |
|-------|----------|--------------|---------|--------------|---------|-----------------|---------|
| 0.98  | D(1)     | P(30), P(30) | P(92)   | H(199),H(251)| H(240)  | 1.59 | 0.59 |
| 0.99  | P(6)     | P(35), P(46) | H(162)  | H(280),H(311)| H(353)  | 2.35 | 1.35 |
| 0.996 | P(8)     | P(64), P(77) | H(160)  | H(324),H(389)| H(426)  | 2.66 | 1.66 |
| 0.999 | P(3)     | P(89), P(65) | H(224)  | H(360),H(413)| H(501)  | 4.96 | 3.96 |

Scores:
- P1 HOLDS, 24/24. All 12 runs at x <= 1.25 fail, and all 12 runs at x >= 2.5 are healthy.
- P2 FAILS, 2/4.
  - beta 0.99 and 0.996: correct.
  - beta 0.98: predicted healthy (x* 0.59), observed partial (92).
  - beta 0.999: predicted fail (x* 3.96), observed healthy (224).
  - The measured gamma rises monotonically with beta (1.6 -> 5.0), but the observed boundary does not move.
  - Applied to all 28 PD runs, the gamma-based rule scores 21/28.
  - The parameter-free B2/B3 boundary x* = tau_s/tau_t - 1 = 1.5 scores 27/28. Its only miss is beta 0.98 at x=1.75.
  - R/R2 never separated the two rules: every R point sits on the same side of 1.5 and of gamma-1. B1 does separate
    them, and it favours r-1 over gamma-1.
  - So the "gamma in place of r" refinement (THEORY B3 [E]) does not generalize across beta. The gamma estimator is
    probably confounded by teacher lag, which grows with beta. This is not pre-registered; it is a post-hoc reading.
- P3 HOLDS (the dominant part is weak).
  - Every failure near the boundary is partial: 9/9 (x = 1.25 at all betas, and x = 1.75 at beta 0.98), with top <= 0.07.
  - At x = 0.75, 1/4 runs is dominant (beta 0.98, top 1.00). The other 3 are partial, with top 0.35-0.44, so the top
    share rises steeply below the boundary.
- P4 HOLDS in x, but beta 0.98 sits one grid step stricter.
  - The boundary is at x in (1.25, 1.75] for beta in {0.99, 0.996, 0.999}, and at x in (1.75, 2.5] for beta 0.98.
  - In raw m the outcomes are not separable. m = 0.9975 is healthy (beta 0.999) while m = 0.965 fails (beta 0.98).
    Across the boundary, 1-m spans 27x. This rules out the "fixed m threshold" alternative and supports the m-beta
    coupling.
  - Near the boundary, x = 1.75 at beta 0.99 and 0.996 ends barely healthy (160-162, versus ~300 at x = 2.5) and is
    still rising. That fits slow convergence near the boundary (B3's 1/(eps_m - kappa(r-1))).
  - Caveat: beta 0.98 at x = 1.75 plateaus at 92 from epoch 12. With kappa = 0.02 the timescale separation is weakest.
- P5 HOLDS, all four parts. SK escape epochs at beta 0.996 are tau .04 -> 3, .06 -> 6, .08 -> 20, .09 -> >40, .10 -> >40.
  Centring gave 3, 6, 20, 31, >40.
  - The escape epochs are identical at .04, .06 and .08.
  - The SK threshold bracket is (0.08, 0.09], against centring's (0.09, 0.10]. Both are within the pre-registered 0.08-0.10.
  - The uniform-collapse threshold and its critical slowing do not depend on which normalizer is used. That is what
    Theorem A says.
- P6 HOLDS, 4/4. SK at tau 0.04 is healthy at every beta (nproto 1565-1592, Hind <= 0.35). The same betas fail under
  centring at x <= 1.25. SK escapes more slowly at higher beta (escape epoch 1, 2, 3, 6).
- uniqW (EXPLORATORY, not scored). Weight-level unique prototypes, out of 4096:
  - Centring, every non-dominant run: 227-907, so 78-94% of the weights are duplicates, healthy runs included. At x=4
    uniqW rises with beta: 286, 402, 575, 907.
  - Healthy centring runs: uniqW tracks nproto roughly, e.g. 242/286 and 495/907.
  - Collapsed runs at x = 0.75: 3061-4096. Usage collapses, but the weights stay distinct and unused.
  - SK: 3313-4081 when healthy.
  - Reading: the m-beta instability is a usage-level phenomenon, and the two metrics dissociate in failure. Weight
    duplication is a separate property of centring that is present at every x, and SK largely removes it. This is
    consistent with Remark 4 and with Govindarajan 2024. Do not claim more without a pre-registered test.
- kNN, for the record only (not matched for epochs, not a claim): SK 0.545-0.569 and centring 0.526-0.556 at 20 ep.

## B2: Batch 2 (Kaggle dino-batch2). PRE-REGISTERED before launch, 2026-12-04.
Script kaggle_dino_b2.py. 35 runs, 420/400 epochs on the two GPUs. tau_s = 0.1 and smin = 0.4 unless stated.
Constant tau_t, no warm-up. A CPU dry run passed on fake data for the ViT, SK, CIFAR-100 and tau_s=0.2 paths.

Health criterion, applied in this order:
- dominant iff top >= 0.9;
- otherwise uniform iff Hind > 0.8;
- otherwise healthy iff nproto >= N0;
- otherwise partial.
N0 = 150 for ResNet-18/CIFAR-10. For the V and C blocks, N0 = 0.4 x nproto of that block's x=4 run, because a new
backbone or dataset changes the healthy prototype count.
Change from B1: Hind < 0.5 became "not uniform" (Hind <= 0.8). Healthy runs at tau_t >= 0.06 reach Hind up to 0.62
(R: RA_s0.14_t0.06 had Hind 0.62 with 369 prototypes). Under the B1 rule, all of B1's labels are unchanged.

T, the centring boundary moves with tau_t (ResNet-18/CIFAR-10). This is the main test.
The rule is the parameter-free B2/B3 boundary x* = tau_s/tau_t - 1: 1.5 at tau .04 (B1), 1.0 at .05 and 0.667 at .06.
  T1: tau_t = 0.06, beta in {0.99, 0.996}.
      - x = 0.85 and 1.25 are HEALTHY. That is 5 runs, counting the seed-1 repeat at x = 0.85.
      - x = 0.4 FAILS at both betas.
      - x = 0.55 is predicted FAIL with LOW confidence: it is within 20% of x*, where convergence is slow.
      - The decisive flip: x = 1.25 failed in 8/8 B1 runs at tau .04. Only tau_t changes, and the prediction is healthy.
  T2: tau_t = 0.05, beta 0.996. x = 1.25 is healthy and x = 0.75 fails.
  Competing rule, scored side by side: gamma-1, with gamma = 3.2 measured at tau .06 in R (RA_s0.4_t0.06). It gives
  x* = 2.2 and predicts that every T1 run fails.
  Smallest margin: x = 0.85 at beta 0.996, with linear time constant 1/(kappa(x - x*)) of about 7 epochs out of 20.
  Exploratory (the beta 0.98 anomaly): beta 0.98 at tau .04 with x = 2.0, and x = 1.75 with seed 1. In B1, x = 1.75
  ended partial at 92.

S, tau_s scaling of the uniform-collapse threshold (Theorem A: tau_t > rho*tau_s).
Setup: beta 0.996, m 0.9, 30 ep. tau_s in {0.05, 0.2} and ratio tau_t/tau_s in {0.6, 0.8, 1.0}.
  S1: the threshold lives in the ratio. At both tau_s, ratios 0.6 and 0.8 escape (Hind < 0.9 at some epoch <= 30) and
      ratio 1.0 does not escape. At tau_s = 0.1 the observed escape epochs were 6 (0.6), 20 (0.8) and > 40 (1.0).
  Escape epochs are exploratory, since the gradient scale is 1/tau_s.

V and C are replications on a new backbone (ViT-Tiny, patch 4, CIFAR-10) and a new dataset (ResNet-18, CIFAR-100).
  VC1: phase-diagram slice at beta 0.996, tau .04. x = 0.75 and 1.25 FAIL; x = 2.5 and 4 are HEALTHY. x* = 1.5 does
       not depend on architecture or dataset.
  VC2: constant tau_t in {0.06, 0.08, 0.10} with m 0.9, 30 ep. tau .06 escapes and tau .10 does not; tau .08 is open.
       The observed threshold bracket falls inside [rho_init_z, rho_end_z] x tau_s, measured in the same runs.
  VC3: ViT with SK at tau .04 is healthy.
uniqW and kNN are exploratory.

### B2 results (run completed 2026-12-04; 35/35 runs finished, 0 FAILED; log in kaggle_b2_stdout.txt)
The launch was delayed. The first save never started, a duplicate copy was cancelled, and the run went 13:12-20:10 UTC.
Labels use the pre-registered B2 rule. H = healthy, P = partial, U = uniform.

T, the boundary moves with tau_t (ResNet-18/CIFAR-10, final nproto):
| tau_t (x*) | beta  | x=0.4  | x=0.55 | x=0.75 | x=0.85            | x=1.25 |
|------------|-------|--------|--------|--------|-------------------|--------|
| .06 (0.67) | 0.99  | P(20)  | P(72)  |        | H(780), H(756)    | H(808) |
| .06 (0.67) | 0.996 | P(116) | H(191) |        | H(525), H(568)    | H(660) |
| .05 (1.0)  | 0.996 |        |        | P(79)  |                   | H(458) |
- T1 HOLDS. Core predictions are 8/8: x = 0.85 and 1.25 are healthy (6/6) and x = 0.4 fails (2/2).
  - The decisive flip holds. At tau .06, x = 1.25 is healthy at both betas (660 and 808 prototypes). In B1 at tau .04
    it failed 8/8.
  - x = 0.55, the low-confidence call, is 1/2: it fails at beta .99 and is just healthy at beta .996 (191, still
    rising).
  - The competing gamma-1 rule predicted every T1 run fails, and gets 3/10. It is rejected.
- T2 HOLDS, 2/2. At tau .05, x = 1.25 is healthy (458) and x = 0.75 is partial (79).
- So the parameter-free boundary x* = tau_s/tau_t - 1 now holds at three temperatures. Across B1 and B2 on
  ResNet/CIFAR-10 at beta >= 0.99 it scores 34/35 runs. Its only miss is the low-confidence x = 0.55 run.
- Exploratory, beta 0.98 at tau .04: x = 2.0 is partial (132) and x = 1.75 with seed 1 is partial (115; seed 0 gave
  92). At beta 0.98 the boundary sits at x in (2.0, 2.5], against the predicted 1.5. This is a reproducible deviation,
  not noise.
  - Post-hoc only: beta 0.98 runs have fewer prototypes even when healthy (199-251), so the absolute N0 = 150 is
    stricter there. Under a relative N0 (0.4 x 240 = 96), x = 1.75 and 2.0 would count as healthy.
  - Open question: is this the criterion, or a real fast-teacher (kappa = 0.02) effect outside the two-timescale regime?

S, tau_s scaling. Escape epochs, with tau_s = 0.1 (from R2) for reference:
| ratio tau_t/tau_s | tau_s 0.05 | tau_s 0.1 | tau_s 0.2 |
|-------------------|------------|-----------|-----------|
| 0.6               | 5          | 6         | 8         |
| 0.8               | 17         | 20        | 25        |
| 1.0               | none (30)  | > 40      | none (30) |
- S1 HOLDS, 6/6. The threshold lives in the ratio, not in tau_t: tau_t ranges 0.03-0.2, a 6.7x range. Escape epochs
  are also nearly invariant across a 4x range of tau_s.

V (ViT-Tiny/CIFAR-10; N0 = 232) and C (ResNet-18/CIFAR-100; N0 = 190):
- VC1 HOLDS, 8/8.
  - ViT: x 0.75 P(7), x 1.25 P(87), x 2.5 H(483), x 4 H(580).
  - CIFAR-100: x 0.75 P(7), x 1.25 P(70), x 2.5 H(381), x 4 H(475).
  - The same x* = 1.5 holds on a new backbone and a new dataset.
- VC2 HOLDS on its scored parts.
  - tau .06 escapes (ViT epoch 4, C100 epoch 6) and tau .10 does not escape in either.
  - tau .08 escapes late (ViT epoch 19, C100 epoch 21). ResNet/CIFAR-10 gave 20, and SK gave 20.
  - The rho interval is only CONSISTENT. ViT gives [0.080, 0.097] and C100 gives [0.073, 0.097]. The observed bracket
    (0.08, 0.10] overlaps each interval but is not inside it, so the grid is too coarse to resolve this.
  - rho_end is 0.94-0.98 in every setting, so the predicted threshold barely varies (~0.095). Observed thresholds and
    escape epochs are the same across 2 backbones, 2 datasets and 2 normalizers. Theorem A's rho is therefore weakly
    tested by this spread. A stronger test needs settings where rho differs a lot.
- VC3 HOLDS. ViT with SK at tau .04 is healthy (1573).
- uniqW, exploratory:
  - Weight duplication depends strongly on the temperatures. At tau_t .04 / tau_s .1, uniqW is 250-900. At tau_t .06
    it is 1500-3000. At tau_s .05 it is 4096 (no duplicates, even in healthy runs). At tau_s .2 it is ~900.
  - This again dissociates from the usage-level stability boundary.

## B3: Batch 3 (Kaggle dino-batch3). PRE-REGISTERED before launch, 2026-12-05.
Script kaggle_dino_b3.py: 23 runs, 370/385 epochs per GPU, ResNet-18/CIFAR-10, tau_s 0.1, constant tau_t.
New in every run: a linear probe (logistic regression on frozen, standardized backbone features; all 50k/10k).
Health rule as in B2 (D, then U if Hind > 0.8, then H if nproto >= N0, else P). N0 is given per block.
Controller experiment dropped. Its payoff is unclear: DINO's default m = 0.9 sits far inside the safe region at
every beta tested (x >= 25 at beta 0.996). The (tau_t, x) window figure (block W) took its slot.

F, fast-teacher beta sweep. beta in {0.95, 0.97}, x in {1.25, 1.75, 2.5, 4}, tau .04, 20 ep. Purpose: resolve the
beta = 0.98 deviation, where the boundary sat at x in (2.0, 2.5] instead of 1.5. Each run is scored under both N0
rules: absolute (150) and relative (0.4 x nproto of the same beta's x=4 run).
  F1 (theory, x* = 1.5): under the RELATIVE rule, x = 1.25 fails and x >= 1.75 is healthy, at both betas.
  F2 (criterion artefact): healthy prototype counts fall as beta falls. x=4 gives fewer than 240 (beta 0.98's
      value) at beta 0.97, and fewer again at 0.95. Under the ABSOLUTE rule the boundary then drifts upward.
  The competing reading is a real fast-teacher effect. It predicts that the boundary moves above 1.75 under BOTH rules,
  and further up at 0.95.

A, augmentation strength and rho (Theorem A). beta 0.996, m 0.9, 35 ep.
  strong: smin 0.08, colour jitter 0.8 with p=1, grayscale p=0.5. tau_t in {.05, .065, .08, .09}.
  weak: smin 0.9, no colour jitter, no grayscale. tau_t in {.085, .095, .105}.
  default (R/R2): the threshold lies in (0.09, 0.10).
  A1: pixel rho and rho_init_z are ordered strong < default < weak.
  A2: the thresholds follow the same order.
      - strong: .05 escapes (Hind < 0.9 by ep 35) and .09 does not escape.
      - weak: .085 escapes. .095 escapes (LOW confidence: likely near the threshold, so escape may be slow). .105 does
        not escape. .105 is a sanity check: Theorem A requires tau_t < rho*tau_s <= tau_s.
      - At tau .08 (strong) and .085 (weak), escape epochs are ordered strong slowest, then default (20 at .08),
        then weak.
  A3: each observed bracket overlaps [rho_init_z, rho_end_z] x tau_s measured in its own runs.

W, the (tau_t, x) stability window (Corollary C: tau_s/(1+x) < tau_t < rho*tau_s). beta 0.99.
N0 = 0.4 x the reference run at the same tau_t.
  tau .03 (x* 2.33, 20 ep): x = 1.75 FAILS, x = 3.0 HEALTHY, x = 5 is the healthy reference.
  tau .07 (x* 0.43, 30 ep): x = 0.25 FAILS, x = 0.6 HEALTHY, x = 4 is the healthy reference.
  Combined with B1/B2 this puts boundary points at tau .03, .04, .05, .06 and .07. Prediction: all fall on
  x* = tau_s/tau_t - 1.

L, persistence over 100 epochs. beta 0.996, tau .04, x = 1.25 (below x*) and x = 2.5 (above).
  L1: x = 1.25 stays partial at epoch 100. Its nproto is < 150 and < 0.5 x that of the x = 2.5 run. Both kNN and the
      linear probe are lower for x = 1.25.
  If x = 1.25 instead reaches health by epoch 100, failure below x* is slow convergence rather than a persistent state.
  That would be a major caveat for the paper and would be reported as such.
Exploratory: linear probe on all runs, uniqW.

### B3 results (relaunched as dino-batch3b, 15:03-~20:40 UTC 2026-12-05; 23/23 runs finished, 0 FAILED; log kaggle_b3_stdout.txt)
The first save (dino-batch3) sat queued for 4 h with 0 GPU time used and was stopped by the user. The relaunch started at once.
Labels use the pre-registered B2/B3 rule. Cells show label(nproto), kNN / linear probe.

F, fast teacher (tau .04, x* = 1.5). Relative N0: beta .95 -> 0.4 x 121 = 48; beta .97 -> 0.4 x 160 = 64.
| beta | x=1.25            | x=1.75            | x=2.5              | x=4                |
|------|-------------------|-------------------|--------------------|--------------------|
| 0.97 | P(25) .478/.576   | H(73) .519/.614   | H(128) .546/.634   | H(160) .552/.636   |
| 0.95 | P(7) .421/.524    | P(33) .511/.609   | H(103) .537/.634   | H(121) .554/.642   |
- F1: 7/8. Holds at beta .97 (4/4). At beta .95, x = 1.75 fails under the relative rule too (33 < 48).
- F2 HOLDS. Healthy counts fall with beta: x=4 gives 240 (.98), 160 (.97), 121 (.95); x=2.5 gives 199/251, 128, 103.
- Reading:
  - Rescored post hoc under the relative rule (N0 96), beta .98 x=1.75 is 1/2 (92, 115) and x=2.0 is healthy (132).
    So most of the beta .98 "deviation" came from the absolute N0.
  - beta .95 has a REAL upward shift: the boundary is in (1.75, 2.5] under both rules.
  - Scope: x* = r - 1 holds for beta >= 0.97 (kappa <= 0.03). DINO practice is beta >= 0.99.
  - Theory note: in the continuous-time linear model, a slow student makes the exact boundary MORE lenient (B3 [N]). A
    stricter boundary therefore needs an effect outside the model. Candidate (post hoc): discrete-time updates with
    large per-step rates. See W below.

A, augmentation vs rho (beta .996, m .9, 35 ep). Escape epoch = first epoch with Hind < 0.9.
| aug     | pixel rho | rho_init_z | rho_end_z (healthy) | tau: escape epoch                                   | threshold bracket |
|---------|-----------|------------|---------------------|-----------------------------------------------------|-------------------|
| strong  | 0.911     | 0.394      | 0.909               | .05: 12, .065: 34, .08: none, .09: none             | (0.065, 0.08]     |
| default | 0.888     | 0.709      | 0.975               | .08: 20, .085: 31, .09: >40 (R/R2)                  | (0.085, 0.09]     |
| weak    | 0.999     | 0.974      | 0.998               | .085: 14, .095: none, .105: none                    | (0.085, 0.095]    |
- A1: 1/2. rho_init_z is ordered strong < default < weak (0.394 < 0.709 < 0.974). Pixel rho is NOT: strong 0.911 > default 0.888.
  Pixel rho is the wrong proxy; the network-feature rho carries the effect.
- A2: 5/6. Strong .05 escapes, .09 does not, weak .085 escapes, .105 does not, and the escape order at .08/.085 is
  strong (none) > default (20/31) > weak (14). The miss is the LOW-confidence call: weak .095 did not escape
  (nproto flat ~200, Hind .97).
- A3: 1/2.
  - Strong: the bracket (0.065, 0.08] lies inside [0.039, 0.091]. Holds.
  - Weak: the bracket (0.085, 0.095] is below [0.097, 0.100]. Fails. Either the threshold is lower than the trained-rho
    prediction, or .095 is too close to threshold to escape in 35 ep (post hoc; A4 predicts a diverging escape time).
- Main reading: Theorem A's rho is now tested over a large spread. Strong augmentation cuts rho_init_z from 0.71 to 0.39
  and moves the threshold down from ~0.09 to (0.065, 0.08]. This is the predicted direction, with a large effect. On
  the weak side the threshold moves at most slightly and in an unresolved direction (escape is faster at .085: 14 vs 31).

W, the (tau_t, x) window (beta .99; N0 = 0.4 x reference).
| tau_t (x*)  | fail side          | healthy side        | reference      | observed boundary | on x*? |
|-------------|--------------------|---------------------|----------------|-------------------|--------|
| .03 (2.33)  | x1.75 P(17)        | x3.0 P(55) (N0 67)  | x5 H(167)      | (3.0, 5]          | NO     |
| .07 (0.43)  | x0.25 P(60)        | x0.6 H(978)         | x4 H(1016)     | (0.25, 0.6]       | yes    |
- W: 3/4 runs. tau .07 holds 2/2. At tau .03, x = 3.0 fails (flat at 55 from ep 5, so not slow convergence:
  1/(kappa(x-x*)) is under 1 epoch).
- Boundary points across B1-B3 at beta .99/.996: tau .03 (3,5] vs 2.33 X; .04 (1.25,1.75] vs 1.5 ok; .05 (0.75,1.25] vs 1.0 ok;
  .06 (0.4,0.85] vs 0.67 ok; .07 (0.25,0.6] vs 0.43 ok. 4/5 temperatures on the line.
- Post hoc: both misses (beta .95 and tau .03) are high per-step-gain regimes (a fast teacher, or a cold teacher with
  gain 1/tau_t). Both shift the boundary to the STRICTER side. Hypothesis for batch 4: a discrete-time (Jury)
  version of B2 predicts both. Alternative: at low tau_t and low beta, nproto keeps rising with x well past the
  boundary, so a binary label is fuzzy (tau .03: 17, 55, 167 at x = 1.75, 3, 5).

L, 100 epochs (beta .996, tau .04).
| x    | nproto (ep 20 -> 100) | kNN   | linear probe |
|------|-----------------------|-------|--------------|
| 1.25 | 61 -> 61 (flat)       | .638  | .706         |
| 2.5  | 333 -> 342            | .659  | .714         |
- L1 HOLDS, all parts. x = 1.25 stays partial (61 < 150 and < 0.5 x 342), with no drift at all from ep ~20 to 100.
  kNN and linear probe are both lower. Partial collapse below x* is a persistent state, not slow convergence.
- Caveat for the paper: the downstream cost is SMALL (-2.1 kNN, -0.8 linear probe at 100 ep). Usage-level partial
  collapse wastes prototypes but barely hurts the representation. Severe accuracy loss needs dominant collapse, at
  smaller x. Frame the practical stakes honestly.

Exploratory:
- The linear probe tracks kNN: healthy 20-30 ep runs give .61-.65, uniform/collapsed ones .41-.53.
- uniqW is 4096 (no weight duplication) in every A run (tau_t >= .05), and 168-2475 in the F/W/L runs. This matches B2:
  weight duplication is a low-tau_t property.

## B4: Batch 4 (Kaggle dino-batch4a and dino-batch4b, run in parallel). PRE-REGISTERED before launch, 2026-12-05.
Script kaggle_dino_b4.py (PART A/B). 62 runs, about 330 epochs per GPU on 4 GPUs. ResNet-18/CIFAR-10, tau_s 0.1, smin 0.4,
default augmentation, constant tau_t, batch 256, K 4096, unless stated. A CPU dry run passed for the kick, K 65536,
batch 512 and SK tau .02 paths.

Before launch, on paper: the discrete-time hypothesis for the B3 misses is REJECTED. In the exact discrete 3-state map
(disc_check.py), discretisation moves x* only from 1.5 to 1.58 at beta .95 and from 2.33 to 2.36 at tau .03. The
observed shifts are at least (1.75, 2.5] and (3, 5]. The misses come from outside the linear model (nonlinearity,
or what the health criterion measures).
Dropped: the weight-decay test (Corollary A1). The prototype and feature heads are normalised, so weight decay acts
mainly as an effective learning-rate change, not as leakage. A1 makes no clean prediction for this architecture.

Health rule as B3 (D, then U if Hind > 0.8, then H if nproto >= N0, else P). PRIMARY N0 is relative: 0.4 x the seed-0
reference run at the same (beta, tau_t, K, batch). The reference is the largest healthy x in B1-B4:
- tau .04: 353 / 426 / 501 at beta .99 / .996 / .999.
- tau .05: 458. tau .06: 808 / 660 at beta .99 / .996. tau .07: 1016. tau .03: 167.
- beta .95: 121. beta .97: 160.
- K: the same-K x=4 run. Batch 512: BS512_none.
SECONDARY: absolute N0 = 150, reported for ResNet-18/CIFAR-10.

S, seeds on boundary-adjacent cells (3 seeds per cell with B1-B3):
- S1: the 3-seed majority label matches the side of x* = tau_s/tau_t - 1 in every cell:
  - tau .04 (beta .99/.996/.999): x 1.25 P, x 1.75 H. LOW confidence at beta .996, where seed 0 = 160 < N0 170.
  - tau .05: x .75 P, x 1.25 H.
  - tau .06 (beta .99/.996): x .4 P, x .85 H.
  - tau .07: x .25 P, x .6 H.
- S2 (replication of the B3 misses; no theory prediction for the location):
  - beta .95 x 1.75 and tau .03 x 3.0 each fail in at least 2/3 seeds.
  - beta .95 x 2.0 and tau .03 x 4.0 narrow the brackets. They are exploratory.

KICK, centre perturbation c <- c + 0.4*tau_t*d at epoch 10. d is a random +-1 pattern on the 256 most-used
prototypes. Record d.c and d.v (v = batch-mean teacher logit) per step.
Prediction from the reduced common block (quasi-steady student u = r(v - c), r = tau_s/tau_t):
  y_c(t)/delta is a damped oscillation with rate sigma = kappa(x - x*)/2 and frequency
  omega = kappa*sqrt(4x - (x - x*)^2)/2 (kick_pred.py).
| run (kappa, tau_t, x) | sigma/kappa | omega/kappa | first zero (steps) | min y_c/delta |
|-----------------------|-------------|-------------|--------------------|---------------|
| .01, .04, 2.0         | 0.25        | 1.39        | 48                 | -1.11         |
| .01, .04, 2.5         | 0.50        | 1.50        | 42                 | -0.86         |
| .01, .04, 3.0         | 0.75        | 1.56        | 38                 | -0.70         |
| .01, .04, 4.0         | 1.25        | 1.56        | 32                 | -0.52         |
| .01, .04, 6.0         | 2.25        | 0.97        | 25                 | -0.35         |
| .01, .06, 1.0         | 0.17        | 0.99        | 88                 | -0.89         |
| .01, .06, 2.0         | 0.67        | 1.25        | 59                 | -0.49         |
| .004, .04, 2.5        | 0.50        | 1.50        | 107                | -0.85         |
| .004, .04, 4.0        | 1.25        | 1.56        | 82                 | -0.51         |
Fit (fixed in advance): baseline = mean of the 200 pre-kick steps. Fit y(t) = e^{-sigma t}(A cos wt + B sin wt) to the
5-step bins over the whole post-kick window, by grid search on (sigma, omega) with least squares for A and B.
- K1 (signature): every kick run undershoots (min y_c <= -0.25 delta), within 300 steps at kappa .01 and 600 at .004.
  A centre relaxing toward a fixed teacher would decay monotonically with no undershoot.
- K2 (rate law, beta .99, tau .04, 5 runs): fitted sigma rises with x. A linear fit sigma vs x crosses zero at
  x0 in [1.0, 2.0] (x* 1.5), with slope/kappa in [0.33, 0.75] (0.5).
- K3 (the zero moves with tau_t): at tau .06, the line through x = 1 and 2 crosses zero at x0 in [0.3, 1.0] (x* .67).
- K4 (kappa scaling): at beta .996, sigma/kappa at x 2.5 and 4 is within a factor 1.5 of the beta .99 value at the same x.
- K5 (secondary): fitted omega/kappa is within a factor 1.5 of the table, for x <= 4.

K, prototype count (beta .996, tau .04, K in {1024, 16384, 65536}, x in {1.25, 2.5, 4}):
- KK: x* does not depend on K. At each K, x 1.25 fails and x 2.5 and 4 are healthy (9/9).

B, batch-size EMA scaling (batch 512, lr x sqrt2, base beta .996 / m .99 / x 2.5 at batch 256):
  Theory: x is a per-step ratio. Scaling beta -> beta^2 alone halves x (x' = 1.25 < 1.5). Scaling m -> m^2 too keeps it
  (x' = 2.49).
- BS1: BS512_betaonly fails in both seeds.
- BS2: BS512_both is healthy in both seeds. BS512_none is healthy (x unchanged per step).
- Practical reading: when batch-scaling DINO's teacher EMA, the centring momentum must be scaled with it.

SK at low tau_t (Corollary C: Sinkhorn removes the lower edge):
- SKL: SK at tau_t .02 and .03, beta .99 and .996, is healthy in 4/4 (not uniform; nproto >= 150). Centring at tau .03
  needs x > 3.
uniqW, kNN and the linear probe are exploratory.

### B4 results (dino-batch4a and dino-batch4b, 20:58-~01:50 UTC; 62/62 runs finished, 0 FAILED; logs kaggle_b4a/b_stdout.txt)
Primary rule: relative N0. Absolute N0 = 150 is given where it differs.

S1, seeds (seed 0 from B1-B3, seeds 1-2 new). Cells show nproto per seed and the majority label.
| tau_t (x*) | beta     | below x*                       | above x*                                    |
|------------|----------|--------------------------------|---------------------------------------------|
| .04 (1.5)  | .99      | x1.25: 35, 46, 53 -> P         | x1.75: 162, 189, 171 -> H (N0 141)          |
| .04 (1.5)  | .996     | x1.25: 64, 77, 55 -> P         | x1.75: 160, 209, 184 -> H (N0 170; seed 0 P)|
| .04 (1.5)  | .999     | x1.25: 89, 65, 64 -> P         | x1.75: 224, 265, 208 -> H (N0 200)          |
| .05 (1.0)  | .996     | x0.75: 79, 91, 87 -> P         | x1.25: 458, 510, 485 -> H (N0 183)          |
| .06 (0.67) | .99      | x0.4: 20, 37, 59 -> P          | x0.85: 780, 756, 826 -> H (N0 323)          |
| .06 (0.67) | .996     | x0.4: 116, 106, 118 -> P       | x0.85: 525, 568, 580 -> H (N0 264)          |
| .07 (0.43) | .99      | x0.25: 60, 70, 67 -> P         | x0.6: 978, 1061, 1044 -> H (N0 406)         |
- S1 HOLDS: 16/16 cells by majority. By run, 47/48 under the relative rule and 48/48 under the absolute rule.
- The ~2x nproto gap between neighbouring cells is far larger than the seed spread.

S2, replicating the B3 misses:
- beta .95: x1.75 gives 33, 35, 36, so P in 3/3 (N0 48). The deviation is REAL.
  - New points: x2.0 H(66); x2.5 gives 103, 110, 110 (H); x4 seed 1 gives 177.
  - Boundary in (1.75, 2.0], against a predicted 1.5.
- beta .97: x1.25 seed 1 P(25); x1.75 seed 1 H(71). On the line again.
- tau .03: x3.0 gives 55, 74, 78 against N0 67, so H in 2/3. The B3 miss DOES NOT replicate (it was seed 0).
  - x4.0 is H(139) and x5 seed 1 is H(198).
  - With seeds, the tau .03 boundary is in (1.75, 3.0], which contains 2.33.
  - Under the absolute rule every tau .03 run below x5 fails, because counts are low at cold tau_t. This is a further
    reason for the relative rule.
- S2 scores 1/2 as written (beta .95 replicates; tau .03 does not). Both outcomes favour the theory: the line now holds at
  all five temperatures (.03-.07), and the only deviation is the fast teacher (beta .95, kappa .05).

KK, prototype count: 9/9 HOLDS. N0 = 78 / 326 / 526 at K 1024 / 16384 / 65536.
- K1024: x1.25 P(42), x2.5 H(157), x4 H(195).
- K16384: x1.25 P(86), x2.5 H(685), x4 H(816).
- K65536: x1.25 P(112), x2.5 H(1150), x4 H(1315).
- x* does not depend on K over a 64x range. Healthy nproto scales with K; the eval batch of 2048 caps it.

BS, batch-size EMA scaling: HOLDS, 5/5 runs.
| run (batch 512)       | x per step | nproto     | kNN        | linear     |
|-----------------------|------------|------------|------------|------------|
| beta^2 only (2 seeds) | 1.25       | P(42), P(32) | .456, .473 | .568, .570 |
| beta^2 and m^2        | 2.49       | H(321), H(364) | .490, .525 | .594, .613 |
| neither               | 2.5        | H(324)     | .507       | .597       |
- Scaling only the teacher EMA collapses the head (8-10x fewer prototypes), as predicted, at a cost of 3-5 points kNN
  and 3-4 points linear probe.
- Practical rule: scale the centring momentum with the teacher momentum (m -> m^k when beta -> beta^k).

SKL, Sinkhorn at low tau_t: 4/4 HOLDS. tau .02: 1505, 1549; tau .03: 1570, 1568. Hind .16-.25.
- SK removes the lower edge of the window, as Corollary C says.
- kNN .559-.583 and linear .641-.662 are the best in B4. This is not matched for other settings and is not a claim.

KICK, centre perturbation: FAILS quantitatively. The qualitative signature holds.
| run (kappa, tau, x) | min y_c (step)     | pred min (step) | fitted sigma/kappa (pred) | final offset |
|---------------------|--------------------|-----------------|---------------------------|--------------|
| .01, .04, 2.0       | -0.24 (222)        | -1.11 (~150)    | 0.82 (0.25)               | -0.08        |
| .01, .04, 2.5       | -0.35 (192)        | -0.86           | 0.78 (0.50)               | -0.02        |
| .01, .04, 3.0       | -0.18 (162)        | -0.70           | 1.09 (0.75)               | 0.01         |
| .01, .04, 4.0       | -0.18 (167)        | -0.52           | 1.19 (1.25)               | +0.11        |
| .01, .04, 6.0       | -0.14 (152)        | -0.35           | 1.01 (2.25)               | -0.01        |
| .01, .06, 1.0       | -1.15 (352)        | -0.89           | 0.38 (0.17)               | -0.28        |
| .01, .06, 2.0       | -0.43 (217)        | -0.49           | 0.55 (0.67)               | -0.12        |
| .004, .04, 2.5      | -0.38 (382)        | -0.85           | 0.65 (0.50)               | +0.19        |
| .004, .04, 4.0      | -0.38 (302)        | -0.51           | 0.70 (1.25)               | -0.17        |
- K1: 5/9 as written. Every run undershoots (9/9), so the teacher does push back. But the undershoot is shallower than
  predicted (about 1/3 of the predicted depth at tau .04) and reaches -0.25 delta in only 5/9 runs.
- K2 FAILS: sigma/kappa is roughly flat in x (0.8-1.2), not linear with a zero at 1.5.
- K3 FAILS: the tau .06 zero extrapolates to a negative x.
- K4: 1/2.
- K5 FAILS: most fits are overdamped.
- Post-hoc 3-state fits (free gain g and student speed a) give scattered g = 1.15-3.95 with poor R2 in several runs.
- The fast phase is exactly the centre's own EMA (c -> v at rate x*kappa, checked by eye), so it is uninformative.
- Several traces settle at a NONZERO offset (up to +-0.2 delta). The kick moves the trained network to a nearby
  equilibrium: there are neutral directions (prototype re-assignment) that the reduced model does not have.
- Reading: Theorem B linearises around the near-uniform state, where onset is decided (failures are fixed by
  ep ~5). The kick probed the trained, clustered state, where the softmax is saturated and only ~300 prototypes are
  active. This is THEORY "not done" item 1. The pre-registration overreached the theorem's regime. For the paper:
  - claim the onset boundary and the escape-rate law (A4);
  - do NOT claim the reduced model describes local relaxation at the trained state;
  - report the kick result as a limitation, with the qualitative undershoot.

## B5: Batch 5 (Kaggle dino-batch5a and dino-batch5b). PRE-REGISTERED before launch, 2026-12-06.
Script kaggle_dino_b5.py (PART A/B): 16 runs, about 240 epoch-equivalents per GPU on 4 GPUs. A CPU dry run passed for
the recipe, multi-crop, ViT-Tiny/8 and Tiny-ImageNet paths, plus the Tiny-ImageNet parser on a fake Stanford layout.
Infra: Kaggle dataset attach is still ignored (probe-data-5). The Stanford Tiny-ImageNet mirror runs at ~5 MB/s, and
Hugging Face parquet is the fallback. The CIFAR download takes ~10 min per session.
Health rule as B4: relative N0 = 0.4 x a reference run in the same block (given below). Absolute 150 is reported too.

R, the standard DINO recipe (CIFAR-10, ResNet-18, 100 ep). 2 global crops (32 px, scale .4-1) plus 6 local crops
(16 px, scale .05-.4). beta cosine .996 -> 1. tau_t linear .04 -> .07 over 30 ep. lr warm-up 2 ep, then cosine.
wd cosine .04 -> .4. Only the centring momentum m varies: m in {0.9, 0.99, 0.996, 0.999}, so x0 = 25, 2.5, 1.0, 0.25
at the start (x*(0) = 1.5). Reference: R_m0.9.
Along the schedule, x(t) = x0 / ((1 + cos(pi t/T))/2) rises, and x*(t) = tau_s/tau_t(t) - 1 falls to 0.43 by ep 30.
So m .996 becomes stable by ~ep 10 and m .999 by ~ep 45.
- R1: m .9 and .99 are healthy. m .999 fails (DINO App. D reports collapse at m .999).
- R2 (the m-beta condition under the real recipe; the HYSTERESIS test): m .996 (x0 1.0) fails at onset and STAYS
  partial at ep 100 (nproto < 0.4 x R_m0.9), although the loop becomes stable after ~ep 10. LOW confidence: B3 L1
  showed persistence at constant settings, but recovery once the condition is met is untested.
  If m .996 recovers, onset failure is transient under schedules. Report that as a scope caveat.
- R3: kNN and linear probe are ordered m .9 ~ .99 > .996 > .999.
- Default recipe (m .9): x(t) >= 25 >> x*(t) <= 1.5 and tau_t <= .07 < rho*tau_s (~.09) at all times, so it is inside
  the window throughout. Computed, not tested.

T, Tiny-ImageNet (100k images, 64 px, 200 classes), ViT-Tiny/8 (64 tokens), K 4096, constant tau_t, smin .4, beta .996.
- T1 (phase diagram, tau .04, x* 1.5, 15 ep): x .75 and 1.25 fail, x 2.5 and 4 are healthy. x 1.25 and 2.5 have 2 seeds.
  Reference: T_PD_x4.0.
- T2 (tau_t shift, tau .06, x* .67, 15 ep): x .4 fails; x .85 and 2.5 are healthy. Reference: T_t0.06_x2.5.
- T3 (uniform threshold, m .9, 20 ep): tau .06 escapes (Hind < .9), tau .10 does not, tau .08 is open. The bracket
  overlaps [rho_init_z, rho_end_z] x tau_s measured in the same runs.
kNN (k=20 on 20k train) and the linear probe (all 100k) are exploratory.

## BASELINES (post hoc analyses of the logs from R to B5a; not pre-registered; script baselines.py, output baselines_out.txt)
(1) Rules for the uniform-collapse threshold, scored on 48 constant-tau_t runs with m .9. Outcome = escape (Hind < .9
within the run's budget). Settings: ResNet/ViT, CIFAR-10/100, Tiny-ImageNet, smin .4/.14, strong/weak augmentation,
tau_s .05/.1/.2, centring and SK.
| rule                                   | correct | misses come from                                     |
|----------------------------------------|---------|------------------------------------------------------|
| DINO heuristic: tau_t <= 0.06          | 35/48   | ignores tau_s (S block) and the setting               |
| naive ratio: tau_t < tau_s (rho = 1)   | 40/48   | near-threshold runs; strong augmentation              |
| Theorem A, rho_init_z x tau_s          | 35/48   | predicts thresholds too low                           |
| Theorem A, rho_end_z x tau_s           | 40/48   | the same 8 runs as the naive rule                     |
| Theorem A as an interval               | 28/29 outside the interval; 19/48 runs fall inside it (undecided) |
- HONEST READING. A point prediction from Theorem A is NOT better than the naive ratio rule. rho_end_z is 0.91-0.98
  everywhere, so rho_end x tau_s is about tau_s. The useful content of Theorem A over folklore:
  - the threshold is a RATIO tau_t/tau_s, not a fixed temperature. The DINO "0.06" heuristic fails on the tau_s sweep;
  - it sits slightly below 1 and is lowered by augmentation that decorrelates views (strong augmentation:
    (0.065, 0.08] vs 0.10);
  - the ratio rule is Theorem A's upper bound (rho <= 1).
  No point estimate tested predicts the strong-augmentation threshold. A run stuck at uniform keeps a low rho (A_strong
  .08/.09 end with rho_z .66/.21), so the relevant rho is state-dependent. Paper: present Theorem A as explaining the
  ratio law and the direction of the augmentation effect, with an interval prediction. Do not claim point accuracy
  over tau_t < tau_s.

(2) Our zero-training m-beta formula (healthy iff x > x*) against early-training diagnostics. 131 centring runs from
R to B4 with the final label under the relative-N0 rule. The diagnostics are a single-feature threshold classifier on
epoch-k statistics. The threshold is fit IN-SAMPLE (optimistic for the baseline); leave-one-out (LOO) is also given.
| subset                          | formula (0 ep) | best diagnostic, ep 1 / 2 / 3 / 5 (LOO)    | best at ep 10 (LOO) |
|---------------------------------|----------------|--------------------------------------------|---------------------|
| all (n=131)                     | 0.95           | 0.86 / 0.83 / 0.85 / 0.89                  | 0.94 (nproto)       |
| in scope, beta >= .97 (n=121)   | 0.98           | 0.88 / 0.83 / 0.86 / 0.86                  | 0.93 (nproto)       |
| near boundary, in scope (n=61)  | 0.95           | 0.77 / 0.79 / 0.80 / 0.87                  | 0.89 (Hmean)        |
- The parameter-free formula, with no training, beats every single early diagnostic (nproto, usage entropy Hmean,
  sample entropy Hind, top share, nproto/reference) up to epoch 10, i.e. half the run. That includes in-sample-fitted
  thresholds. The gap is largest near the boundary (0.95 vs <= 0.80 through epoch 3).
- Caveats: only single features were tested (a multi-feature classifier would do better); final labels are at ep 20-30,
  so epoch 10 is already half-way; the m-beta formula covers only this instability.
- Paper use: "the formula gives the verdict before training starts, more accurately than monitoring the first half of
  training".

### B5 results (dino-batch5a 07:10-~11:15; part B stalled in the queue three times (5b, 5b2, 5b3 cancelled), and ran as
dino-batch5b4 12:25-~16:40 UTC; 16/16 runs finished, 0 FAILED; logs kaggle_b5a/b_stdout.txt)
Infra: CIFAR download 842 s / 1267 s per session. Tiny-ImageNet from Stanford in ~21 s, prepared in ~50 s.

R, the standard DINO recipe (CIFAR-10, ResNet-18, 100 ep). N0 = 0.4 x R_m0.9 = 400.
| m     | x0   | predicted stable from | nproto ep1 -> 100      | top at ep1 | kNN  | linear | label (rel / abs)   |
|-------|------|-----------------------|------------------------|------------|------|--------|---------------------|
| 0.9   | 25   | start                 | 334 -> 1001            | .13        | .812 | .856   | H / H               |
| 0.99  | 2.5  | start                 | 28 -> 1024             | .29        | .813 | .853   | H / H               |
| 0.996 | 1.0  | ep 9.5                | 1 -> 906               | 1.00       | .782 | .828   | H / H               |
| 0.999 | 0.25 | ep 44.7               | 1 (ep 1-24) -> 382     | 1.00       | .698 | .763   | P (382 < 400) / H   |
- R1 HOLDS under the primary rule, narrowly. m .9 and .99 are healthy; m .999 is partial at 382 vs 400 (healthy under
  the absolute rule). Its accuracy cost is large: -11 kNN, -9 linear.
- R2 (persistence; the hysteresis test) FAILS. m .996 collapsed at onset (dominant, top 1.00 at ep 1-2) and then
  RECOVERED to 906 prototypes.
- POST HOC, but timed against the stability crossover computed in the pre-registration (x(t) > x*(t) under the
  beta and tau_t schedules):
  - m .996: predicted stable from ep 9.5. Usage grows steadily from ep ~10-13 (13 -> 47 between ep 9 and 13);
    top < .9 from ep 3.
  - m .999: predicted stable from ep 44.7. Dominant collapse (1 prototype, top 1.00) through ep ~24; top falls to
    ~.3-.45 from ep 28; sustained growth from ep ~44-48 (11 at ep 44 -> 70 at ep 60 -> 382).
  - The recovery tracks the predicted crossover within a few epochs, in both runs, 35 epochs apart.
- Combined with B3 L1 (partial collapse is flat for 100 ep while x < x* holds throughout), the reading is:
  - NO hysteresis at this scale. The collapsed state is held by the instability itself, and training recovers once the
    condition holds.
  - The lost epochs still cost accuracy at ep 100: -3 kNN (m .996), -11 kNN (m .999).
  - So the condition acts instantaneously along a schedule. This is a dynamic confirmation of the boundary, stronger
    than a static one.
- R3 HOLDS: kNN .812 ~ .813 > .782 > .698; linear .856 ~ .853 > .828 > .763.
- Our recipe gives 81% kNN and 86% linear at 100 ep, so the implementation is sane for 100 ep.

T, Tiny-ImageNet with ViT-Tiny/8.
- T1: 6/6 HOLDS (N0 = 0.4 x 613 = 245). x .75 P(10); x 1.25 P(94), P(88); x 2.5 H(493), H(478); x 4 H(613).
- T2: 3/3 HOLDS (N0 = 0.4 x 882 = 353). x .4 P(85); x .85 H(753); x 2.5 H(882).
- T3 HOLDS. tau .06 escapes at ep 2 and .08 at ep 12; .10 does not escape (Hind 1.00). The bracket (.08, .10] overlaps
  [.079, .096].
- kNN/linear are low (.03-.07 / .12-.21; 200 classes, 15-20 ep ViT-Tiny) but ordered healthy > partial > collapsed.

Baselines re-run with B5 (Tiny phase-diagram runs added to part 2; T_RA_t0.1 added to part 1):
- (1) Point rules: naive 41/49, rho_end 41/49, DINO 0.06 heuristic 36/49. Interval rule 29/30 outside, with 19
  undecided. Unchanged conclusion.
- (2) 140 runs. Formula: 0.96 (all), 0.98 (in scope, n=130), 0.95 (near boundary, n=64).
  - Best single early diagnostic (LOO): <= 0.86 through epoch 5 in scope, 0.92 at epoch 10.
  - Near the boundary: <= 0.78 through epoch 3, 0.88 at epochs 5-10.

## B6: Batch 6 (Kaggle dino-batch6a and dino-batch6b). PRE-REGISTERED before launch, 2026-12-06.
Script kaggle_dino_b6.py (PART A/B): 7 runs, all using the standard recipe of B5 (CIFAR-10, ResNet-18, 100 ep,
multi-crop, beta cosine -> 1, tau_t .04 -> .07 over 30 ep, cosine lr/wd). New: gradient accumulation ("micro") with
one optimizer, EMA and centre step per full batch. A CPU dry run passed, including the micro-batch path.

RT, the recovery-timing law. From B5: under the schedules, a run with x0 < x*(0) collapses at onset and recovers when
x(t) first exceeds x*(t). Predicted crossover epochs t_c:
- m .996: 9.5. m .997: 15.6. m .998: 23.5. m .999: 44.7.
Operational onset, fixed now: the first epoch from which nproto >= 20 at every later epoch. B5 seed 0 (post hoc):
m .996 onset 10 (t_c 9.5); m .999 onset 48 (t_c 44.7).
- RT1: for R_m0.997, R_m0.998 (new m), R_m0.996_seed1 and R_m0.999_seed1, the onset lies in [t_c - 2, t_c + 6].
- RT2: every one of these runs collapses at onset (top >= .9 or nproto < 20 at ep 1-3) and ends healthy or nearly so,
  with nproto >= 0.3 x the m .9 reference.
- RT3: final kNN decreases with t_c (later recovery costs more):
  .9_seed1 >= .996_seed1 > .997 > .998 > .999_seed1. Ties within 0.01 count as consistent.
- R_m0.9_seed1 is the healthy reference: no collapse, nproto >= 400 at ep 100.

KB, a 32x batch scale-up at DINO's default m. Base: batch 64, beta .996, m .9 (x0 = 25, safe). Scale to batch 2048
(kappa 32; micro-batches of 512; lr x sqrt(8) relative to our batch-256 lr).
- Busbridge et al.'s EMA rule scales the teacher (beta -> .996^32 = .8796) and leaves the centre at .9, as in their
  DINO setup. Then x0 = 0.83 < x*(0) = 1.5. Predicted: collapse at onset and recovery near t_c = 13.5.
- Our rule also scales the centre (m -> .9^32 = .034). Then x0 = 8.0: healthy throughout.
- KB1: KB32_emarule collapses at onset (top >= .9 or nproto < 20 at ep 1-3). Its recovery onset lies in [11.5, 19.5].
- KB2: KB32_ours never collapses (nproto >= 20 from ep 3 on).
- KB3: at ep 100, KB32_ours has higher kNN and linear-probe accuracy than KB32_emarule.

## B7: Batch 7 (Kaggle dino-batch7, one session). PRE-REGISTERED before launch, 2026-12-06.
Context: B6a showed that the 32x scale-up under Busbridge et al.'s EMA rule (teacher scaled, centre fixed at .9)
collapsed PERMANENTLY (kNN .301). With the centre scaled too it was healthy (kNN .834). Collapse was predicted;
permanence was not.
Script kaggle_dino_b7.py: 5 runs, standard recipe (as B5/B6), 100 ep. Base (batch 64, beta .996, m .9) is scaled by
kappa to batch 64*kappa, with micro-batches of 512 and lr x sqrt(batch/256). New infra: CIFAR-10 from the HF parquet
mirror, verified (shape and 5000/1000 per class), with a fallback to the slow torchvision download. CPU dry run passed.
| run                          | kappa | beta0  | kappa0 = 1-beta0 | x0   | prediction                                   |
|------------------------------|-------|--------|------------------|------|----------------------------------------------|
| KB8_emarule_m0.9             | 8     | .9684  | .032 (scope edge)| 3.17 | HEALTHY: no collapse at onset, kNN >= .78     |
| KB16_emarule_m0.9            | 16    | .9379  | .062 (outside)   | 1.61 | COLLAPSE at onset, LOW confidence (see below) |
| KB24_emarule_m0.9            | 24    | .9083  | .092 (outside)   | 1.09 | COLLAPSE at onset                            |
| KB32_emarule_m0.9_seed1      | 32    | .8796  | .120 (outside)   | 0.83 | COLLAPSE at onset; replicates seed 0         |
| KB32_ours_m0.9pow32_seed1    | 32    | .8796  | .120             | 8.02 | HEALTHY; kNN >= KB32_emarule_seed1 + .20      |
- Collapse at onset means top >= .9 or nproto < 20 at some epoch in 1-3. Healthy means nproto >= 20 from ep 3 on and
  final nproto >= 400.
- KB16 margin: the in-scope theory gives x* = 1.5 < 1.61, so marginally stable. But at kappa .05 (B3/B4, beta .95)
  the observed boundary had already moved up to (1.75, 2.0], and kappa0 = .062 is beyond that. Prediction: collapse,
  LOW confidence.
- KB1': the existing rule's breaking point lies in (8, 24] at default DINO settings. The in-scope formula alone would
  put it near kappa ~17.
- KB-perm (exploratory, no confidence claimed): the kappa 24/32 emarule runs do NOT recover by ep 100 (final kNN < .5),
  as seed 0 did not. Hypothesis: feature collapse (rho_end_z << .9) prevents recovery after the loop becomes stable.
  Record rho_end_z.

### B6 results (dino-batch6a and 6b, 17:10-~21:40 UTC; 7/7 runs finished, 0 FAILED; logs kaggle_b6a/b_stdout.txt)
Infra: the CIFAR download took 2766 s / 2725 s (~46 min per session). This motivated the HF mirror in B7.

RT, the recovery-timing law (recipe, 100 ep). Onset = first epoch from which nproto >= 20 for good.
Window = [t_c - 2, t_c + 6].
| run              | t_c  | onset | in window? | left dominance (top < .9) | final nproto | kNN  | linear |
|------------------|------|-------|------------|---------------------------|--------------|------|--------|
| R_m0.9_seed1     | -    | 1     | -          | never dominant            | 1058         | .818 | .854   |
| R_m0.996_seed1   | 9.5  | 9     | yes        | early                     | 959          | .807 | .841   |
| R_m0.997         | 15.6 | 19    | yes        | ep 8                      | 677          | .725 | .787   |
| R_m0.998         | 23.5 | 31    | NO (+7.5)  | ep 13                     | 499          | .753 | .801   |
| R_m0.999_seed1   | 44.7 | 46    | yes        | ~ep 25                    | 345          | .711 | .766   |
| (B5) R_m0.996    | 9.5  | 10    | (post hoc) | ep 3                      | 906          | .782 | .828   |
| (B5) R_m0.999    | 44.7 | 48    | (post hoc) | ~ep 28                    | 382          | .698 | .763   |
- RT1: 3/4. The miss, m .998, reached 17 prototypes at ep 23 (t_c 23.5), dipped to 10-14 for ep 26-30, then grew from
  ep 31. A near-onset at the crossover, but a miss under the fixed definition.
- Over all 6 recovering runs, the onset lag behind t_c is +0.5, -0.5, +3.4, +7.5, +3.3, +1.3 epochs, over t_c from
  9.5 to 44.7. The onset is never earlier than t_c - 0.5. The timing law holds in rank and to within a few epochs.
- RT2 HOLDS, 4/4: every run collapses at onset (top 1.00, 1-2 prototypes), and all end >= 0.3 x 1058.
- RT3 FAILS on one pair: kNN m .997 (.725) < .998 (.753), beyond the 0.01 tie. Otherwise monotone: .818 > .807 > ... > .711.
  Single seeds, so the .997/.998 inversion may be noise.
- New observation, not predicted: leaving DOMINANT collapse (top < .9) happens well BEFORE t_c in every run
  (ep 3-28). Probably the tau_t warm-up softening the targets. Prototype USAGE growth is what tracks the m-beta
  crossover. The two collapse coordinates come apart.
- Seed replication: m .996 kNN .807 vs .782; m .999 .711 vs .698; onsets 9 vs 10 and 46 vs 48.

KB, the 32x scale-up at default m (batch 64 -> 2048):
| run                    | x0   | onset collapse | recovery           | final nproto (top) | rho_end_z | kNN  | linear |
|------------------------|------|----------------|--------------------|--------------------|-----------|------|--------|
| KB32_emarule_m0.9      | 0.83 | yes (1, 1.00)  | NEVER (t_c 13.5)   | 2 (.81)            | .366      | .301 | .298   |
| KB32_ours_m0.9pow32    | 8.02 | no             | -                  | 906 (.02)          | .981      | .834 | .859   |
- KB1: collapse at onset HOLDS; the predicted recovery near ep 13.5 FAILS (permanent dominant collapse).
- KB2 HOLDS. KB3 HOLDS, by a wide margin: +53 kNN, +56 linear.
- Reading: the existing EMA rule (teacher scaled, centre fixed, as in Busbridge et al.'s DINO setup) destroys DINO at
  a 32x scale-up from default settings. Scaling the centre too (m -> m^kappa) gives a healthy run that beats the
  batch-256 recipe (.834 vs .812).
- The theory predicted the collapse, not its permanence. kappa0 = .12 is far outside the scope (<= .03), and the
  features collapsed (rho_end_z .37 vs ~.98). Hypothesis: recovery needs intact features. In the m .996-.999 runs,
  kappa0 = .004 and features were preserved.
- B7 tests the breaking point and replicates this pair.

## B8 (PLANNED, deferred until after the Kaggle quota reset on 2026-12-12; not yet pre-registered)
ImageNet-100 (HF clane9/imagenet-100: ungated, 126,689 train / 5,000 val, short side 160, 8.4 GB parquet). A Kaggle
probe measured ~47 MB/s download and ~1.5 s per 1000 images to decode and resize, so ~5 min of data prep per session.
Model: ViT-S, patch 12 at 96 px (64 tokens), K 4096, 12 ep (~5,900 steps). Estimated ~11-12 min/epoch on a T4 and
~2.3 h per run.
Runs:
- tau .04, beta .996: x in {0.75, 1.25, 2.5, 4}, plus seed 1 at 1.25 and 2.5.
- tau .06: x in {0.4, 0.85, 2.5}.
That is 9 runs, ~22 GPU-h, ~11 session-hours over 2 parallel sessions.
Also pending: dino-batch7 (queued since 21:36 UTC 2026-12-06; pre-registered above).

### B7 results (dino-batch7: queued 21:36 UTC 2026-12-06, ran overnight, COMPLETE by 2026-12-07; 5/5 runs finished;
log kaggle_b7_stdout.txt)
Infra: CIFAR-10 came from the HF mirror, verified, in 15 s (vs ~46 min before). Two runs ended early because the loss
went non-finite (NaN). The worker stops a run on a non-finite loss, then evaluates the model as it is.
| run                        | kappa | x0   | ep 1-6 nproto (top)                    | ran to | final nproto (top) | rho_end_z | kNN  | linear |
|----------------------------|-------|------|----------------------------------------|--------|--------------------|-----------|------|--------|
| KB8_emarule_m0.9           | 8     | 3.17 | 20(.34) 29 54 99 157 165               | 100    | 860 (.02)          | .978      | .858 | .879   |
| KB16_emarule_m0.9          | 16    | 1.61 | 2(.62) 2(.63) 3(.48) 4 5 4             | 100    | 678 (.03)          | .974      | .810 | .842   |
| KB24_emarule_m0.9          | 24    | 1.09 | 3(.96) 1(1.0) 1 1 1                    | 5, NaN | 1 (1.00)           | .497      | .283 | .273   |
| KB32_emarule_m0.9_seed1    | 32    | 0.83 | 1(1.0) 1 1 1 1 3(.91)                  | 6, NaN | 3 (.91)            | .332      | .301 | .224   |
| KB32_ours_m0.9pow32_seed1  | 32    | 8.02 | 8(.45) 5(.45) 26(.49) 16(.46) 32 26    | 100    | 855 (.02)          | .982      | .836 | .863   |
- KB8 HEALTHY: holds (kNN .858 >= .78; the best kNN of any run).
- KB16 COLLAPSE AT ONSET (LOW confidence): holds. 2-13 prototypes in use for ep 1-12 (partial, top .4-.6), then
  recovery from ep 13 to 678 prototypes, kNN .810.
  - The in-scope formula (x* = 1.5 < 1.61) said marginally stable. The fast-teacher shift seen at beta .95 predicted
    the collapse.
- KB24 and KB32_emarule_seed1: COLLAPSE AT ONSET holds. Both are in dominant collapse (1 prototype, top 1.00) and
  hit NaN at ep 6-7.
- KB32_ours_seed1: final healthy (855 >= 400), and kNN .836 vs .301 (+.53 >= .20) holds. BUT the pre-registered
  "nproto >= 20 from ep 3 on" FAILS by the letter: ep 4 had 16 prototypes.
  - Flaw in the definition: healthy runs also have few used prototypes in ep 1-4 while still near uniform
    (top <= .5). R_m0.99 had 9 at ep 3, and KB32_ours seed 0 had 9-10 at ep 1-2.
  - The top share separates the two cleanly: collapsed runs have top >= .96, healthy runs top <= .5.
  - Post hoc: use top >= .9 for "dominant collapse" in future scoring.
- KB1' (breaking point in (8, 24]): holds, and narrower than stated. The existing rule is fine at 8x and collapses at
  onset at 16x. The in-scope formula alone would put the break near ~17x; the observed break is in (8, 16], consistent
  with the fast-teacher correction (kappa0 at 16x is .062).
- KB-perm: holds by the letter (final kNN .283 / .301 < .5), but both runs went NaN at ep 6-7, so whether they would
  recover was not observed. Seed 0 of 32x (B6) ran 100 ep and stayed at 2 prototypes.
- Practical summary (existing EMA rule, centre fixed at .9, DINO recipe, CIFAR-10):
  - 8x: fine (kNN .858).
  - 16x: 12 epochs of partial collapse, then recovery (.810).
  - 24x and 32x: catastrophic in 3/3 runs (stuck in dominant collapse, or NaN; kNN .28-.30).
  - Our rule at 32x: healthy in 2/2 seeds (.834, .836).

## B8: Batch 8, ImageNet-100 (Kaggle dino-batch8a and dino-batch8b). PRE-REGISTERED before launch, 2026-12-07.
(Launched this week rather than after the 12-12 reset, at the user's request. Sized to fit the remaining 12.8 h of quota.)
Data: HF clane9/imagenet-100 (100 ImageNet classes; 126,689 train / 5,000 val). Short side resized to 96, centre crop
96x96, built in each session from 18 parquet shards with 4 processes. The build asserts the shapes and 50 val images
per class.
Model: ViT-S/12 at 96 px (64 tokens + CLS; hidden 384, 6 heads, 12 layers). K 4096, batch 256 (micro 128, equivalent
for LayerNorm), lr 5e-4, constant tau_t, beta .996, smin .4, default augmentation, 10 ep (4,940 steps).
Session guard: a run is skipped if the elapsed session time plus the longest finished run would exceed 5.6 h.
Runs, in priority order: the first four start immediately, the last four run second on the same GPUs.
- First: x4.0 (tau .04), x1.25 (tau .04), x2.5 (tau .04), x0.85 (tau .06).
- Second: x0.75 (tau .04), x0.4 (tau .06), x1.25 seed 1 (tau .04), x2.5 (tau .06).
CPU dry run passed: ViT-S/96 path, ImageNet-100 loader, micro-batches, session guard, shard decoder (mocked parquet).
It also caught and fixed a start-up bug: the worker had loaded CIFAR unconditionally.
Health rule as B2-B5 at the final epoch: D if top >= .9, else U if Hind > .8, else H if nproto >= N0, else P.
N0 = 0.4 x the reference run at the same tau_t (I_PD_x4.0 at .04; I_t0.06_x2.5 at .06).
- I1 (tau .04, x* 1.5): x .75 and 1.25 (both seeds) are not healthy; x 2.5 and 4 are healthy.
- I2 (tau .06, x* .67): x .4 is not healthy; x .85 and 2.5 are healthy.
- I3 (exploratory): kNN and linear probe are ordered healthy > partial within each tau_t.
If the guard skips runs, those cells are reported as missing, not scored.

### B8 results (ImageNet-100, ViT-S/12 at 96 px, 10 ep). Part A: dino-batch8a, 14:52-~17:20 UTC 2026-12-07. Part B
stalled in the queue twice (8b, 8b2 cancelled) and ran as dino-batch8b3, ~21:01-~00:10 UTC. 8/8 runs finished,
0 FAILED, 0 SKIPPED. Logs kaggle_b8a/b_stdout.txt.
Infra: ImageNet-100 was built in 164-171 s per session. Epochs took ~415 s (part A) and ~470 s (part B).
The linear probe on all 126k features ran out of GPU memory (confirmed in part B by LINPROBE_ERR: CUDA OOM, 14.5 GiB
in use). Part A has no probe. Part B used the fallback (50k-image subset), so its probe numbers are not comparable
with earlier batches.
| tau_t (x*)  | x          | nproto (top)       | label (N0)     | kNN          | linear (50k subset) |
|-------------|------------|--------------------|----------------|--------------|---------------------|
| .04 (1.5)   | 0.75       | 16 (.27)           | P (243)        | .045         | -                   |
| .04         | 1.25       | 90 (.07); s1 86    | P, P           | .057; .056   | -; .119             |
| .04         | 2.5        | 479 (.01)          | H              | .064         | .139                |
| .04         | 4.0 (ref)  | 608 (.01)          | H              | .067         | -                   |
| .06 (0.67)  | 0.4        | 84 (.10)           | P (303)        | .057         | -                   |
| .06         | 0.85       | 619 (.01)          | H              | .064         | .138                |
| .06         | 2.5 (ref)  | 758 (.02)          | H              | .066         | .141                |
- I1 HOLDS, 5/5. I2 HOLDS, 3/3. The boundary x* = tau_s/tau_t - 1 holds on ImageNet-100 with a ViT-S at both
  temperatures.
- The gaps are wide: 5-7x in nproto between neighbouring cells. Seeds agree (x 1.25: 90 vs 86).
- I3 HOLDS where measured. kNN is healthy .064-.067 > partial .045-.057 within each tau_t. The linear probe gives
  .139 (H) > .119 (P) at tau .04. Absolute accuracies are low: 10 ep, 100 classes, 96 px.
- Baselines re-run with B8 added (148 m-beta runs):
  - Formula: 0.96 (all), 0.98 (in scope, n=138), 0.96 (near boundary, n=67).
  - Best single early diagnostic (LOO): <= 0.86 through ep 5 in scope, 0.92 at ep 10.
  - Near the boundary: <= 0.76 through ep 3, 0.88 at ep 5, 0.85 at ep 10.

## B9: DINOv2-style recipe on a modern ViT (Kaggle dino-batch9, one session). PRE-REGISTERED before launch, 2026-12-08.
Why: DINOv2/v3 replaced softmax-centring with Sinkhorn-Knopp and use modern ViTs (registers, RoPE, SwiGLU). The m-beta
condition is about centring. Two questions:
(a) Does the modern recipe avoid the m-beta failure entirely, as the theory says (no centring EMA, so no m-beta loop)?
(b) Do the m-beta failure (with centring) and Theorem A (with SK) still hold on a modern backbone?
Setup: ImageNet-100 at 96 px. Modern ViT-S/12 written by hand: 4 registers, 2D axial RoPE (base 100), SwiGLU, mask
token. K 4096, beta .996, 10 ep, batch 256 (micro 128), constant tau_t, 2 global crops.
- "SK" runs use the DINOv2-style objective: Sinkhorn-Knopp teacher (3 iterations) on the CLS head, plus an iBOT
  masked-patch loss on an untied patch head (half the images get 10-50% of patches masked; SK teacher targets; same-view
  loss on masked tokens), plus KoLeo 0.1 on student CLS features.
- "C" runs use plain DINO centring on the same backbone, without iBOT.
CPU dry run passed for both paths (it caught and fixed an in-place autograd bug in KoLeo). Session guard: 5.0 h. The
linear probe uses a 50k subset (as in B8b) to avoid the OOM.
Runs, in priority order per GPU:
- GPU0: M_SK_t0.04, M_C_x1.25, M_C_x4.0.
- GPU1: M_SK_t0.10, M_SK_t0.07.
Health rule as B8 (final epoch).
- D1 (a): M_SK_t0.04 is healthy (not uniform, not dominant, nproto >= 243 = B8's N0 at the same tau_t), although
  centring at x 1.25 with the same beta and tau_t fails (B8, and D3 here). M_SK_t0.07 (DINOv2's tau_t) is healthy.
- D2 (Theorem A under the DINOv2-style recipe): M_SK_t0.10 never escapes the uniform state (Hind >= .9 at every epoch).
  tau_t .10 >= rho*tau_s, since rho < 1 (rho_end_z ~.95 on ImageNet-100).
- D3 (b): with centring on the modern backbone, M_C_x1.25 is partial (nproto < 0.4 x M_C_x4.0) and M_C_x4.0 is healthy.
  If the guard skips M_C_x4.0, M_C_x1.25 is scored against B8's N0 of 243 (a different backbone, flagged).
- D4 (exploratory): kNN/linear for M_SK_t0.04 and t0.07 vs M_C_x4.0.

## B10: DINOv2/v3 transfer (Kaggle, one session). PRE-REGISTERED 2026-12-08; to launch after the quota reset on 2026-12-12.
Script kaggle_dino_b10.py: 6 runs, ResNet-18/CIFAR-10, Sinkhorn-Knopp teacher normalisation (3 iterations; no centring
EMA, so m plays no role). CIFAR comes from the verified HF mirror. Est. ~3 h per GPU, ~3 session-hours.
Theory: SK is per-batch ("infinitely fast") centring, eps_m -> 1. The m-beta loop condition is then 1 > kappa(r-1),
which holds for any practical beta (needs kappa < 0.67 at tau_t .04). Corollary C has no lower edge.
- SKF, fast teacher, tau .04, 20 ep, seeds 0/1: beta .95 and .90.
  - Prediction F-SK: all 4 healthy (not uniform; not dominant; nproto >= 150).
  - Contrast: with centring at beta .95, x = 1.75 failed 3/3 (B3/B4). beta .90 was never run with centring.
- KB32_emarule_SK, seeds 0/1: the B7 recipe scaled 32x (batch 64 -> 2048, beta .996^32 = .8796, micro 512,
  lr x sqrt(8)), with SK in place of centring. This is the existing EMA scaling rule (teacher scaled; nothing else to
  scale).
  - Prediction K-SK: both healthy throughout (top < .9 at every epoch; final nproto >= 400) with kNN >= .75.
  - Contrast: centring under the same rule was catastrophic in 3/3 runs at 24-32x (kNN .28-.30); our m^kappa fix gave
    .834/.836.
- Reading if both hold: the large-batch failure is specific to the centring EMA, so DINOv2/v3-style SK training is safe
  under the existing EMA rule. That pins the B6/B7 failure on the m-beta loop.
Not included (optional, later): iBOT with centring on the patch head (a second m-beta loop).

## STABILITY CHECKER (built 2026-12-08; stability_checker.py, validated by validate_checker.py -> validate_checker_out.txt)
Paper type decided: an analysis paper, framed around the capability "predict and prevent collapse before training".
The checker is the delivered artefact. Given (m, beta, tau_t, tau_s, normaliser, schedules, batch scale-up, scaling
rule) it reports:
(1) the centring-loop verdict (core, parameter-free: x > x*),
(2) the temperature-ratio band (Theorem A),
(3) the crossover epoch under schedules,
(4) fixes: largest safe m, m -> m^kappa, raise tau_t, or SK.
Empirical bands are flagged in the output: near-boundary 1.2x*, fast teacher 1-beta > .03 requires 1.35x*, ratio bands
.6/.85. They were calibrated post hoc on the same runs, so they are guidance and are not scored.
Validation on all logged runs (post hoc for the bands; the core verdict was pre-registered):
- 148 m-beta runs: core verdict 135/138 in scope.
  - STABLE: 70/71 healthy (miss: W_t0.03_x3.0 seed 0; seeds 1-2 healthy).
  - NEAR: 9/11 healthy (uncertain, as flagged).
  - AT RISK (fast teacher): 3/6 healthy (uncertain, as flagged).
  - UNSTABLE: 0/60 healthy (60/60 correct).
- Recipe schedules: predicted crossover 9.4 / 15.6 / 23.5 / 44.7 ep vs observed onsets 9-10 / 19 / 31 / 46-48.
- Batch scale-up from (64, .996, .9):
  - Under the EMA rule: 8x STABLE (healthy), 16x AT RISK (partial 12 ep), 24x and 32x UNSTABLE (catastrophic).
  - Under our rule at 32x: STABLE (healthy x2).
  - 5/5 consistent.
- The safe-m table (constant schedules, tau_s .1, with the 1.2 margin) is printed by --table.

### B10 attempt 1 (Colab T4, user-started runtime, 2026-12-08 ~08:56-~10:2x UTC): LOST, the runtime disappeared.
The run launched in its own kernel session on a runtime the user started in the Colab UI (the API refused to create
GPU runtimes: FAILED_PRECONDITION for L4 x4 and A100 x1, even with no other runtimes). By 10:30 the runtime no longer
existed (list_runtimes empty). Everything on it, logs and results, was lost.
Likely cause: Colab reclaims a UI runtime whose notebook looks idle. Our code ran in a separate session, not in a
notebook cell.
Partial observation, copied into this session at 09:49 (NOT SCORED; seed 0 of KB32_emarule_SK, 60 of 100 epochs):
- nproto at ep 1/2/3/5/10/20/30/40/50/60 = 53/109/150/225/490/1076/1260/1333/1388/1399.
- Max top share .17 (ep 1). No dominant collapse.
- Contrast, centring under the same EMA rule at 32x: top 1.00 at ep 1-2 in 2/2 seeds.
Lesson: a UI runtime needs a cell kept running in the user's notebook, and logs must be copied back here
periodically. Or run on Kaggle.

### B9 results (dino-batch9b, Kaggle, 08:19-~12:40 UTC 2026-12-08; 4/5 runs: M_C_x4.0 was SKIPPED by the session guard
(elapsed 3.41 h + est 1.92 h > 5.0 h), as designed; 0 FAILED; log kaggle_b9_stdout.txt)
ImageNet-100 at 96 px, modern ViT-S/12 (registers, RoPE, SwiGLU), 10 ep, beta .996.
| run                         | recipe                | min Hind | max top | final nproto | kNN  | linear (50k) | label |
|-----------------------------|-----------------------|----------|---------|--------------|------|--------------|-------|
| M_SK_t0.04                  | SK + iBOT + KoLeo     | .41      | .02     | 1534         | .080 | .152         | H     |
| M_SK_t0.07 (DINOv2 tau_t)   | SK + iBOT + KoLeo     | .79      | .10     | 842          | .078 | .140         | H (escaped ep ~5) |
| M_SK_t0.10                  | SK + iBOT + KoLeo     | 1.00     | .19     | 351          | .020 | .032         | U (never escaped) |
| M_C_x1.25                   | centring, x 1.25      | .08      | .21     | 105          | .062 | .129         | P     |
- D1 HOLDS, 2/2. The DINOv2-style recipe is healthy at tau .04, where centring at x 1.25 (same beta, tau and backbone)
  is partial. At tau .07 it is healthy too. Its Hind falls slowly (below .9 from ep ~5; .79 final), consistent with
  tau_t/tau_s = .7 sitting in the slow-escape band.
- D2 HOLDS. At tau .10 the run never leaves the uniform state (Hind 1.00 every epoch). Theorem A holds under the
  DINOv2-style recipe with no centring.
- D3 holds, with a flag. M_C_x1.25 is partial (105 prototypes, top .21 at ep 1). Its own reference (M_C_x4.0) was
  skipped, so it is scored against B8's N0 of 243 (torchvision ViT-S at the same settings; different backbone,
  flagged). 105 is far below 243 and the run's Hind is .08, so the verdict does not hinge on the reference.
- D4 (exploratory): the DINOv2-style recipe gives the best ImageNet-100 accuracies so far: kNN .080 / .078, against
  .062 partial with centring here and .064-.067 for healthy centring in B8.
- Reading: on a modern backbone with the modern recipe, the m-beta failure is absent (SK) and the temperature
  threshold remains. That is the paper's DINOv2/v3 claim, now tested once at ImageNet-100 / ViT-S scale (1 seed).
- Stability checker on B9 configs: 4/4 consistent.
  - SK at tau .04: "no centring loop", escapes quickly. Observed: healthy, fast.
  - SK at .07: slow-escape band. Observed: escaped from ep ~5.
  - SK at .10: "may never escape". Observed: never escaped.
  - Centring at x 1.25: "UNSTABLE at onset". Observed: partial.
  - Out-of-sample for the core verdict and SK logic. The ratio bands were calibrated on CIFAR, so this is their first
    test on ImageNet-100.

### B10 results, partial (Colab T4, user-started runtime with a keep-alive cell; 11:45 UTC to some time between 13:50 and
~14:15, when the runtime disappeared again). 3 of 6 runs complete. Saved progressively in colab_b10_progress.txt.
| run                        | epochs | max top (ep) | final nproto | min Hind | kNN  | linear | label |
|----------------------------|--------|--------------|--------------|----------|------|--------|-------|
| KB32_emarule_SK (seed 0)   | 100    | .17 (ep 1)   | 1415         | .54      | .832 | .863   | H     |
| SKF_b0.95_t0.04 (seed 0)   | 20     | .03 (ep 1)   | 1528         | .34      | .592 | .668   | H     |
| SKF_b0.9_t0.04 (seed 0)    | 20     | .02 (ep 1)   | 1540         | .34      | .615 | .683   | H     |
| KB32_emarule_SK_seed1      | 3 (lost) | .17        | 124 at ep 3  | -        | -    | -      | incomplete |
| SKF_*_seed1 (x2)           | never started | -     | -            | -        | -    | -      | missing |
- K-SK, seed 0 HOLDS: healthy at every epoch (top <= .17), final 1415 >= 400, kNN .832 >= .75. Seed 1 is incomplete
  (first 3 epochs mirror seed 0).
- F-SK: 2/2 completed runs HOLD (beta .95 and .90 healthy). The seed-1 runs are missing.
- Contrast (same rule, same 32x, centring): catastrophic in 3/3 (kNN .28-.30). Centring with our m^kappa fix: .834/.836.
  SK under the existing rule (.832) matches our fix. The large-batch failure is specific to the centring EMA.
- Contrast (beta .95, centring): x = 1.75 failed 3/3; healthy centring runs at beta .95 reached kNN ~.55. SK at
  beta .95 / .90 reached .592 / .615.
- Stability checker: all three SK configs are "STABLE (no centring loop)", with tau ratio .4 escaping quickly.
  Consistent 3/3.
- Remaining to complete pre-registered B10: seed 1 of the 3 configs (~2 h on a T4).

## THRESHOLD SENSITIVITY (post hoc; sensitivity.py, sensitivity_out.txt). 148 m-beta runs, re-labelled under a grid of
health criteria.
- Relative cutoff f (healthy iff nproto >= f x reference). In-scope accuracy for f = .2 / .3 / .4 / .5 / .6 is
  .986 / 1.000 / .978 / .899 / .877. Near-boundary accuracy: .970 / 1.000 / .955 / .791 / .746.
  - Robust for f <= .4.
  - Stricter cutoffs mislabel healthy near-boundary runs: they converge slowly (rate ~ x - x*), so at the end of a
    short run they have fewer prototypes. This is the predicted slowdown, not a failure of the boundary.
- The dominance threshold (top < .5/.7/.9) and the uniform threshold (Hind <= .6/.7/.8/.9) have NO effect (.978 at
  every combination).
- An absolute cutoff is worse: .78-.92 for N0 = 50-300. Healthy prototype counts vary 5-10x across settings, which
  justifies the relative rule.
- Bootstrap 95% CI of the formula's accuracy at f = .4: all .959 [.926, .986]; in scope .978 [.949, 1.000];
  near boundary .955 [.896, 1.000].
- The 3 in-scope misses are all near the boundary (x/x* = 1.17-1.29) and sit just under the cutoff: 92 vs 96,
  160 vs 170, 55 vs 67.

### B10 completion (seed-1 runs, Colab T4, 18:38-20:44 UTC 2026-12-08; 3/3 finished; progress saved in
colab_b10_seed1_progress.txt). B10 is now complete: 6/6 runs, 2 seeds per config.
| config (Sinkhorn-Knopp)                   | seed | max top (all epochs) | final nproto | kNN  | linear | label |
|-------------------------------------------|------|----------------------|--------------|------|--------|-------|
| KB32_emarule_SK (32x, existing EMA rule)  | 0    | .17                  | 1415         | .832 | .863   | H     |
| KB32_emarule_SK                           | 1    | .17                  | 1406         | .837 | .860   | H     |
| SKF beta .95                              | 0    | .03                  | 1528         | .592 | .668   | H     |
| SKF beta .95                              | 1    | .02                  | 1550         | .606 | .674   | H     |
| SKF beta .90                              | 0    | .02                  | 1540         | .615 | .683   | H     |
| SKF beta .90                              | 1    | .01                  | 1524         | .616 | .685   | H     |
- K-SK HOLDS, 2/2: healthy at every epoch (top <= .17), final nproto >= 400, kNN .832/.837 >= .75.
- F-SK HOLDS, 4/4: all fast-teacher SK runs are healthy.
- Contrasts:
  - Centring under the same 32x EMA rule was catastrophic in 3/3 (kNN .28-.30). Centring with our m^kappa fix gave
    .834/.836. SK under the existing rule (.832/.837) matches the fix.
  - Centring at beta .95 failed 3/3 at x = 1.75. SK at beta .95/.90 trains normally, with kNN .59-.62 vs ~.55 for
    healthy centring at beta .95.
- Stability checker: 6/6 consistent ("no centring loop"; tau ratio .4 escapes quickly).
- Reading: the large-batch and fast-teacher failures are specific to the centring EMA. DINOv2/v3-style SK training is
  safe under the existing EMA scaling rule and with fast teachers, as the theory says (SK is instantaneous centring).

## B11: Gram anchoring (DINOv3) as sampled-data feedback, real network (Kaggle dino-gram-b11, one session).
PRE-REGISTERED before launch, 2026-12-08 (~21:30 UTC). Tests THEORY Extension G (G1-G3) outside the toy.
Script kaggle_gram_b11.py; dry-run tested on CPU (dryrun11/).

Setup.
- Model and training: ModernViT-Tiny/4 on CIFAR-10 (d 192, depth 12, 3 heads, 4 registers, 2D RoPE, SwiGLU).
  - Sinkhorn-Knopp DINO on the CLS token: K 4096, tau_t .04, tau_s .1, beta .996 constant (kappa .004).
  - AdamW, lr 5e-4 constant after a 390-step warm-up, wd .04; batch 256; two global views.
  - No multi-crop, iBOT or KoLeo: this isolates the anchoring loop and saves compute.
- Induced dense degradation (the DINOv3 symptom: patch features drift toward the CLS token), on from step 600:
  a * mean(1 - cos(patch, stopgrad(CLS))).
- Gram loss: w * MSE between the Gram matrices of the L2-normalised output patch tokens of the student and of the
  reference, on both views. The reference is a frozen copy of the EMA-teacher backbone (as in DINOv3), or of the
  student (G3 test only). It is refreshed every T steps; T = 0 means frozen.
- State: s = mean off-diagonal patch cosine on 256 fixed clean test images. v is the same quantity for the EMA
  teacher, r for the reference. Measured every 25 steps.
- Branching: all runs of a seed branch from one shared step-600 checkpoint, with identical batch and augmentation
  streams after the branch (common random numbers). The anchored window is 2400 steps (to step 3000).
  "rise" = s(end) - s(start of window).
- In-session calibration (the probes are excluded from all tests; all branch from the seed-0 checkpoint):
  - R1 (degradation strength a*): unanchored probes, 200 steps, a in {.01, .03, .1, .3, 1, 3}. a* is the
    log-interpolated value at which the probe rise equals 0.08 (1 - s0).
  - R2 (Gram weights w_hi, w_lo): 300-step probes at a* (unanchored, and frozen reference with w in
    {.003, .03, .3, 3}).
    - Estimate lambda(w) by least squares on d(s_U - s_F)/dt = lambda (s_F - r).
    - Fit log lambda vs log w. w_hi gives lambda = .008/step; w_lo = w_hi/10.

Runs (priority order per GPU; the session guard drops the tail).
- GPU0: U (unanchored; checkpoint at window step 900), F_hi (frozen, w_hi), R_T300 (EMA refresh every 300),
  F_mid (frozen, w_hi, from U's step-900 state, 1500 steps), C0 (no degradation, no anchor), R_T300_s1.
- GPU1: R_T50, R_T800, R_T50_stu (student snapshot every 50), F_lo (frozen, w_lo), U_s1, F_hi_s1.

Expected magnitudes, not tests. From the reduced model at lambda = .008 with a saturating drift and initial
teacher-lag gaps of -.03 to +.06, as a fraction of U's rise:

| condition | F    | T800    | T300   | T50    | student, T50 | F_lo   |
|-----------|------|---------|--------|--------|--------------|--------|
| fraction  | <.16 | .06-.28 | .23-.4 | .35-.5 | .89          | .4-.57 |

Predictions:
- P1 (G1, a frozen anchor holds): rise(F_hi) <= .25 x rise(U). Weak anchoring is partial: rise(F_lo) is between
  .15 and .8 of rise(U), and exceeds rise(F_hi) by >= .1 x rise(U).
- P2 (G2, ratchet ordering): rise F_hi < R_T800 < R_T300 < R_T50 < U.
  - Allowed: at most one adjacent swap, and only if the swapped pair differs by < .02 in s.
  - Qualitative: r(t) steps up at each refresh and s follows.
- P3 (G2, quantitative). Reduced model:
  s' = f(s) - lambda(r)(s - r);  v' = kappa(s - v), kappa = .004;  r <- v every T.
  - Initial s, v, r measured. f(s) comes from U's trajectory (slope vs s, smoothed).
  - lambda(r) comes from F_hi and F_mid with the same least-squares estimator against U: linear in r, constant
    outside the measured range.
  - It must predict the rise of R_T50, R_T300 and R_T800 within a factor 1.5 for >= 2 of the 3.
  - Also reported: the constant-lambda version, and f as a function of time instead of s.
- P4 (G3, the reference must lag): rise(R_T50_stu) >= 1.5 x rise(R_T50) and >= .6 x rise(U).
- P5 (control): |rise(C0)| <= .25 x rise(U). The induced term, not natural training drift, drives s.
- P6 (replicate, seed 1): rise F_hi_s1 < R_T300_s1 < U_s1.
- Health: Sinkhorn-Knopp keeps every run non-collapsed (teacher top < .9).
- Failure handling: if calibration cannot reach the target (rule fallbacks are logged), score P1-P6 anyway and
  report the realised lambda. A hard failure of P2-P4 at the realised lambda counts against Extension G.
- Launch log. dino-gram-b11 was cancelled in the queue. dino-gram-b11b (21:12-21:19 UTC) crashed after the warm-up:
  loading the CUDA generator state from a checkpoint needs `.cpu()`, a path the CPU dry run could not exercise.
  The warm-ups themselves worked:
  - 0.47-0.50 s/step;
  - after 600 steps s = .747/.773 (seeds 0/1), with the teacher at v = .783/.802 (teacher above the student, gap
    about -.03).
  - Fixed and relaunched as dino-gram-b11c at 21:19 UTC. Design and predictions unchanged. ~0.09 h of quota lost.

### B11 results (dino-gram-b11c: queued 21:19, ran 22:24-00:47 UTC 2026-12-09, 2.37 h; 11/12 runs finished,
F_hi_s1 SKIPPED by the session guard; log kaggle_b11_stdout.txt, scored by gram_b11_analyze.py).
VERDICT: INCONCLUSIVE, effectively a NULL. The pre-registered scoring fails P1a, P1b, P2, P4 and P5. P3 could
not be computed: every lambda estimate against U was negative or invalid. P6 is untestable.
Health is fine everywhere: teacher top .00, about 1580 prototypes in use, kNN .51-.52.

| run          | w     | T   | ref     | rise   | last-quarter mean s |
|--------------|-------|-----|---------|--------|---------------------|
| U            | 0     | -   | -       | +.035  | .774                |
| F_hi         | .214  | 0   | EMA     | +.027  | .774                |
| R_T800       | .214  | 800 | EMA     | +.019  | .766                |
| R_T300       | .214  | 300 | EMA     | +.018  | .765                |
| R_T50        | .214  | 50  | EMA     | +.021  | .767                |
| R_T50_stu    | .214  | 50  | student | +.030  | .774                |
| F_lo         | .021  | 0   | EMA     | +.025  | .770                |
| F_mid        | .214  | 0   | EMA@900 | -.012  | .768 (end)          |
| C0 (no deg.) | 0     | -   | -       | -.183  | .569                |
| U_s1         | 0     | -   | -       | +.031  |                     |
| R_T300_s1    | .214  | 300 | EMA     | +.015  |                     |

Calibration: a* = .0085 (R1 "below-grid"); w_hi = .214 and w_lo = .021 (R2 fit).

Why it is a null, not a test.
1. The design premise failed: there was no sustained degradation drift to anchor against.
   - Ordinary training DEcorrelates patches strongly: C0 falls from .747 to .564.
   - The induced pull's response is steep and saturates within ~200 steps (probe rises: a = .01 +.024, .03 +.108,
     .1 +.183, 1 +.241).
   - R1 targeted the 200-step rise, which is the fast initial relaxation, not a drift. So it chose a tiny a (.0085).
   - At that a, the pull and natural decorrelation balance: s relaxes to an equilibrium near .775 and stays there.
     The degradation becomes a fixed point, not DINOv3's slow ratchet.
2. All conditions therefore end within about .01 of each other (last-quarter means .765-.774). The 25-step
   measurement jitter is .007, so the orderings in P2, P4 and P6 are within noise.
3. The frozen reference sat ABOVE the student. The EMA teacher lags a falling s (v0 = .783 vs s0 = .747). So the
   frozen anchor pulls s up, not down, and the lambda-vs-U estimator has the wrong sign by construction.
4. Post hoc, constant lambda = .008: the reduced model predicts rises of +.033 to +.045 against measured
   +.018 to +.030. Both are within ~2 noise units of zero difference: uninformative.

What the batch does show.
- Calibration probes (R2): a frozen Gram reference acts as a proportional pull toward the reference, with a gain
  that rises monotonically and sublinearly with the weight.
  - lambda(w) = .0004, .0030, .0137, .032/step at w = .003, .03, .3, 3: slope .64 in log-log.
  - At w = 3 the student reached r (.7827 vs .7831) within 300 steps.
  - The "proportional controller" reading in G1 is supported, with a sublinear w-dependence (an Adam effect;
    worth one line).
- The student-snapshot reference (R_T50_stu) ended level with U (.774). That is consistent with G3, but at this
  effect size it is not evidence.

Not counted against Extension G. The pre-registered rule says a hard failure at the realised lambda counts. Here
the realised drift was about zero, so G2/G3 made no distinguishable predictions. This is a design failure, not a
falsification.

Redesign, if the test is repeated after the 2026-12-12 reset:
- induce the degradation only after s has plateaued (a C0 trajectory that is flat);
- calibrate a on the full-window net rise relative to C0;
- or use a degradation that grows with time (ramped a), which makes a genuine drift.

Per the user's fallback ("if it doesnt work out, we'll settle for sinkhorn"): the DINOv2/v3 contribution rests on
the Sinkhorn-Knopp results (B9, B10). Gram anchoring stays as toy-validated theory (Extension G).
- DECISION 2026-12-09: Gram anchoring dropped as a claim; DINOv2/v3 coverage = Sinkhorn-Knopp (B9, B10).

## B12: B9 seed replicates plus the healthy-centring contrast (Colab T4, one GPU, sequential). PRE-REGISTERED
2026-12-09, before launch. Script colab_dino_b12.py: the B9 code unchanged, with Colab paths, the configs below,
and Pool(2) data prep for 12 GB RAM.
Setup as in B9: ImageNet-100 at 96 px, ModernViT-S/12, K 4096, beta .996, 10 ep, constant tau_t.
Runs, shortest first:
- M_C_x4.0 (seeds 0 and 1)
- M_C_x1.25_seed1
- M_SK_t0.10_seed1, M_SK_t0.04_seed1, M_SK_t0.07_seed1

Predictions (same labels and thresholds as B9):
- Q1: Sinkhorn-Knopp seed 1 reproduces seed 0. tau .04 and .07 are healthy (H). tau .10 is uniform (U, Hind > .8).
- Q2: centring at x = 4.0 (well inside the window, x* = 1.5 at tau ratio .4) is healthy in both seeds.
- Q3: centring at x = 1.25 (< x*) is not healthy in seed 1, as in seed 0 (which was P).
- DECISION 2026-12-09 (user): target venue is IJCAI 2027. Remaining plan:
  - B12: B9 seeds, running on Colab.
  - B13: seeds for A3 (CIFAR KB break point) and A4 (the single-seed ImageNet-100 cells).
  - B14: bigger model. ViT-B on ImageNet-100 at 96 px, 16x batch, the existing EMA rule vs our m^kappa rule,
    2 seeds each; optionally one Sinkhorn-Knopp run at tau .04.
- DECISION 2026-12-09 (user): dropped the ICLR 2027 / OpenReview concurrent-work sweep (concurrent work does not count against novelty).
- B12 launch log (Colab, API-created T4 runtimes). Every attempt was LOST to the runtime disappearing; no B12 run has
  completed.
  - Attempt 1 (18:52 UTC): runtime deleted at the user's request to try G4.
  - Attempt 2 (19:02): runtime vanished between 19:18 and 19:41 (nohup background job).
  - Attempt 3 (19:44): main kernel kept busy by a keep-alive loop. Alive at 21:12 with M_C_x4.0 at ep 8/10; gone
    (NOT_FOUND) by 21:33.
  - Partial observation, NOT scored (M_C_x4.0 seed 0, epochs 1-8): healthy throughout (top <= .06; nproto 118 ->
    495). For contrast, B9 M_C_x1.25 seed 0 at ep 6 had nproto 90 and top .08.
  - G4, L4 and A100 creation failed (no capacity) at every try, 18:5x-21:12 UTC.
- B12 run 1 of 6 DONE (user's Colab runtime, 07:26-09:05 UTC 2026-12-10): M_C_x4.0, seed 0.
  - Final: nproto 504, max top .06 (ep 1), min Hind .12, kNN .067, linear .143.
  - Label H against B8's N0 of 243. It is also the missing own-backbone reference for B9's M_C_x1.25:
    0.4 x 504 = 202 > 105, so M_C_x1.25 stays P.
  - Q2 seed 0 HOLDS.
  - Caveat for the paper: at 10 epochs on ImageNet-100, accuracy barely separates healthy from partial centring
    (kNN .067 vs .062; linear .143 vs .129). The m-beta verdict rests on prototype usage (504 vs 105), not accuracy.
    Longer runs, or the catastrophic batch-scaling contrast, are needed for an accuracy-level demonstration at this
    scale.
- B12 attempt 4 (user's UI runtime): runtime gone (NOT_FOUND, list_runtimes empty) between 09:13 and 09:34 UTC 2026-12-10, after ~1h50m, during run 2 (M_C_x1.25_seed1). Run 1 (M_C_x4.0) is saved in colab_b12_results.jsonl. Remaining 5 runs not done.
- B12 attempt 5 (user's UI runtime, relaunched 09:45 UTC): runtime gone (NOT_FOUND, list_runtimes empty) between 10:30 and 10:51 UTC 2026-12-10, during M_C_x1.25_seed1 (ep 4 seen: nproto 57, top .13, tracking seed 0's partial path). Not scored.
- B12 run 2 DONE (12:42 UTC): M_C_x1.25_seed1: final nproto 95, max top .18, kNN .060, linear .132 -> P (95 < 0.4 x 504 = 202). Q3 HOLDS (replicates seed 0: 105, P).
- B12 attempt 6: runtime gone between 12:46 and 13:07 UTC 2026-12-10, during M_C_x4.0_seed1 (ep1 seen). Done so far: M_C_x4.0 (s0), M_C_x1.25_seed1. Remaining 4: M_C_x4.0_seed1, M_SK_t0.10_seed1, M_SK_t0.04_seed1, M_SK_t0.07_seed1.
- B12 attempt 7: runtime gone between 13:57 and 14:18 UTC 2026-12-10, during M_C_x4.0_seed1 (ep 4 seen: nproto 462, top .02, tracking seed 0). Remaining 4 runs unchanged.
- B12 run 3 DONE (18:02 UTC): M_C_x4.0_seed1: final nproto 520, max top .11, kNN .069, linear .145 -> H (520 >= 202). Q2 HOLDS 2/2 (seed 0: 504 H). Centring on ModernViT/IN100: x=4.0 healthy 2/2 (504, 520), x=1.25 partial 2/2 (105, 95).
- B12 run 4 DONE (19:56 UTC): M_SK_t0.10_seed1: Hind >= .996 every epoch (never escaped uniform), kNN .019, linear .035 -> U. Q1 (tau .10 part) HOLDS 2/2 (seed 0: Hind 1.00, kNN .020).
- B12 run 5 DONE (~22:00 UTC): M_SK_t0.04_seed1: nproto 1551, max top .02, min Hind .41, kNN .080, linear .157 -> H. Q1 (tau .04) HOLDS 2/2 (seed 0: 1534, kNN .080, lin .152). Best ImageNet-100 accuracy of the batch, as in B9.

### B12 results: COMPLETE (Colab T4, user runtime; 6/6 runs over five launches on 2026-12-10, the last at 16:26-23:58 UTC;
logs colab_b12_progress.txt, records colab_b12_results.jsonl). Every pre-registered prediction HOLDS, 6/6.
ImageNet-100 at 96 px, ModernViT-S/12, beta .996, 10 ep. Seed 0 of each B9 config is listed for comparison.
| config                    | seed | max top | min Hind | final nproto | kNN  | linear (50k) | label | B9 seed 0                 |
|---------------------------|------|---------|----------|--------------|------|--------------|-------|---------------------------|
| centring x 4.0            | 0    | .06     | .12      | 504          | .067 | .143         | H     | (skipped in B9; run here) |
| centring x 4.0            | 1    | .11     | .12      | 520          | .069 | .145         | H     |                           |
| centring x 1.25           | 1    | .18     | .08      | 95           | .060 | .132         | P     | 105, .062 / .129, P       |
| SK + iBOT + KoLeo tau .10 | 1    | .24     | .996     | 248          | .019 | .035         | U     | 351, .020 / .032, U       |
| SK + iBOT + KoLeo tau .04 | 1    | .02     | .41      | 1551         | .080 | .157         | H     | 1534, .080 / .152, H      |
| SK + iBOT + KoLeo tau .07 | 1    | .10     | .79      | 793          | .075 | .142         | H     | 842, .078 / .140, H       |
- Q1 HOLDS, 3/3 seed-1 SK runs:
  - tau .04 is healthy.
  - tau .07 is healthy and escaped the uniform state on the same schedule as seed 0: Hind below .9 from ep 5,
    .79 final.
  - tau .10 stays uniform (Hind >= .996 at every epoch).
- Q2 HOLDS, 2/2: centring at x = 4.0 is healthy in both seeds (504, 520 prototypes). This is also the B9
  same-backbone reference: 0.4 x 504 = 202.
- Q3 HOLDS: centring at x = 1.25 is P in seed 1 (95 < 202), as in seed 0 (105).
- Seed agreement is tight. Epoch-by-epoch, the seed-1 runs track seed 0 within a few percent (e.g. tau .07:
  Hind .96/.96 at ep 2, 380 vs 387 prototypes at ep 6).
- Reading: on the modern ViT with the DINOv2-style recipe, both claims replicate across seeds. The m-beta boundary
  (x = 4.0 healthy, x = 1.25 partial) holds for centring. With SK, the loop is gone but the temperature threshold
  (.10 uniform) remains.
- Same caveat as before: at 10 epochs, accuracy separates collapsed from healthy runs (.02 vs .07-.08) but only weakly
  separates partial from healthy centring (.060-.062 vs .067-.069). The m-beta verdict rests on prototype usage.

## B13: seed replicates of B8 (ImageNet-100) and the B7 batch-scaling break point (Colab T4, one GPU, sequential).
PRE-REGISTERED 2026-12-11, before launch. Script colab_dino_b13.py: the B9/B12 worker unchanged; configs as in B8
(ImageNet-100, torchvision ViT-S/12 at 96 px, K 4096, beta .996, 10 ep) and B7 (CIFAR-10, ResNet-18, 100-ep DINO recipe:
tau 0.04 -> 0.07 over 30 ep, cosine beta, 6 local crops, base batch 64 scaled by kappa, beta = .996^kappa,
lr x sqrt(bs/256), micro 512).
Runs, in order:
- seed 1 of I_PD_x4.0, I_PD_x0.75, I_PD_x2.5, I_t0.06_x2.5, I_t0.06_x0.4, I_t0.06_x0.85;
- KB16_emarule_m0.9_seed1, KB16_ours_m0.9pow16 (seed 0; ours at 16x has never been run), KB8_emarule_m0.9_seed1.

Predictions:
- J1 (ImageNet-100, the B8 labels replicate in seed 1). Label rule as in B8: H needs nproto >= 0.4 x the reference
  run's nproto, with the reference being the seed-1 run at the largest x for that tau_t.
  - tau .04 (x* 1.5): x .75 P; x 2.5 H; x 4.0 H (reference).
  - tau .06 (x* .67): x .4 P; x .85 H; x 2.5 H (reference).
- J2 (break point, seed 1): KB16 under the existing EMA rule collapses at onset (max top >= .4 within ep 1-5), as seed 0
  did (top .62/.63/.48 at ep 1-3). KB8 under the existing rule does not (max top < .4 in ep 1-5), and ends healthy with
  kNN >= .75.
- J3 (our rule at 16x): KB16 with m = .9^16 (x ~ 13 >> x*) does not collapse at onset (max top < .4 in ep 1-5), and
  ends healthy with kNN >= .75.
- B13 run 1 DONE (~08:25 UTC): I_PD_x4.0_seed1: nproto 575, max top .11, kNN .064, linear .136 -> H (tau .04 reference; N0 = 0.4 x 575 = 230). Seed 0: 608, kNN .067.
- B13: user runtime gone between 09:20 and 09:46 UTC 2026-12-11, during I_PD_x0.75_seed1 (ep 7 seen: nproto 4-11 at ep 1-7, top .28-.68; clearly P, not scored). Done: I_PD_x4.0_seed1. Remaining 8 runs.
- B13 attempt log: runtime lost between 12:40 and 13:03 UTC Dec 11 during I_PD_x0.75_seed1 (last seen ep5, nproto 5, top .57). Not scored; rerun on relaunch. Remaining: all 8 configs of the 11:55 launch.
- B13 relaunched 13:37 UTC Dec 11 with the same 8 configs (x0.75 seed1 rerun first).
- B13 result: I_PD_x0.75_seed1 = P (final nproto 5 < 92 = 0.4*230; max top .68 < .9; Hind .05). kNN .037 / lin .094 (vs x4.0 seed1 .064/.136). J1 (tau .04, x .75 -> P) HOLDS. Seed 0 (B8): 16, P.
- B13 result: I_PD_x2.5_seed1 = H (nproto 467 >= 92; max top .15). kNN .064 / lin .135. J1 (tau .04, x 2.5 -> H) HOLDS. Seed 0 (B8): 479, H. tau .04 cells of J1 complete: 3/3.

## TPU-P1 (pre-registered 2026-12-11 ~17:25 UTC, before launch): TorchTPU parity test on Kaggle TPU v5e-8
Goal: decide whether TPU runs can stand in for T4 runs (B14 onward), and at which training matmul precision.
Code: dino/tpu_worker.py (port of the B13 worker) + dino/kaggle_tpu_p1.py (session launcher; built by build_tpu.py).
CPU-verified equal to the GPU worker (dino/tpu_tests.py, all pass): crop/flip resampler vs affine_grid+grid_sample
<= 1.2e-5; AdamWT vs torch.optim.AdamW 1e-7 over 40 steps with changing lr/wd; vendored torchvision ViT and the whole Net
give bit-identical initial weights to the GPU worker for seeds 0 and 1; log-domain float32 Sinkhorn vs float64 1e-6.
Session: install TorchTPU (venv), probe ops/precision, test one-process-per-chip mechanisms (TPU_VISIBLE_DEVICES, libtpu
bounds vars, torchrun), benchmark strict vs defer-and-fuse eager at medium/high precision for ViT-S and ViT-B (40 steps),
pick the faster mode per precision (ViT-S), then the parity runs, one per chip.
Parity runs: ImageNet-100, torchvision ViT-S/12 96 px, tau_t .04, tau_s .1, beta .996, 10 ep, BS 256 (2 x 128 micro),
centring, x = 2.5 and 0.75, seeds 0 and 1, training precision medium (1-pass bf16, fp32 accumulation) and high (3-pass);
all evaluation forwards at highest precision (the GPU runs trained in fp16 autocast and evaluated in fp32).
GPU references (T4): x2.5 s0 479 H kNN .064 lin .139; x2.5 s1 467 H .064 .135; x0.75 s0 16 P .045; x0.75 s1 5 P .037 .094.
Pass rule, per precision (all 4 runs): label (D top>=.9; U Hind>.8; H nproto>=92; else P) equals the GPU label; and for the
x2.5 (H) cells nproto in [284, 662] (0.6-1.4 x the GPU mean 473) and kNN >= .050.
Decision: TPU science runs use medium if it passes; else high if it passes; else TPU results are not used.
Expectation stated up front: same initial weights per seed, but different augmentation RNG streams and numerics, so per-epoch
trajectories will not match; the test is at the level of labels and end metrics. Kaggle TPU quota: 20 h, 0 used, resets
2026-12-12 00:00 UTC.
- TPU-P1 AMENDMENT (2026-12-11 ~17:50 UTC, before launch; user: "whatever you feel is best" on the TPU recipe questions):
  * one independent run per chip (no DDP/FSDP: runs are small and batch size is an experimental variable; DDP at BS 256 would
    need a cross-chip all-reduce of the centring statistics to stay equivalent; DDP reserved for batches with fewer runs than chips).
  * execution modes benchmarked (ViT-S, 40 steps): strict eager, defer-and-fuse, torch.compile(backend="tpu", dynamic=False) on the
    training forwards, compile + defer-and-fuse; fastest working mode per arm. No .item() inside a step (loss/NaN read per epoch).
  * evaluation: fixed chunk shapes; a partial last chunk is padded (outputs discarded), never dropped.
  * precision ARMS replace the medium/high pair. Round a (8 chips): 'medium' (fp32 model, 1-pass bf16 matmuls, fp32 outputs) and
    'bf16' (backbone under bf16 autocast; DINO head = projection MLP + prototype logits kept fp32, because logits are divided by
    tau_t .04, which multiplies rounding error ~25x, and bf16 rounds ~8x more coarsely than the GPU runs' fp16). Round b: 'high'
    (3-pass) only if neither round-a arm passes and time allows.
  * same pass rule per arm (all 4 cells: GPU label; H cells nproto in [284, 662] and kNN >= .050).
  * decision: among passing arms, the one with the shorter median epoch time (epochs 2-10) is used for TPU science runs; none
    passing -> TPU results are not used. After parity, if time allows: ViT-B timing (informational, for B14 planning).
- TPU-P1 launched 17:54 UTC Dec 11 on Kaggle TPU v5e-8 (kernel dino-tpu-p1 v1; script md5 840968de...). Local CPU rehearsals of the full session flow passed (both arms, eager + torch.compile; compile == eager numerically; bf16 arm differs from medium as expected).
- B13 result: I_t0.06_x2.5_seed1 = H (tau .06 reference: nproto 779; seed 0 758; H cut-off for tau .06 cells = 0.4*779 = 312). kNN .064 / lin .136. Reference cell as pre-registered.
- TPU-P1: first launch (kernel dino-tpu-p1) sat QUEUED 17:54-18:44 UTC and was cancelled by the user; relaunched unchanged (same script, md5 840968de...) as kernel dino-tpu-p1b at 18:44 UTC.
- B13 result: I_t0.06_x0.4_seed1 = P (nproto 95 < 312; max top .34; Hind .24). kNN .055 / lin .126 (vs tau .06 reference .064/.136). J1 (tau .06 x .4 -> P) HOLDS. Seed 0 (B8): 84, P.
- TPU-P1 moved to Colab at the user's request (21:00 UTC Dec 11): v6e-1 unavailable ('service unavailable'), got a v5e-1 TPU runtime (1 chip, 24 vCPU, 47 GB). Script md5 bda30112... (single-chip path: both arms run sequentially; CPU-rehearsed). TorchTPU 0.3.0 + torch 2.15.0+cpu + libtpu 0.0.54 installed in a venv; device detected (n=1). Kaggle kernel dino-tpu-p1b still queued.
- Kaggle kernel dino-tpu-p1b stopped by the user (~21:10 UTC); TPU-P1 runs only on the Colab v5e-1.
- B13 result: I_t0.06_x0.85_seed1 = H (nproto 677 >= 312; max top .24). kNN .063 / lin .136. J1 (tau .06 x .85 -> H) HOLDS. Seed 0 (B8): 619, H.
  => J1 COMPLETE: all 6 ImageNet-100 cells replicate their B8 seed-0 labels on seed 1 (tau .04: x .75 P, x 2.5 H, x 4.0 H; tau .06: x .4 P, x .85 H, x 2.5 H).
- B13 KB16_emarule_m0.9_seed1 (in progress): epoch 1 max top .80 (>= .4) -> onset collapse as J2 predicts (final label pending, ~65 s/epoch, 100 ep).
- TPU-P1 (Colab v5e-1): bench -> defer-and-fuse fastest for both arms (191/199 ms/step; compile 253/229). First parity run TPU_medium x2.5 s0: nproto 466 (GPU 479), top .01, kNN .062 (.064), lin .136 (.139), gamma 3.03 (3.04), final loss 2.950 (2.966); H label matches; 18.6 min/run vs ~85 min on T4.
- TPU-P1: the API-created Colab v5e-1 runtime disappeared between 21:28 and 21:54 UTC (NOT_FOUND), during parity run 2 (medium x2.5 s1). Run 1 result kept only as its DONE line (tpu_p1_colab/progress.txt). Needs a relaunch.
- B13 result: KB16_emarule_m0.9_seed1: onset collapse (max top ep1-5 .80 >= .4), then recovered; final nproto 692, kNN .831, lin .854.
- B13 result: KB8_emarule_m0.9_seed1: no onset collapse (max top ep1-5 .35 < .4); kNN .859 >= .75, lin .881. => J2 HOLDS (break point between 8x and 16x replicates on seed 1).
- B13 result: KB16_ours_m0.9pow16 (our m^kappa rule at 16x, first test): no onset collapse (max top ep1-5 .34 < .4); kNN .849 >= .75, lin .875; final nproto 920 (vs 692 for the EMA rule at 16x). => J3 HOLDS.
- B13 COMPLETE (finished overnight Dec 11-12, all 9 runs on one Colab T4 session after the 11:55 relaunch... final relaunch 13:37 UTC): J1 6/6, J2 holds, J3 holds.
- TPU-P1 medium arm (Colab v5e-1, defer mode): 4/4 labels match GPU: x2.5 s0 H 466 (GPU 479), x2.5 s1 H 449 (467), x0.75 s0 P 13 (16), x0.75 s1 P 22 (5); kNN .062/.062/.042/.047 vs GPU .064/.064/.045/.037; H-cell nproto within [284,662], kNN >= .05 -> medium arm PASSES the pre-registered rule. ~17 min/run vs ~85 min on T4. bf16 arm running.

## B15 (pre-registered 2026-12-12 ~09:05 UTC, before launch): Kaggle 2xT4 — J3 second seed + SK temperature threshold
Script dino/kaggle_dino_b15.py (batch-13 worker unchanged; Kaggle paths; configs below). GPU0: KB16_ours seed 1 then SK .085 seed 1;
GPU1: SK .085 seed 0. ~4 h.
- J3b (our m^kappa rule at 16x, CIFAR-10 r18 100-ep recipe, seed 1): no onset collapse (max top < .4 in epochs 1-5) and final
  kNN >= .75. (Seed 0, B13: max top .34, kNN .849.)
- S1 (Sinkhorn-Knopp + iBOT + KoLeo, modern ViT-S/12, ImageNet-100 96 px, 10 ep, tau_s .1, tau_t .085, seeds 0 and 1):
  Theorem A: the uniform state is escaped iff tau_t < rho_max * tau_s. Measured rho_init,z = .773-.777 (B9/B12, same model and
  data) -> threshold tau_t* ~ .0775. Observed so far: .07 escapes (both seeds, Hind < .9 from ep 5), .10 stays uniform (both
  seeds). PREDICTION for .085 (> .0775): stays uniform in both seeds = label U (Hind > .8 at every epoch, incl. ep 10).
  Disconfirming: either seed escapes (Hind < .8 at any epoch). Note: rho grows when features learn (A3), which could in
  principle let a run escape late; if it happens it is reported as a miss of the threshold prediction.
- B15 launched 09:17 UTC Dec 12 on Kaggle (kernel dino-b15 v1, NvidiaTeslaT4 x2).
- TPU-P1 RESULT (Colab v5e-1, session 07:00-09:33 UTC Dec 12; summary in dino/tpu_p1_colab/): BOTH ARMS PASS the pre-registered rule.
  medium: 4/4 labels (H 466, H 449, P 13, P 22; GPU H 479, H 467, P 16, P 5), H-cell kNN .062/.062 (GPU .064/.064);
  bf16: 4/4 labels (H 457, H 458, P 10, P 15), H-cell kNN .064/.062. DECISION (faster median epoch, ViT-S): medium (94 s vs 105 s).
  TPU science runs use the medium arm, defer-and-fuse mode. ~16-18 min per 10-epoch ImageNet-100 ViT-S run (T4: ~85 min).
  Runs are bit-reproducible across sessions (x2.5 s0 identical in the lost and the relaunched session).
  ViT-B/12 timing: medium 462 ms/step (228 s/epoch), bf16 358 ms/step (177 s/epoch) -> bf16 is 22% faster on ViT-B (not
  pre-registered as a decision input; parity was established on ViT-S).
  Note: torch.tpu.precision('highest') raised (expects a PrecisionConfig enum); the worker fell back to the global precision
  switch for evaluation (works: relerr 1e-7 at highest). Fix for later sessions: pass torch.tpu.PrecisionConfig.HIGHEST.

## B14 (pre-registered 2026-12-12 ~10:20 UTC, before launch; user: "go ahead with batch 14 on tpu, 30 epochs"): ViT-B batch scaling
Hardware/code: Colab v5e-1 TPU, TorchTPU worker validated in TPU-P1 (medium arm, defer-and-fuse), plus one change: a device sync
after every micro-batch (SYNC_MICRO=1) so the 32 accumulated micro-batches of a 4096 batch are not traced as one giant graph
(numerics unchanged: gradients accumulate in .grad exactly as before).
Setup: ImageNet-100 96 px, torchvision ViT-B/12 (86M), DINO head K 4096, tau_t .04 (constant), tau_s .1, centring, smin .4,
30 epochs, batch 4096 = 16x the base 256 (32 micro-batches of 128), LR 5e-4 x sqrt(16) = 2e-3 with 2-epoch warm-up,
base (1x) setting beta .996, m .99 (x = 2.5, healthy at 1x for ViT-S on both seeds).
Arms at 16x (seeds 0 and 1 each; order: ours s0, EMA s0, ours s1, EMA s1):
- EMA rule (beta -> beta^16 = .93788, m fixed .99): x = .01/.06212 = 0.16 << x* = 1.5.
- ours (beta -> beta^16 and m -> m^16 = .85146): x = .14854/.06212 = 2.39 > x*.
Predictions (J4), per seed:
- P1 onset: EMA rule collapses at onset (max top >= .4 in epochs 1-5); ours does not (max top < .4 in epochs 1-5).
- P2 final label (cut-off 92 prototypes = the ViT-S tau .04 cut-off; no 1x ViT-B reference exists): EMA rule not H; ours H.
- P3 final kNN: ours > EMA rule.
J4 holds if P1 and P2 hold in both seeds; P3 is reported alongside. ~2.1 h per run, ~8.5 h total.
- B14 launched 10:20 UTC Dec 12 on the Colab v5e-1 (worker = TPU-P1 worker + SYNC_MICRO; configs /content/b14/configs.json; order ours s0, EMA s0, ours s1, EMA s1).
- B14 interim (10:52 UTC): epoch time 223 s (as benchmarked). ours_s0 epoch-1 top = .47, i.e. ABOVE the pre-registered P1 bound (< .4 in ep 1-5) for our rule; below .4 from ep 2 on (.36,.36,.25,.23). Recorded as a P1 miss for ours_s0 pending final scoring; no threshold change.
- B15: first launch (dino-b15, 09:17) sat queued ~2.7 h, cancelled by the user; relaunched unchanged (md5 955ab642...) as dino-b15b at 12:01 UTC.
- B14 run 1 DONE: B14_vitb16x_ours_s0 (ViT-B, 16x, our rule, x=2.39): final nproto 202 (cut-off 92) -> H; P2 (ours H) HOLDS for s0. Onset max top .47 (ep1) -> P1-ours MISS (pre-registered < .4), below .4 from ep2. kNN .040 / lin .075 (low: ~900 steps of ViT-B at bs 4096; slow recovery, nproto 8->28 by ep8, >92 from ep20).
- B14 run 2 onset: B14_vitb16x_ema_s0 (x=0.16): top .97/.98/1.00 in ep1-3, nproto 1-2, Hind ~0 -> dominant collapse at onset; P1-EMA (>= .4) HOLDS by a wide margin. Contrast with ours (.47 peak, then recovery) is large.
- DECISION 2026-12-12 (user): B14 ViT-B is reported as a stability result (onset collapse vs none, final label); accuracies reported plainly, not claimed as a performance result.

## B14b pre-registration (2026-12-12 ~12:45 UTC, before launch): ViT-B 1x small-batch reference
Purpose: separate the large-batch cost (16x fewer optimizer steps at equal epochs) from any effect of the scaling rule.
Config B14_vitb1x_s0: as B14 but bs 256 (2 micro-batches of 128), m .99, beta .996 (x = 2.5, the base setting both
16x rules start from), lr_mult 1.0, 30 epochs (same epochs => same compute as each B14 run), tau_t .04, seed 0. Same
TPU, precision (medium) and mode (defer, SYNC_MICRO=1). Queued after the four B14 runs.
- R1: final label H (cut-off 92).
- R2: final kNN > B14_vitb16x_ours_s0 (.040), i.e. there is a large-batch cost at equal epochs. Its size is reported,
  not predicted. (If R2 fails, the low 16x accuracy is not a large-batch cost and needs another explanation.)
- B15: second launch (dino-b15b, 12:01) sat queued ~1.3 h, cancelled by the user; relaunched unchanged as dino-b15c at 13:22 UTC.
- B14 run 2 DONE: B14_vitb16x_ema_s0 (existing rule, x=0.16): dominant collapse from ep1 to ep30 (nproto 1, top 1.00 every
  epoch from ep3) -> label D. P1-EMA HOLDS; P2-EMA (not H) HOLDS. kNN .027 / lin .055 (chance .01).
  Seed-0 pair: ours H (202 protos, kNN .040, lin .075, rho_end_z .897, gamma_dims 1452) vs EMA D (1 proto, kNN .027,
  lin .055, rho_end_z .351, gamma_dims 83). P3 (kNN ours > EMA) HOLDS, but the kNN gap is small (+1.3 pts) because
  both are low at ~900 steps; the representation measures separate them far more (rho_z .90 vs .35).
- B14 run 3 onset: B14_vitb16x_ours_s1: top .44/.58/.78/.30/.31 in ep1-5 -> P1-ours MISSES again, more clearly than s0
  (peak .78; partial, not dominant: < .9), falling below .4 from ep4. Pattern so far at ViT-B 16x: our rule shows a
  transient onset partial collapse (ep1-3) and recovers; the existing rule locks into dominant collapse and never
  leaves. The pre-registered "< .4 at onset" threshold for our rule does not hold at ViT-B.
- DECISION 2026-12-12 (user): claim narrowed to 'our rule prevents persistent/dominant collapse; brief partial onset dips can occur at large scale (CIFAR 32x s1, ViT-B 16x)'. Pre-registered P1-ours misses reported as misses. Warm-up ablation deferred until ours_s1's final label.

## CHECKER vs SIMPLE RULES (post hoc, not pre-registered; 2026-12-12; simple_rules.py -> simple_rules_out.txt)
Same 148 logged m-beta runs as validate_checker.py (logs R..B8; B9-B14 not included). Outcome = final healthy label.
| rule                                        | all (148) | in scope (138) | near boundary (67) | tau_t != .04 (42) |
|---------------------------------------------|-----------|----------------|--------------------|-------------------|
| majority class                              | .55       | .55            | .57                | .57               |
| DINO default centre momentum (m <= .9)      | .51       | .47            | .57                | .43               |
| "centre faster than teacher" (x > 1)        | .70       | .70            | .39                | .69               |
| best fitted threshold on m (LOO)            | .76       | .78            | .40                | .86               |
| best fitted threshold on beta (LOO)         | .55       | .55            | .52                | .57               |
| best fitted threshold on x, no temps (LOO)  | .84       | .86            | .73                | .81               |
| checker core verdict x > x* (no fitting)    | .96       | .98            | .96                | .98               |
- The parameter-free verdict beats every simple rule, including thresholds fitted to these very runs. The gap is
  largest near the boundary (.96 vs <= .73) and on the tau_t != .04 runs, where x* moves with the temperature
  (.98 vs .81 for a fitted x threshold): the temperature term in x* is doing real work.
- Caveat: the fitted x threshold lands on 1.5, which IS x* at tau_t .04 (most runs), so on tau .04 data "fit a
  threshold on x" partly rediscovers the formula. Not a held-out test set: the formula has no fitted parameters, but
  these runs informed the checker's empirical bands. Batches 12-14 are the out-of-sample confirmation.
- B14 run 3 interim (15:19): ours_s1 stuck in PARTIAL collapse ep4-18 (nproto 7-13, top .19-.48, Hind .54-.77, loss ~6 vs s0 ~4); s0 had 72 protos by ep18. P2-ours (final H) at risk for s1.
- B14 run 3 interim (15:53): ours_s1 ep19-27 nproto 8-30, Hind rising .59 -> .79-.83, loss rising 6.2 -> 7.2-7.4: drifting toward high-entropy (near-uniform) teacher outputs rather than recovering. Final label likely P or U (U if Hind > .8 at ep30).

## B14c pre-registration (2026-12-12 ~16:10 UTC, before launch): ViT-B 16x from DINO's DEFAULT centre momentum
Motivation: B14 started from m .99 (x 2.5, near the boundary); our rule at 16x then has only x/x* 1.59 and the checker
(consulted only after launch, my mistake) calls it "STABLE (near boundary: seed-dependent)" - consistent with ours_s0 H,
ours_s1 stuck partial. B14c tests the setting people actually use: DINO's default m .9, beta .996 (x 25), scaled 16x.
Same model/data/recipe as B14 (ViT-B/12, IN-100 96px, bs 4096, lr_mult 4, 30 ep, tau_t .04, seed 0, TPU medium/defer).
Queued after B14b in the same worker session.
| run                         | m       | beta      | x     | x/x* | checker verdict (run before launch)             |
|-----------------------------|---------|-----------|-------|------|-------------------------------------------------|
| B14c_vitb16x_dinodef_ours_s0| .185302 | .93788462 | 13.12 | 8.74 | STABLE                                          |
| B14c_vitb16x_dinodef_ema_s0 | .9      | .93788462 | 1.61  | 1.07 | AT RISK (fast teacher: boundary stricter than x*)|
Predictions (from the checker's verdicts):
- C1: ours final label H (cut-off 92), and no dominant collapse (top < .9 every epoch).
- C2: EMA rule NOT cleanly healthy: either final label not H, or a collapse episode (top >= .4 in some epoch 1-10).
  Weaker than B14's EMA prediction by design (AT RISK, cf. CIFAR KB16 under the EMA rule: partial 12 ep, recovered).
- C3: final kNN ours >= EMA. (Reported; low-confidence.)
- B14 run 3 DONE: B14_vitb16x_ours_s1: final nproto 29 (cut-off 92), top .34, Hind .78 (< .8) -> label P. P2-ours MISSES for
  s1 (and P1-ours missed on both seeds). Never dominant (max top .78 < .9) but never recovered; late epochs drifted toward
  high entropy (Hind .73-.83, loss ~7). kNN .022 / lin .042 - BELOW ema_s0 (.027/.055): on seed 1 our rule's stuck-partial
  run is no better than the existing rule's dominant collapse on accuracy. rho_end_z .71 (vs ours_s0 .90, ema_s0 .35).
  Checker (consulted after launch): "STABLE (near boundary: slow convergence, seed-dependent)" - consistent with s0 H / s1 P,
  but NOT a pre-registered prediction. B14 J4 tally so far: P1 EMA holds (s0, s1 onset), P1 ours misses (s0, s1); P2 EMA
  holds (s0), P2 ours holds s0 / misses s1; P3 holds s0 (small gap); s1 pending ema_s1.
- B14 run 4 onset: ema_s1 top 1.00 ep1-3, nproto 1 -> dominant collapse at onset (P1-EMA holds).

### B15 results (dino-b15c, Kaggle 2xT4; queued twice (b15, b15b cancelled by the user), ran ~13:30-17:35 UTC Dec 12;
3/3 runs finished, 0 FAILED; log kaggle_b15_stdout.txt; results.jsonl not downloadable (kaggleusercontent host blocked),
scored from the log)
| run                        | max top ep1-5 | min Hind | final nproto (top) | kNN  | linear | rho_end_z |
|----------------------------|---------------|----------|--------------------|------|--------|-----------|
| KB16_ours_m0.9pow16_seed1  | .29           | .30      | 848 (.02)          | .853 | .878   | .979      |
| M_SK_t0.085 (seed 0)       | .15           | .98      | 49 (.18), 10 ep    | .050 | .079   | .922      |
| M_SK_t0.085_seed1          | .25           | .98      | 41 (.36), 10 ep    | .045 | .087   | .922      |
- J3b HOLDS: our rule at 16x (CIFAR, ResNet-18) seed 1: no onset collapse (peak .29 < .4), kNN .853 >= .75. With seed 0
  (peak .34, kNN .849): 2/2 seeds clean at 16x on CIFAR. (Existing rule at 16x: onset collapse on both seeds, kNN .810/.831.)
- S1 HOLDS: SK at tau_t .085 stays uniform on both seeds (Hind >= .98 every epoch, never escapes), as Theorem A predicts
  (threshold rho_z x tau_s ~ .0775 < .085). With B9/B12 (.07 healthy, .10 uniform, 2 seeds each) the SK escape threshold
  lies in (.07, .085], consistent with the predicted ~.0775.
- Note: in the stuck-uniform SK runs nproto falls (257 -> 41-49) and top rises (.05 -> .18-.36) while Hind stays ~.98:
  argmax-based usage is noisy when outputs are near-uniform; Hind is the reliable coordinate here.
- B14 run 4 DONE: B14_vitb16x_ema_s1: dominant collapse every epoch (1 proto, top 1.00) -> label D. kNN .037 / lin .070,
  rho_end_z .52, gamma_dims 6.
- B14 FINAL J4 TALLY (ViT-B, IN-100, 16x, base m .99 / x 2.5):
  - P1 onset: EMA >= .4 HOLDS 2/2 (top 1.00 from ep1 on both). Ours < .4 MISSES 2/2 (peaks .47, .78; never >= .9).
  - P2 final: EMA not H HOLDS 2/2 (D, D). Ours H 1/2 (s0 H 202; s1 P 29).
  - P3 kNN ours > EMA: s0 HOLDS (.040 vs .027); s1 MISSES (.022 vs .037; linear .042 vs .070).
  - Reading: the existing rule fails identically on both seeds (dominant collapse of the head from ep1). Our rule never
    enters dominant collapse but at this thin margin (x/x* 1.59, beta .938, outside the beta >= .97 scope) it is
    seed-dependent. kNN/linear on BACKBONE features do not separate head collapse well at ~900 steps: ema_s1's backbone
    keeps rho_end_bb .92 although its head uses 1 prototype. Head-level measures (nproto, rho_end_z, gamma_dims) separate
    the rules; accuracy does not, on seed 1.
- B14b started automatically after ema_s1 (~18:05 UTC). 1x reference: 236 s/epoch; ep4 nproto 388, top .03 (healthy track).

## B16 pre-registration (2026-12-12 ~19:15 UTC, before launch): 30-epoch ImageNet-100 runs (ViT-S), Colab v5e-1 TPU
Answers "10 epochs is short". Same configs as the 10-epoch cells, only epochs 10 -> 30; same TPU settings as the
parity-validated runs (medium precision, defer mode). Queued to start automatically after the B14b/B14c worker
(~00:10 UTC Dec 13); shortest first.
| run                 | config                                                          | 10-ep reference (seed 0)           |
|---------------------|-----------------------------------------------------------------|------------------------------------|
| B16_I_x2.5_30ep     | centring, vits96, tau_t .04, m .99, beta .996 (x 2.5 > x* 1.5)  | H 479 (GPU), 466 (TPU); kNN .064/.062 |
| B16_I_x0.75_30ep    | centring, vits96, tau_t .04, m .997, beta .996 (x .75 < x* 1.5) | P 16 (GPU), 13 (TPU); kNN .037/.042  |
| B16_SK_t0.04_30ep   | SK + iBOT + KoLeo, vits96m, tau_t .04, m .9, beta .996          | H 1534 (GPU); kNN .080              |
Predictions:
- L1: x2.5 ends H, and its kNN exceeds its 10-epoch value (.064).
- L2: x0.75 does NOT end H. With constant beta and tau_t, x stays at .75 < x* for the whole run, so the theory gives no
  stability crossover: longer training should not rescue it.
- L3: SK tau .04 ends H, and its kNN exceeds its 10-epoch value (.080).
- L4 (reported): kNN gap x2.5 - x0.75 at 30 ep is at least the 10-ep gap (.027).
Caveat: SK+iBOT has not been parity-tested on the TPU (parity covered centring only); L3 is reported with that flag.
- B14b DONE: B14_vitb1x_s0 (ViT-B 1x reference, bs 256, 30 ep): H, nproto 471, max top .18, kNN .086 / lin .186,
  rho_end_z .97. R1 HOLDS (H). R2 HOLDS (.086 > .040).
  Large-batch cost at equal epochs (30 ep, ~14,800 vs ~900 optimizer steps): kNN .086 (1x) vs .040 (16x ours_s0) vs
  .027/.037 (16x EMA rule); linear .186 vs .075 vs .055/.070. The 16x runs lose ~half their kNN and ~60% of linear
  accuracy to the step deficit regardless of rule; the rule decides collapse vs no collapse, not this gap.
- B14c started right after (~20:08). ours ep1: top .18, nproto 29, Hind .91 (no onset dip so far).
- B14c run 1 DONE: B14c_vitb16x_dinodef_ours_s0 (ViT-B 16x from DINO's default m .9; ours m .185, x 13.1, checker
  STABLE): H, nproto 310 (cut-off 92), max top .18 over all 30 epochs (no onset dip), kNN .044 / lin .081 (best of
  all 16x ViT-B runs), rho_end_z .87. C1 HOLDS (H, top < .9 every epoch; in fact < .2).
- B14c run 2 onset: B14c_vitb16x_dinodef_ema_s0 (existing rule, m .9, x 1.61, checker AT RISK): top .80 at ep1, 1.00 at
  ep2 (1 proto) -> collapse at onset. C2's onset clause (top >= .4 in some ep 1-10) is already met -> C2 HOLDS.
  Note: x 1.61 is ABOVE the in-scope x* 1.5, yet it collapses at onset - as the checker's fast-teacher band ("boundary
  stricter than x*") said, and as CIFAR KB16 under the EMA rule did (collapsed at onset, recovered later).
- 2026-12-12 23:10 UTC: the Colab v5e-1 runtime is GONE (list_runtimes empty, NOT_FOUND). Lost: B14c_vitb16x_dinodef_ema_s0
  after ep2 (only ep1-2 saved locally: top .80, 1.00 -> onset collapse; C2 holds on that evidence; C3 (final kNN) NOT
  available), and B16 (never started). All runtime-side files (venv, data, worker, logs) are lost; everything scored
  above was saved locally first.
- 2026-12-13 ~13:08 UTC: new Colab v5e-1 runtime (user-opened). Re-setup from colab_tpu_setup.py (md5 53886720...): same
  stack (torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.54), ImageNet-100 re-prepared (140 s), worker = tpu_worker.py +
  SYNC_MICRO patch (tpu_worker_sm.py; numerically identical, only adds syncs). One worker, queue in order:
  B14c_vitb16x_dinodef_ema_s0_r2 (RERUN of the lost run, same config/seed; scored against C2/C3 as pre-registered; its
  ep1-2 should reproduce top .80/1.00 if runs are bit-reproducible across sessions), then B16 x2.5, x0.75, SK (as
  pre-registered). Log /content/run2/run2.log, results /content/run2/results_w0.jsonl.
- Rerun check: B14c ema_s0_r2 ep1-2 reproduce the lost run EXACTLY (loss 5.465/5.974, Hind .89/.62, top .80/1.00): TPU runs are bit-reproducible across sessions/runtimes. ep3-7: nproto 1, top 1.00 (dominant collapse persists).
- B14c run 2 DONE (rerun): B14c_vitb16x_dinodef_ema_s0_r2 (existing rule, DINO default m .9 scaled 16x, x 1.61, checker
  AT RISK): dominant collapse from ep2 to ep30 (1 proto, top 1.00; never recovered) -> label D. kNN .018 / lin .033,
  rho_end_bb .59, rho_end_z .35.
  B14c SCORE: C1 HOLDS (ours H 310, max top .18). C2 HOLDS (EMA collapsed at onset and ended D). C3 HOLDS (kNN ours .044
  vs EMA .018; linear .081 vs .033; rho_end_z .87 vs .35; rho_end_bb .88 vs .59). 3/3.
  Reading: at DINO's own default settings scaled 16x on ViT-B, the existing rule destroys training (dominant collapse for
  29 of 30 epochs, backbone rank also degrades) while our rule trains cleanly from epoch 1 and keeps ~2.4x the kNN.
  The existing rule's x 1.61 is above the plain x* 1.5: the plain formula alone called it marginally stable; the
  checker's fast-teacher band called AT RISK before launch - correct.
- B16 started ~15:06 (run2 worker): B16_I_x2.5_30ep ~103 s/epoch (ep1 nproto 66, ep2 221).

## B14d pre-registration (2026-12-13 ~15:20 UTC, before launch): seed-1 replicate of B14c (ViT-B 16x, DINO default m .9)
Same configs as B14c except seed 1. Queued on the Colab v5e-1 after B16 (run3 worker, starts when the run2 worker exits).
Order: ours first, then EMA. Same TPU settings (medium, defer, SYNC_MICRO=1).
| run                          | m       | beta      | x     | checker (unchanged) |
|------------------------------|---------|-----------|-------|---------------------|
| B14d_vitb16x_dinodef_ours_s1 | .185302 | .93788462 | 13.12 | STABLE              |
| B14d_vitb16x_dinodef_ema_s1  | .9      | .93788462 | 1.61  | AT RISK             |
Predictions (same as C1-C3, seed 1): D1 ours H and top < .9 every epoch; D2 EMA not H, or top >= .4 in some ep 1-10;
D3 kNN ours >= EMA.
- 2026-12-13 ~15:36 UTC: runtime REPLACED again (fresh machine, uptime 4 min at 15:40). Lost: B16_I_x2.5_30ep in progress (only ep1-2 seen: nproto 66, 221). EMA rerun was already saved. Re-setup + relaunch: B16 (3 runs) then B14d (seed-1 pair), one worker queue.
- 15:46 UTC: re-setup on the replacement machine (same setup script, md5 53886720...); queue /content/run3 (log run3.log, results results_w0.jsonl): B16 x2.5, x0.75, SK, then B14d ours_s1, ema_s1. Starts automatically when setup prints SETUP DONE.
- run3 worker started ~15:48; B16_I_x2.5_30ep ep1-2 identical to the lost run2 attempt (bit-reproducible again).
- DECISION 2026-12-13 (user): the global stability result (Lyapunov function) goes under Future Work, not Limitations. The theory section still states plainly that the m-beta condition is a local (linearised) stability result around the balanced state.

## B17 pre-registration (2026-12-13 ~16:35 UTC, before launch): optimiser robustness, ViT-S 16x DINO-default, Kaggle 2xT4
Question: is the 16x result an artefact of AdamW + sqrt LR scaling? 2x2 design, ViT-S/12 (vits96), ImageNet-100 96 px,
bs 4096 (32 micro-batches of 128), lr 5e-4 x 4 = 2e-3 (same for both optimisers), 2-epoch warm-up then constant,
30 epochs (~900 steps), tau_t .04, beta .996^16 = .93788, seed 0. Script kaggle_dino_b17.py (from the B15 worker).
LAMB = timm-style (bias-corrected Adam moments, eps 1e-6, decay added to the update, layer-wise trust ratio on decayed
params only); CPU check vs timm.optim.Lamb: max |diff| 6e-8 after 50 steps.
| run                     | rule     | m       | x     | opt   | checker |
|-------------------------|----------|---------|-------|-------|---------|
| B17_vits16x_ours_adamw  | ours     | .185302 | 13.12 | AdamW | STABLE  |
| B17_vits16x_ours_lamb   | ours     | .185302 | 13.12 | LAMB  | STABLE  |
| B17_vits16x_ema_adamw   | existing | .9      | 1.61  | AdamW | AT RISK |
| B17_vits16x_ema_lamb    | existing | .9      | 1.61  | LAMB  | AT RISK |
Predictions (the m-beta loop is set by the EMA rates, not the optimiser):
- O1: both "ours" runs end H (cut-off 92) with top < .9 every epoch.
- O2: both EMA-rule runs are not cleanly healthy: final label not H, or top >= .4 in some epoch 1-10.
- O3: within each optimiser, kNN ours >= EMA rule.
- Reported, not predicted: whether LAMB changes kNN/linear vs AdamW for our rule (large-batch accuracy cost).
- B16 run 1 DONE: B16_I_x2.5_30ep: H (447 protos, top .01), kNN .090 / lin .187 (10-ep: kNN .062 TPU / .064 GPU, lin ~.135). L1 HOLDS (H and kNN .090 > .064). x0.75 started: ep1-4 nproto 6-8, top .23-.74 (partial track, as at 10 ep).
- B17: first launch (dino-b17, 16:19) sat queued ~45 min, cancelled by the user; relaunched unchanged (md5 1aeeb26c...) as dino-b17b at 17:05 UTC.
- B16 run 2 DONE: B16_I_x0.75_30ep: P (42 protos < 92; plateau at 42 from ep25), kNN .061 / lin .133 (10-ep: 13-16
  protos, kNN .037-.042). L2 HOLDS (not H after 3x longer training: partial collapse persists, as the theory says with
  x fixed below x*). L4 HOLDS narrowly: kNN gap x2.5 - x0.75 = .090 - .061 = .029 (>= .027; linear gap .187 - .133 = .054).
  Note: usage grows slowly (8 -> 42) but saturates far below healthy (447).
- B16 run 3 started: SK+iBOT+KoLeo on the TPU, ~170 s/epoch; ep2 826 protos (healthy track).
- B16 run 3 DONE: B16_SK_t0.04_30ep (SK + iBOT + KoLeo, modern ViT-S, TPU): H (1519 protos >= 243, top <= .02 all run),
  kNN .101 / lin .205 (10-ep GPU: 1534 protos, kNN .080, lin .152). L3 HOLDS (flag: first SK+iBOT run on the TPU, no SK
  parity test; its 30-ep usage matches the 10-ep GPU run closely, 1519 vs 1534).
- B16 COMPLETE, 4/4 predictions hold: L1 (x2.5 H, kNN .090 > .064), L2 (x0.75 still P at 30 ep: 42 protos),
  L3 (SK H, kNN .101 > .080), L4 (gap .029 >= .027). Healthy runs keep improving with 3x training; the partial run
  stays partial; the SK/DINOv2-style recipe is the best of all (kNN .101, lin .205).
- B14d started ~19:05: ours_s1 ep1 top .24, ep2 .16, 45 protos (no collapse so far).
- B14d run 1 DONE: B14d_vitb16x_dinodef_ours_s1: H (361 protos), max top .24 (ep1) and <= .16 from ep2, kNN .046 /
  lin .086, rho_end_z .89 (s0: H 310, max top .18, kNN .044 / lin .081, rho_z .87). D1 HOLDS. Two seeds agree closely.
- B14d run 2 onset: B14d_vitb16x_dinodef_ema_s1: top 1.00, 1 proto from ep1 (ep1-3) -> collapse at onset; D2 HOLDS.
- B14d run 2 DONE: B14d_vitb16x_dinodef_ema_s1: dominant collapse in all 30 epochs (1 proto, top 1.00) -> D. kNN .016 /
  lin .024, rho_end_bb .55, rho_end_z .26. D2 HOLDS; D3 HOLDS (kNN ours .046 vs .016; linear .086 vs .024). B14d 3/3.
- TWO-SEED SUMMARY, ViT-B 16x from DINO's default m .9 (B14c seed 0 + B14d seed 1; all pre-registered, 6/6 hold):
  | rule (x)          | seed | label | worst top | protos | kNN  | linear | rho_end_z | rho_end_bb |
  | ours (13.1)       | 0    | H     | .18       | 310    | .044 | .081   | .87       | .88        |
  | ours (13.1)       | 1    | H     | .24       | 361    | .046 | .086   | .89       | .90        |
  | existing (1.61)   | 0    | D     | 1.00      | 1      | .018 | .033   | .35       | .59        |
  | existing (1.61)   | 1    | D     | 1.00      | 1      | .016 | .024   | .26       | .55        |
  Checker before launch: ours STABLE, existing AT RISK (x 1.61 > plain x* 1.5, fast-teacher band). Both seeds of the
  existing rule collapse at onset and never recover; both seeds of ours train cleanly. kNN ratio ~2.6-2.9x.
- TPU queue run3 finished ~22:58 UTC Dec 13 (TPU idle).

### B17 results (dino-b17b, Kaggle 2xT4, ran ~17:15 Dec 13 - ~02:30 Dec 14; 4/4 runs finished, 0 FAILED; log
kaggle_b17_stdout.txt; scored from the log)
| run (ViT-S, 16x, DINO default) | opt   | label | max top (ep1-30) | epochs top>=.9 | final protos (top) | kNN  | linear | rho_end_z | rho_end_bb |
|--------------------------------|-------|-------|------------------|----------------|--------------------|------|--------|-----------|------------|
| ours (x 13.1)                  | AdamW | H     | .15              | 0              | 324 (.02)          | .051 | .098   | .93       | .93        |
| ours (x 13.1)                  | LAMB  | H     | .35 (ep1)        | 0              | 255 (.03)          | .064 | .126   | .95       | .95        |
| existing (x 1.61)              | AdamW | D     | 1.00             | 26             | 1 (1.00)           | .021 | .038   | .40       | .61        |
| existing (x 1.61)              | LAMB  | P     | .67              | 0              | 19 (.29)           | .025 | .046   | .92       | .93        |
- O1 HOLDS: both "ours" runs H, top < .9 every epoch (AdamW peak .15; LAMB peak .35 at ep1 only).
- O2 HOLDS: both existing-rule runs not H, and both have top >= .4 within ep1-10 (AdamW: dominant collapse in 26/30
  epochs; LAMB: partial collapse, top .29-.67, 2-26 protos, never recovers to H).
- O3 HOLDS: kNN ours > existing within each optimiser (AdamW .051 vs .021; LAMB .064 vs .025; linear .098 vs .038,
  .126 vs .046).
- Reported (not predicted): LAMB improves our rule's accuracy at 16x (kNN .051 -> .064, +25%; linear .098 -> .126, +29%),
  i.e. it recovers part of the large-batch cost. LAMB also SOFTENS the existing rule's failure (dominant -> partial
  collapse; backbone rank kept, rho_bb .93) but does not rescue it (19 protos, kNN .025).
- Also: the DINO-default 16x result now replicates on a second model size (ViT-S, GPU) besides ViT-B (TPU, 2 seeds).

## CHECKER HELD-OUT SCORE, batches 12-17 (post hoc; heldout_checker.py -> heldout_checker_out.txt; 2026-12-14)
34 runs not used to build or tune the checker (constants unchanged since 2026-12-08). Outcome = final label H vs not.
| checker category | healthy | not healthy |
|------------------|---------|-------------|
| STABLE           | 17      | 0           |
| NEAR (uncertain) | 2       | 3           |
| AT RISK          | 1       | 4           |
| UNSTABLE         | 0       | 7           |
- STABLE + UNSTABLE (the confident verdicts): 24/24 correct out of sample.
- All decisive incl. NEAR-as-healthy: 26/29. Misses: ViT-B 16x thin-margin ours s1 (NEAR -> P; flagged seed-dependent)
  and SK tau .085 x2 (temperature band "escapes slowly" at ratio .85 -> stayed uniform). NOTE: Theorem A with the
  measured rho_z (threshold ~.0775) predicted the SK .085 outcome correctly (B15 S1); the checker's fixed empirical band
  edge (ratio .85) is too lenient there. Not changed post hoc; candidate refinement: use rho_z x tau_s when rho is known.
- AT RISK: 4/5 not healthy (the 1 healthy is CIFAR 16x EMA rule s1, which collapsed at onset then recovered).
- Simple rules on the 28 held-out centring runs, thresholds FIXED from the 148 training runs (no refit): checker 26/28
  (AT RISK as not-H); plain x > x* 23/28; x > 1.5 22/28; x > 1 21/28; m < .9942 20/28; DINO default m <= .9 15/28.
  The empirical bands (fast-teacher, near-boundary) add 3 correct calls over the plain formula out of sample.

## B18 pre-registration (2026-12-14, before launch): ImageNet-1k early-training stability test, Kaggle TPU v5e-8
Data: Kaggle "imagenet-object-localization-challenge" (user accepted the rules), full 1,281,167 train / 50,000 val,
decoded on the TPU host to 64 px (short side 64, centre crop; stored shuffled with a fixed seed). Models at 64 px with
patch 8 (64 tokens + CLS, the same compute per image as the 96 px / patch-12 models): ViT-B/8 (vitb64), ViT-S/8 (vits64).
Recipe as B14c/B17: K 4096, tau_t .04, tau_s .1, centring, default aug, AdamW, lr 5e-4 x lr_mult, 2-epoch warm-up,
5 epochs (16x: ~313 steps/epoch, ~1,560 steps), TPU medium precision, defer mode, SYNC_MICRO=1. One run per chip.
Script kaggle_in1k_b18.py (built by build_in1k.py from the TPU-P1 launcher + tpu_worker_in1k.py = parity-tested worker +
vitb64/vits64 + KNN_N/LIN_SUB). Evaluation: kNN with a 50k train bank (50/class) on the 50k val set; linear probe on a
50k train subset. Accuracies will be low (5 epochs, 1000 classes, 64 px): a STABILITY test, as agreed.
| chip | run                  | arch   | bs   | m       | beta      | x     | checker |
|------|----------------------|--------|------|---------|-----------|-------|---------|
| 0    | B18_vitb16x_ours_s0  | ViT-B  | 4096 | .185302 | .93788462 | 13.12 | STABLE  |
| 1    | B18_vitb16x_ema_s0   | ViT-B  | 4096 | .9      | .93788462 | 1.61  | AT RISK |
| 2    | B18_vitb16x_ours_s1  | ViT-B  | 4096 | .185302 | .93788462 | 13.12 | STABLE  |
| 3    | B18_vitb16x_ema_s1   | ViT-B  | 4096 | .9      | .93788462 | 1.61  | AT RISK |
| 4    | B18_vitb1x_s0        | ViT-B  | 256  | .9      | .996      | 25    | STABLE  |
| 5    | B18_vits16x_ours_s0  | ViT-S  | 4096 | .185302 | .93788462 | 13.12 | STABLE  |
| 6    | B18_vits16x_ema_s0   | ViT-S  | 4096 | .9      | .93788462 | 1.61  | AT RISK |
| 7    | B18_vits1x_s0        | ViT-S  | 256  | .9      | .996      | 25    | STABLE  |
Labels: D if top >= .9; U if Hind > .8; H if nproto >= 0.4 x the 1x reference of the same arch (at epoch 5); else P.
Predictions (checker verdicts; narrowed claim "prevents persistent / dominant collapse"):
- N1: every "ours" run ends H and has top < .9 at every epoch.
- N2: every existing-rule run is not cleanly healthy: final label not H, or top >= .4 in some epoch 1-5.
- N3: kNN ours > existing rule, per arch and seed.
- N4: both 1x references end H.
- Reported, not predicted: linear probe, rho_end_z, the large-batch accuracy cost vs 1x.
Fallback: if one-process-per-chip pinning fails, runs go sequentially on one chip in the order ViT-S ours, ViT-S EMA,
ViT-B ours s0, ViT-B EMA s0, ViT-S 1x, ViT-B 1x; predictions are scored on whichever runs complete; missing runs are
reported as missing.
- B18 rehearsed on CPU (LOCAL_TEST): pinned path launched 2 workers (killed by the sandbox's memory cap, ViT-B on CPU ~6.5 GB/process); sequential path ran the ViT-S pair end to end (train, kNN, linear probe, rho, gamma, summary). Launched on Kaggle TPU v5e-8 as dino-in1k-b18 at 14:14 UTC Dec 14 (script md5 015d3eaa...), competition data attached.
- B18 first launch (dino-in1k-b18, 14:14 Dec 14) sat queued ~30 h; API cancel denied, cancelled by the user in the Kaggle UI; relaunched unchanged (md5 015d3eaa...) as dino-in1k-b18b at 20:19 UTC Dec 15.
- B18 second launch (dino-in1k-b18b, 20:19 Dec 15) sat queued ~9 h, cancelled by the user; relaunched unchanged (md5 015d3eaa...) as dino-in1k-b18c at 05:24 UTC Dec 16.
- B18 third launch (dino-in1k-b18c, 05:24 Dec 16) sat queued ~10 h, cancelled by the user; relaunched unchanged (md5 015d3eaa...) as dino-in1k-b18d at 15:40 UTC Dec 16.

## B19: more comparisons for the batch-scaling table (Kaggle 2xT4). PRE-REGISTERED before launch, 2026-12-17.
Purpose: the paper's main table had 5 settings against one baseline. B19 adds a second ViT-S seed, completes the
CIFAR-10 sweep for our rule, adds a second dataset for ResNet-18, and tests the obvious alternative fix "just use a
smaller fixed centre momentum". Script kaggle_dino_b19.py (kaggle_dino_b17.py with a new config block and a CIFAR-100
download); CPU dry run of the ViT-S and CIFAR-10 paths before launch (CIFAR-100 cannot be fetched in the sandbox).
Checker verdicts were computed before writing the predictions.
| run                           | setting                                              | x     | checker  |
|-------------------------------|------------------------------------------------------|-------|----------|
| B19_vits16x_ours_adamw_seed1  | ViT-S/12 IN-100 16x, m .9^16, AdamW, 30 ep, seed 1    | 13.1  | STABLE   |
| B19_vits16x_ema_adamw_seed1   | same, m .9 (standard rule), seed 1                    | 1.61  | AT RISK  |
| B19_KB8_ours                  | CIFAR-10 r18 recipe, 8x, m .9^8                        | 18.0  | STABLE   |
| B19_KB24_ours                 | CIFAR-10 r18 recipe, 24x, m .9^24                      | 10.0  | STABLE   |
| B19_KB32_fixedm0.5            | CIFAR-10 32x, teacher scaled, centre fixed at .5      | 4.15  | STABLE (1-beta .12, outside validated scope) |
| B19_KB32_fixedm0.8            | CIFAR-10 32x, teacher scaled, centre fixed at .8      | 1.66  | AT RISK  |
| B19_C100_KB32_emarule         | CIFAR-100 r18 recipe, 32x, m .9 (standard rule)       | 0.83  | UNSTABLE |
| B19_C100_KB32_ours            | CIFAR-100 r18 recipe, 32x, m .9^32                     | 8.0   | STABLE   |
Predictions:
- V1: ViT-S ours seed 1 ends healthy (nproto >= 92, the tau .04 ImageNet-100 cut-off) with top < .9 at every epoch.
- V2: ViT-S standard rule seed 1 is not healthy at the end, or has top >= .4 in some epoch 1-10.
- V3: kNN ours > standard rule (seed 1).
- K1: KB8_ours and KB24_ours never reach dominant collapse (top < .9 at every epoch) and end healthy
  (nproto >= 423 = 0.4 x the m .9 recipe reference 1058) with kNN >= .78.
- K2: KB32_fixedm0.5 ends healthy (nproto >= 423, kNN >= .75). Lower confidence: the teacher is far faster than the
  validated range.
- K3: KB32_fixedm0.8 collapses at onset (top >= .9 or nproto < 20 in some epoch 1-3). Its final state is reported,
  not predicted.
- C1: C100 standard rule collapses at onset (as K3's criterion) and ends with kNN at least 20 points below C100 ours.
- C2: C100 ours never reaches dominant collapse and ends with at least 5x the prototypes in use of the standard-rule run.
Reading if K2 holds and K3 holds: a fixed smaller m works exactly when it satisfies the condition, so the condition, not
the particular rule, is what matters; m -> m^k is the choice that preserves x.
- B19 launched on Kaggle 2xT4 as dino-b19 at 09:41 UTC Dec 17 (script md5 f09495ba...). CPU dry run of the ViT-S (seed 1) and CIFAR-10 KB paths passed. Expected ~9 h once it starts.

## B20: no-scaling and ViT-S Sinkhorn-Knopp baselines (Kaggle 2xT4). PRE-REGISTERED before launch, 2026-12-17.
Purpose: two baselines a reviewer will ask for in the batch-scaling table. Script kaggle_dino_b20.py (B19 script with a
new config block); CPU dry run of the no-scaling CIFAR path and the SK ViT-S path passed.
| run                         | setting                                                            | x per step | checker |
|-----------------------------|--------------------------------------------------------------------|------------|---------|
| B20_KB32_noscale (seeds 0,1)| CIFAR-10 r18 recipe, batch 2048 (32x), beta .996 and m .9 UNCHANGED | 25         | STABLE  |
| B20_vits16x_noscale_adamw   | ViT-S/12 IN-100, batch 4096 (16x), beta .996 and m .9 unchanged     | 25         | STABLE  |
| B20_vits16x_ema_SK          | ViT-S/12 IN-100 16x, Sinkhorn-Knopp, beta .996^16 (standard rule)   | -          | SK: m-beta loop absent; tau ratio .4 escapes |
Predictions:
- N1: the three no-scaling runs never reach dominant collapse (top < .9 at every epoch) and end healthy
  (CIFAR: nproto >= 423; ViT-S: nproto >= 92). The centring condition holds because x per step is unchanged.
- N2: the accuracy of no scaling relative to our rule is NOT predicted. Both readings were written down beforehand:
  (a) no scaling is clearly worse than ours (kNN lower by more than 1 point on CIFAR, or by more than 10% relative on
  ViT-S): three tiers, standard rule collapses / no scaling healthy but weaker / ours best. (b) no scaling matches
  ours: the claim narrows to "if the teacher momentum is scaled, the centre momentum must be scaled too". The only
  earlier data point is 2x (B4): no scaling .507 vs ours .490/.525.
- N3: ViT-S with Sinkhorn-Knopp under the standard rule never reaches dominant collapse and ends with nproto >= 92,
  unlike centring under the same rule (B17: 1 prototype).
- B20 launched on Kaggle 2xT4 as dino-b20 at 09:51 UTC Dec 17 (script md5 6d8a4daf...); queued behind B19, which started running at about 09:45.

## CORRECTIONS from the adversarial paper review (2026-12-17). The entries above are left as written; these supersede them.
- C-1 (B6/B7, line "Seed 0 of 32x (B6) ran 100 ep and stayed at 2 prototypes"): WRONG. kaggle_b6a_stdout.txt has only 10
  epoch lines for KB32_emarule_m0.9 before DONE; the worker stops a run when the loss is not finite. So the 32x
  standard-rule runs DIVERGED after 10 epochs (seed 0) and 6 epochs (seed 1), and the 24x run after 5. Their kNN / linear
  numbers (.301/.298, .301/.224, .283/.273) and prototype counts (2, 3, 1) are from the state at divergence, not from
  epoch 100. "Permanent collapse" at 24-32x is therefore not observed: these runs collapsed onto one prototype from the
  first epoch and diverged before the predicted schedule crossover (epoch 13.5), which was never tested. Persistence IS
  observed at 16x on ViT-B and ViT-S (one prototype for 29-30 of 30 epochs).
- C-2 (checker held-out score): the 24/24 confident verdicts are out of 34 later runs, 6 of them Sinkhorn-Knopp; among
  the 28 centring runs the confident verdicts are 21/21. The SK category mapping was written on 12-14, after the
  outcomes. 10 of the 28 repeat an earlier setting with a new seed or more epochs. Only B14c, B14d and B17 (8 runs, 8/8)
  had checker verdicts registered before launch.
- C-3 (checker description): for a fast teacher (1-beta > .03) the code compounds the margins, so STABLE needs
  x > 1.35 x 1.2 = 1.62 x*. The checker has five empirical constants (1.2, 1.35, the .03 cut-off, ratio bands .6/.85),
  calibrated on the first 148 runs, so its scores on those runs are in-sample.
- C-4 (Fig. 1 of the paper drew a healthy point for our rule at 8x): no such run existed before B19.
- C-5 (label robustness): accuracy of Eq. 1 is .986/.980/.959 at relative cut-offs .2/.3/.4 and .885 at .5, so the labels
  are not invariant to the cut-off.
- C-6 (accuracy cost of partial collapse): the ~10-point CIFAR gap is from 20-epoch runs that also differ in beta; the
  100-epoch pair at equal beta (L_b0.996_x1.25 vs x2.5) differs by 2.1 points (.638 vs .659).
- Theory notes: Theorem B has an exact criterion, stable iff x > x* - Delta with
  Delta = eps_m (kappa + eps_m) / (g_s (g_s + kappa + eps_m)); in discrete time with a student that tracks its target
  within a step the boundary is x > x*/beta (Jury test; matches disc_check.py at a = 1: 1.549, 1.604, 1.709 for
  kappa .03, .062, .12). At 16x the standard rule's x = 1.61 sits on that boundary (1.60).

### Round-2 additions from the adversarial paper review (2026-12-17)
- C-7 Prospective split of the 148 boundary runs (analysis/baselines.py, runs split by source log). 44 runs come from
  R, R2 and B1, which were run while the gain-based variant x* = gamma - 1 was still the registered rule. 104 runs come
  from B2 onward, after the parameter-free x* = tau_s/tau_t - 1 was adopted. Eq. (1) is right on 42/44 of the early
  runs and on 100/104 of the later ones (93/94 with beta >= .97; 49/50 near the boundary with beta >= .97).
- C-8 Labelling rule: B1-B2 used the absolute cut-off N0 = 150 (Eq. (1) scores .920 in scope under it, against .978
  with the relative 0.4 rule). The relative rule became primary at B4. The paper now states this.
- C-9 Checker held-out claim narrowed in the paper to 21/21 confident verdicts on the 28 later centring runs. The six
  SK runs are reported separately (temperature bands right 4/6), because the SK mapping was written after the outcomes.
- C-10 Gradient accumulation: the centre is updated once per full batch from the whole-batch mean. SK and BatchNorm
  act within each chunk (512 images on CIFAR-10, 128 on ImageNet-100). The paper now states this.
- C-11 "It suffices to scale m" was too strong (the standard rule at 16x satisfies Eq. (1) and collapses; B14 from
  m .99 ended partial in one seed). The paper now says the rule keeps x far above the boundary from DINO's defaults.

## B20 RESULTS (Kaggle dino-b20, COMPLETE; log kaggle_b20_stdout.txt; scored 2026-12-17 17:10 UTC)
| run                        | epochs | label | nproto end | max top | Hind end | kNN  | linear |
|----------------------------|--------|-------|------------|---------|----------|------|--------|
| B20_KB32_noscale           | 100    | U     | 39         | .23     | .92      | .493 | .629   |
| B20_KB32_noscale_seed1     | 100    | U     | 39         | .25     | .94      | .482 | .612   |
| B20_vits16x_noscale_adamw  | 30     | H     | 290        | .23     | .46      | .038 | .083   |
| B20_vits16x_ema_SK         | 30     | H     | 1431       | .06     | .50      | .047 | .087   |
Scores against the pre-registered predictions:
- N1 PARTLY HELD. No dominant collapse in any of the three no-scaling runs (top <= .25 at every epoch), as predicted
  from x = 25. End health: ViT-S held (290 >= 92). **CIFAR-10 MISSED in both seeds**: the runs end with 39 prototypes
  and Hind .92 / .94, which is label U (still near the uniform state), not healthy. The checker's STABLE verdict is
  therefore wrong for these two runs as a prediction of the final label.
- N2 reading (a): no scaling is clearly worse than ours. CIFAR-10 32x: .493 / .482 against ours .834 / .836 (34 to 35
  points). ViT-S 16x: .038 against ours .051 (25% lower). At 2x (B4, BS512_none) no scaling had matched ours
  (.507 against .490 / .525, 324 prototypes). Three tiers at large k: standard rule collapses, no scaling stays
  near uniform or is weaker, ours is best.
- N3 HELD. ViT-S with SK under the standard rule: top <= .06 at every epoch, 1431 prototypes, kNN .047 (centring under
  the same rule: 1 prototype, kNN .021; ours with centring: .051).
Post hoc reading of the N1 miss (not predicted, labelled as such): with beta unscaled the teacher moves 32 times less
per epoch, and the rate of leaving the uniform state is proportional to the teacher's rate (Theorem A). The base-batch
recipe leaves the uniform state after about 3 epochs, which scales to about 96 epochs at 32x. The logs agree in kind:
Hind stays at .99 until about epoch 30 and has fallen only to .92 / .94 by epoch 100. The checker does not model the
time needed to leave the uniform state when the number of steps shrinks, which is a gap in it.
- 2026-12-17 ~17:20 UTC: adversarial paper review closed. Theory, evidence and reviewer judges all CONCEDE on round 3 (reviewer score 7/10, capped by experimental scale). Paper v0.9 = round 3 + their last nits + B20 numbers.

## B21: fast-teacher margin sweep and third seed at 32x (Kaggle 2xT4). PRE-REGISTERED before launch, 2026-12-17 17:28 UTC.
Purpose: the reviewer judge's remaining objection that the fast-teacher margin (checker constant 1.35) is empirical, and
thin seeds on the headline CIFAR-10 row. Script kaggle_dino_b21.py (md5 7beb24eb...; the B20 script with a new config block;
no new code paths: constant-beta runs as B3's F_ runs, recipe runs as B6/B7).
Runs (19): constant beta, tau_t .04 (x* = 1.5), ResNet-18 CIFAR-10, 20 epochs, r = x / x*.
- beta = .996^16 = .93788 and beta = .996^32 = .87963 (the teacher momenta of the 16x and 32x scale-ups):
  r in {1.0, 1.15, 1.3, 1.45, 1.6, 2.0, 3.0}. The r = 3.0 run is the reference for the relative label (cut-off .4 x its
  prototype count), fixed here before the results.
- beta = .95: r = 1.25 (seed 0) and r = 1.333 (x = 2.0, seeds 1 and 2). Existing data: r 1.17 fails 3/3, r 1.33 healthy
  1/1 (66 vs cut-off 48), r 1.67 healthy 3/3.
- B21_KB32_ours_seed2 and B21_KB32_emarule_seed2: third seed of the 32x pair of Table 1.
Checker verdicts (computed before launch): r 1.0 UNSTABLE; r 1.15, 1.3 (and .95 at 1.25, 1.33) AT RISK; r 1.45, 1.6 NEAR;
r 2.0, 3.0 STABLE; KB32 ours STABLE; KB32 standard rule UNSTABLE at onset.
Predictions:
- M1 (monotone): at each beta the final label is monotone in r, so there is one crossing r_c(beta) on the grid.
- M2 (checker, confident verdicts): r = 1.0 is not healthy and r = 2.0 is healthy at both betas (4 runs).
- M3 (checker, AT RISK): r = 1.15 is not healthy at both betas. Not predicted: r = 1.3, 1.45, 1.6 (they bracket the
  answer), and the .95 runs at 1.25 and 1.33.
- M4 (the question; both readings written beforehand). (a) The discrete-time boundary x*/beta predicts r_c = 1.07 at
  beta .938 and 1.14 at beta .880, so the crossing would fall in (1.0, 1.15]. The existing beta .95 data already
  contradict this (r 1.17 fails against a predicted 1.05), so the expectation is (b): the crossing is above the
  discrete boundary and grows with the teacher's rate. Extrapolating the existing brackets (beta .97: below 1.17;
  beta .95: in (1.17, 1.33]) roughly linearly in 1 - beta gives the guess r_c in (1.15, 1.45] at beta .938 and in
  (1.3, 2.0] at beta .880. If r_c at beta .880 is above 1.35 the checker's fixed factor is too small for the fastest
  teachers and should become a function of 1 - beta. Whatever the outcome, the paper reports the measured brackets.
- M5 (third seed): KB32 ours ends healthy (nproto >= 423) with kNN within 2 points of .835; the standard rule reaches
  top >= .9 in the first 3 epochs and its loss diverges before epoch 14.
- B21 launched on Kaggle 2xT4 as dino-b21 at 17:29 UTC Dec 17 (free slot after B20; B19 still running). Estimated 2.7 h.

## B22: Sinkhorn-Knopp at tau_t .085 for 30 epochs; third ViT-S seed at 16x (Kaggle 2xT4). PRE-REGISTERED 2026-12-17 17:35 UTC, before launch (launch waits for B19 to free a slot).
Purpose: the reviewer judge's points that the SK check at .085 was too short (10 epochs) to separate "stays uniform"
from "slow escape", and that the ViT-S rows have thin seeds. Script kaggle_dino_b22.py (md5 ddee9708...; B20 script with
a new config block; no new code paths).
| run                           | setting                                                                 | est. time |
|-------------------------------|-------------------------------------------------------------------------|-----------|
| B22_M_SK_t0.085_ep30          | ModernViT-S, ImageNet-100, SK + iBOT + KoLeo, tau_t .085, 30 epochs (B15 setting, 3x longer; the lr schedule is stretched to 30 epochs) | ~6 h |
| B22_vits16x_ours_adamw_seed2  | ViT-S/12 16x, m .9^16, beta .996^16, AdamW, seed 2                       | ~3 h |
| B22_vits16x_ema_adamw_seed2   | same with m .9 (standard rule), seed 2                                   | ~3 h |
Predictions:
- S1: the point prediction recorded for B15 (threshold .0775 from rho at initialisation) says the SK run stays uniform:
  Hind > .8 at epoch 30 (label U). The two other readings are written here beforehand. The checker's band (ratio .85)
  says slow escape. The paper's interval rule (rho x tau_s between about .0775 at initialisation and about .09 at the
  end of escaped SK runs) leaves .085 undecided. If the run escapes, we report the first epoch with Hind < .9, state
  that the point estimate from rho at initialisation failed, and keep only the interval reading in the paper.
- V2: ours ends healthy (nproto >= 92, top < .9 at every epoch). The standard rule reaches top >= .9 within the first
  5 epochs and does not end healthy. kNN of ours is above kNN of the standard rule.

## B23: Colab A100 batch (user's A100, 9 compute units/h, 123 units at start). PRE-REGISTERED 2026-12-17 17:58 UTC (runtime clock), before launch.
Worker: tpu_worker_in1k.py (md5 36004ed6...; the TPU-P1 parity-tested worker, which also supports CUDA) with BACKEND=cuda,
AUTOCAST=bf16 (backbone in bf16, DINO head fp32), chunks of 512 images. DEVIATION from the GPU rows of Table 1, which used
the GPU worker with fp16 autocast and chunks of 128: for ViTs this changes numerics only (no batch norm, the centre is
averaged over the full batch, no SK here).
Throughput probe (synthetic 64 px data, batch 4096, 16 timed steps): ViT-S/8 bf16 chunk 512: 1.93 s/step (~2,120 img/s,
~10 min per ImageNet-1k epoch); ViT-B/8 bf16 chunk 256: 4.43 s/step (~920 img/s, ~23 min/epoch); ViT-S fp32 chunk 128:
7.99 s/step (bf16 is required).
Jobs, run back to back in this order (an ImageNet-1k job is skipped forward until its data is ready):
| job | run                           | data / arch               | batch | m        | beta      | x     | epochs | checker |
|-----|-------------------------------|---------------------------|-------|----------|-----------|-------|--------|---------|
| L   | B23_in100_vits16x_ours_ep100  | ImageNet-100, ViT-S/12 96 | 4096  | .185302  | .93788462 | 13.12 | 100    | STABLE  |
| I   | B23_in1k_vits16x_ours         | ImageNet-1k 64 px, ViT-S/8| 4096  | .185302  | .93788462 | 13.12 | 5      | STABLE  |
| I   | B23_in1k_vits16x_ema          | same                      | 4096  | .9       | .93788462 | 1.61  | 5      | AT RISK |
| I   | B23_in1k_vits1x               | same                      | 256   | .9       | .996      | 25    | 5      | STABLE  |
| L   | B23_in100_vits16x_ema_ep100   | ImageNet-100, ViT-S/12 96 | 4096  | .9       | .93788462 | 1.61  | 100    | AT RISK |
Recipe otherwise as B17/B18: tau_t .04 constant, tau_s .1, K 4096, centring, default augmentation, AdamW, lr 5e-4 x 4 at
16x (x 1 at 1x), 2-epoch warm-up then cosine. ImageNet-1k data prep as B18 (short side 64, centre crop, stored shuffled);
kNN bank 50k, linear probe on a 50k subset for ImageNet-1k; kNN bank 20k for ImageNet-100 (as every earlier ImageNet-100 run).
Predictions:
- I1-I4 = B18's N1-N4 restricted to ViT-S: ours ends H with top < .9 at every epoch; the standard rule is not cleanly
  healthy (final label not H, or top >= .4 in some epoch 1-5); kNN ours > standard; the 1x reference ends H.
- L1: ours stays healthy for all 100 epochs (top < .9 every epoch, final H).
- L2 (persistence): the standard rule, which put every image on 1 prototype for 29-30 of 30 epochs in B17/B19, is still
  not healthy at epoch 100. If it recovers, we report the epoch at which nproto first exceeds the healthy cut-off.
- L3: final kNN of ours exceeds the standard rule by more than 3 points. The level ours reaches is reported, not predicted
  (my guess before the run: 10 to 15%, against 5.1% at 30 epochs).
- B23: the first start (17:59:45 UTC) did nothing: the job script was named queue.py and shadowed the stdlib `queue` module, so the data-prep process imported it instead (no run started, no GPU time used by it). Renamed to b23_jobs.py and restarted at 18:05:13 UTC; ImageNet-100 prep (threads instead of a process pool) decoded in 101 s. ImageNet-1k jobs wait for data (no Kaggle key on the runtime yet; prep_in1k.py reads the competition zip directly, tested on a synthetic zip in the same layout).
- B23: the user saved their Kaggle token on the runtime (via a notebook cell; Colab secrets are not readable from the API session). ImageNet-1k zip download started 18:16:20 UTC (~150 MB/s), prep_in1k.py chained after it. B23_in100_vits16x_ours_ep100 at ep7 at 18:16: nproto 164, top .04, 57 s/epoch.
- B23: ImageNet-1k zip downloaded 18:16-18:34 UTC (166.5 GB; 1,281,167 train, 50,000 val). The thread-based prep ran at ~300 img/s (GIL-bound), so it was restarted at 18:43 with a 10-process pool (~2,500 img/s). B23_in100_vits16x_ours_ep100 at ep37 (18:44): nproto 375, top .02.
- B19 COMPLETE (log saved 18:52 UTC; scoring pending). B22 launched on Kaggle 2xT4 as dino-b22 at 18:52 UTC (script md5 ddee9708...; GPU quota 25.3 of 45 h used before launch). B23 ImageNet-1k prep at 257k/1.28M train images at 18:52 (~470 img/s: the train set is read in shuffled order, so zip reads are random seeks), expected done ~19:30, before the ImageNet-100 run ends (~19:50).
- B23 19:05 UTC: ImageNet-1k prep at 577k/1.28M train images (~490 img/s, 0 bad so far), expected done ~19:30; ImageNet-100 ours at ep59, nproto 365, top .02. 69 GB disk free (zip kept).

## B19 RESULTS (Kaggle dino-b19, COMPLETE; log kaggle_b19_stdout.txt; scored 2026-12-17 19:10 UTC)
| run                           | epochs | label | nproto end | max top | kNN   | linear | note |
|-------------------------------|--------|-------|------------|---------|-------|--------|------|
| B19_vits16x_ours_adamw_seed1  | 30     | H     | 359        | .29     | .051  | .096   | |
| B19_vits16x_ema_adamw_seed1   | 30     | P     | 19         | .52     | .024  | .042   | 4-8 prototypes in epochs 1-10 |
| B19_KB8_ours                  | 100    | H     | 854        | .21     | .861  | .886   | |
| B19_KB24_ours                 | 100    | H     | 942        | .44     | .843  | .871   | onset dip to 9 prototypes, recovered by ep10 |
| B19_KB32_fixedm0.5            | 100    | H     | 778        | .52     | .828  | .851   | onset dip to 2 prototypes at ep2, 407 by ep30 |
| B19_KB32_fixedm0.8            | 6      | D->div| 5          | 1.00    | .308  | .295   | top 1.00 at ep1, loss NaN after ep6 (diverged) |
| B19_C100_KB32_emarule         | 6      | D->div| 1          | 1.00    | .098  | .126   | top 1.00 from ep1, diverged after ep6 |
| B19_C100_KB32_ours            | 100    | H     | 854        | .42     | .411  | .534   | onset dip to 9 prototypes, recovered |
Scores (8 of 8 predictions held; K1 covers two runs):
- V1 HELD (359 >= 92, top <= .29). V2 HELD (final 19 < 92, and top .52 >= .4 at ep2). V3 HELD (.051 > .024).
- K1 HELD for both (8x: 854, kNN .861; 24x: 942, kNN .843; top < .9 throughout).
- K2 HELD (778 >= 423, kNN .828 >= .75), despite the teacher being outside the validated range.
- K3 HELD (top 1.00 at ep1). Final state: diverged after 6 epochs, like the 24x and 32x standard-rule runs.
- C1 HELD (top 1.00 at ep1; kNN .098 vs .411, 31 points). C2 HELD (never dominant; 854 vs 1 prototypes).
Reading (as written beforehand for K2+K3): a fixed smaller centre momentum works exactly when it meets the condition
with the fast-teacher margin (m .5: x/x* 2.77, healthy; m .8: x/x* 1.11, collapses and diverges), so the condition, not
the particular rule, is what matters. m -> m^k is the choice that keeps x near its base value.
Two-seed means for the ViT-S AdamW 16x row of Table 1: ours kNN 5.1, linear 9.7, prototypes 342; standard rule kNN
2.25, linear 4.0, prototypes 1 (seed 0) and 19 (seed 1).
Not predicted, noted: our rule at 24x and 32x (CIFAR-10 and CIFAR-100) shows an onset dip to about 9 prototypes before
recovering by epoch 10, as the 32x CIFAR-10 runs did; at 8x there is no dip (minimum 25).

## B23 RESULT 1: B23_in100_vits16x_ours_ep100 (Colab A100, 18:08:43-19:45:13 UTC, 5790 s; log colab_b23_B23_in100_vits16x_ours_ep100.txt)
ep1 35 prototypes (top .29), ep10 244, ep20 344, ep30 362, ep50 372, ep100 376 (top .01). Max top .29 (ep1). kNN .076,
linear .162 (50k subset), rho_end_z .952, gamma 2.03. Final label H (376 >= 179).
- L1 HELD (top < .9 every epoch, final H).
- Level reached: kNN 7.6% at 100 epochs against 5.1% at 30 epochs (two-seed mean); linear 16.2% against 9.7%. This is
  BELOW my recorded guess of 10 to 15% kNN. The recipe (constant tau_t .04, no multi-crop, 96 px, ~3,100 updates at
  batch 4,096) limits accuracy; the run is a stability test, as the paper says.
- Not predicted, noted: uniqW (weight-level distinct prototypes, Govindarajan et al.) falls from 4096 to 389 over the
  run while the number of prototypes in use stays at ~375 from epoch 30 on.
- L2 and L3 wait for B23_in100_vits16x_ema_ep100 (last in the queue).
- Queue: B23_in1k_vits16x_ours started 19:45:13 UTC; ImageNet-1k prep finished with 0 bad images (2,700 s).
  ImageNet-1k ours ep1: 312 prototypes, top .03, 666 s/epoch.
## B23 RESULT 2: B23_in1k_vits16x_ours (ImageNet-1k, ViT-S/8 64 px, 16x, our rule; 19:45:13-20:36:26 UTC, 3073 s)
nproto 312, 352, 352, 349, 349 over epochs 1-5; top <= .03 every epoch; kNN .030 (50k bank), linear .068 (50k subset);
rho_end_z .942. I1 (ours H): top < .9 every epoch HELD; the H label waits for the 1x reference (cut-off .4 x its count).
The standard-rule run started 20:36:26; its epoch 1 already shows 63 prototypes with top .17 (ours: 312, .03).

## B21 RESULTS (Kaggle dino-b21, COMPLETE; log kaggle_b21_stdout.txt; scored 2026-12-17 21:15 UTC)
Constant-beta sweep, tau_t .04, ResNet-18 CIFAR-10, 20 epochs, r = x / x*. Cut-off = .4 x the r=3.0 run at the same
beta (beta .938: 108 -> 43.2; beta .880: 71 -> 28.4; beta .95: existing 48). Final nproto (label):
| r     | beta .93788 (16x) | beta .87963 (32x) |
|-------|-------------------|-------------------|
| 1.0   | 10 (P)            | 6 (P), top .96 at some epoch |
| 1.15  | 43 (P, 0.2 under the cut-off) | 26 (P) |
| 1.3   | 44 (H, 0.8 over the cut-off)  | 26 (P) |
| 1.45  | 84 (H)            | 26 (P) |
| 1.6   | 89 (H)            | 38 (H) |
| 2.0   | 97 (H)            | 60 (H) |
| 3.0   | 108 (ref)         | 71 (ref) |
beta .95: r 1.25 -> 37 (P); r 1.333 seeds 1 and 2 -> 64, 94 (H). (Earlier: r 1.17 P 3/3, r 1.333 seed 0 H 66.)
KB32 seed 2: ours 900 prototypes, kNN .835, linear .859, max top .42; standard rule top .99 at ep1, 1 prototype from
ep2, diverged after 10 epochs (kNN .261, linear .219).
Scores (5 of 5 held):
- M1 HELD: labels are monotone in r at every beta.
- M2 HELD (4/4): r 1.0 not healthy and r 2.0 healthy at both betas.
- M3 HELD: r 1.15 not healthy at both betas (at beta .938 by 0.2 of a prototype under the cut-off).
- M4: reading (b) HELD and reading (a) REJECTED. The discrete boundary 1/beta (1.066 at .938, 1.137 at .880) is well
  below the measured crossings. Measured brackets of r_c: beta .97 below 1.17; beta .95 in (1.25, 1.33]; beta .938 in
  (1.15, 1.3] by label, with the step in prototype count between 1.3 (44) and 1.45 (84); beta .880 in (1.45, 1.6].
  Both inside the recorded guesses ((1.15, 1.45] and (1.3, 2.0]). Because r_c at beta .880 exceeds 1.35, the checker's
  fixed fast-teacher factor is too small for the fastest teachers, as the pre-registration said it would be in that case.
  Post hoc (not predicted): r_c is roughly 1 + 5(1 - beta) over beta .97 to .88.
- M5 HELD: ours seed 2 healthy (900 >= 423, kNN .835); standard rule top .99 at ep1 and diverged before epoch 14.
Checker on the 19 runs: confident verdicts 6/6 (r 1.0 UNSTABLE, r 2.0 and 3.0 STABLE at both betas); NEAR 3/4 healthy
(miss: beta .880 r 1.45, P); AT RISK correct 4/7 (misses: beta .938 r 1.3 by one prototype, beta .95 r 1.333 x2).
Consequence for the paper: the standard rule at 16x has x = 1.07 x*, below the measured crossing at that teacher speed,
which explains its collapse directly. Our rule keeps x at 8.7 x* (16x) and 5.35 x* (32x), far above every crossing.
Three-seed means for the CIFAR-10 32x row: standard kNN 28.8, linear 24.7, prototypes 2; ours kNN 83.5, linear 86.0,
prototypes 887; gain 54.7 points.
## B23 RESULT 3: B23_in1k_vits16x_ema (ImageNet-1k, ViT-S/8 64 px, 16x, standard rule; 20:36:26-21:26:00 UTC)
nproto 63, 89, 99, 106, 108 over epochs 1-5 (ours: 312, 352, 352, 349, 349); top <= .23 every epoch (never dominant);
Hmean .46-.54 (ours .68); kNN .019 (ours .030), linear .047 (ours .068); rho_end_z .937.
- I3 HELD (.030 > .019).
- I2: top never reached .4, so I2 rests on the final label, which waits for the 1x reference (cut-off .4 x its count).
  The standard rule ends with 108 prototypes, 3.2 times fewer than ours: partial collapse in kind, not dominant.
- Contrast with ImageNet-100 at the same x (1 prototype for most of 30 epochs): on ImageNet-1k the standard rule at
  x = 1.07 x* settles in partial rather than dominant collapse within 5 epochs.
## B23 RESULT 4: B23_in1k_vits1x (ImageNet-1k, ViT-S/8 64 px, base batch 256, x = 25; 21:26:00-22:20:42 UTC)
nproto 570, 580, 538, 540, 535; top <= .03; kNN .048, linear .104. Cut-off for the 16x runs = .4 x 535 = 214.
ImageNet-1k scores (4 of 4 held):
- I1 HELD: ours 349 >= 214 (H), top <= .03 every epoch.
- I2 HELD: standard rule 108 < 214 (P, partial collapse); its top never reached .4, so it holds on the final label only.
- I3 HELD: kNN .030 > .019 (linear .068 > .047).
- I4 HELD: the 1x reference ends H.
Large-batch cost at 5 epochs: ours reaches 3.0% kNN against 4.8% at the base batch (16x fewer updates).
The last job, B23_in100_vits16x_ema_ep100, started 22:20:42; at ep7-8 it has 1 prototype with top 1.00.

## B23 RESULT 5: B23_in100_vits16x_ema_ep100 (ImageNet-100, ViT-S/12, 16x, standard rule, 100 epochs; 22:20:42-23:57:03 UTC)
ep1 3 prototypes (top .60), ep3 6 (top .49), then 1 prototype with top 1.00 at every 10th epoch from ep5 to ep100; Hind
drifts from .2-.3 to .99 by ep70 (the single winner's distribution flattens). kNN .023, linear .034, rho_end_z .373.
- L2 HELD: still not healthy at epoch 100 (1 prototype against a cut-off of 179); dominant collapse persists for the
  whole 100 epochs at constant x = 1.61 (1.07 x*).
- L3 HELD: kNN ours .076 vs standard .023 (5.3 points); linear .162 vs .034.
B23 complete: 7 of 7 recorded predictions held (I1-I4, L1-L3). Queue done
at 23:57:03 UTC; A100 used ~6.3 h (~57 units at 9/h). The user was told to disconnect the runtime.

## B22 RESULTS (Kaggle dino-b22, COMPLETE; log kaggle_b22_stdout.txt; scored 2026-12-18 02:15 UTC)
| run                           | epochs | label | nproto end | max top | Hind end | kNN   | linear |
|-------------------------------|--------|-------|------------|---------|----------|-------|--------|
| B22_M_SK_t0.085_ep30          | 30     | U     | 137        | .19     | .89      | .060  | .116   |
| B22_vits16x_ours_adamw_seed2  | 30     | H     | 361        | .20     | .11      | .055  | .105   |
| B22_vits16x_ema_adamw_seed2   | 30     | D->P  | 5          | 1.00    | .76      | .022  | .042   |
SK at .085 trajectory: Hind .99 for epochs 1-5, .98 at ep10, .95 at ep15, .93 at ep20, .91 at ep25, .89 at ep30; first
epoch with Hind < .9 is ep29; nproto falls from 257 (ep1) to 41 (ep15) and then rises to 137 (ep30).
- S1, honestly: HELD BY ITS LETTER (Hind .89 > .8 at epoch 30, label U), but the run began to leave the uniform state
  at epoch 29 by the escape criterion used for every temperature analysis in the paper (some epoch with Hind < .9).
  So the point prediction from rho at initialisation ("stays uniform", threshold .0775) is NOT supported; the
  checker's slow-escape band (ratio .85) is, and the interval reading (.0777 to .0966, .085 undecided) is consistent.
  The paper must say the 30-epoch run began a slow escape at epoch 29.
- V2 HELD: ours seed 2 ends H (361 >= 92, top <= .20); the standard rule reaches top 1.00 at ep2 and ends with 5
  prototypes; kNN ours .055 > .022.
Three-seed means for the ViT-S AdamW 16x row of Table 1: standard kNN 2.2, linear 4.1, prototypes 1, 19 and 5; ours
kNN 5.2, linear 10.0, prototypes 348; gain 3.0 points (2.3x).
- 2026-12-18: supplementary appendix written (paper/supplement.tex, 6 pages): proofs (linearisation, Theorems 1-3, discrete-time boundary x > x*/beta via the Jury test, explicit rate), training and measurement details, checker specification, the full prediction record (330 runs, B18 excluded as never run), and additional results. Correction: B19 was reported to the user as 11 of 11; it is 8 of 8 predictions (K1 covers two runs).

## B24: ImageNet-100 ViT-S 16x under DINO's schedules (Colab L4). PRE-REGISTERED 2026-12-18 08:10 UTC, before launch.
Purpose: the reviewer judge's top remaining request. The ImageNet rows of Table 1 hold beta, m and tau_t constant,
so the standard rule cannot recover there by construction. This pair uses DINO's schedules: beta rises along a
cosine from beta0 to 1, tau_t warms up from .04 to .07 over the first 9 of 30 epochs (DINO's 30%), weight decay rises
.04 -> .4 along a cosine, learning rate cosine after a 2-epoch warm-up. No local crops (the ViT has a fixed input size).
Worker tpu_worker_in1k.py (md5 36004ed6) on CUDA, bf16 autocast, chunks of 512. ViT-S/12, 96 px, batch 4096, lr 5e-4 x 4,
AdamW, 30 epochs, K 4096, tau_s .1, seed 0, kNN bank 20k, linear probe 50k subset.
| run                           | m        | beta0     | x at start | checker |
|-------------------------------|----------|-----------|------------|---------|
| B24_in100_vits16x_ema_sched   | .9       | .93788462 | 1.61       | AT RISK |
| B24_in100_vits16x_ours_sched  | .185302  | .93788462 | 13.1       | STABLE  |
Theory along the schedule (standard rule): x/x* = 1.07 at epoch 0, 1.23 at epoch 1, 1.42 at epoch 2, 2.26 at epoch 5,
3.9 at epoch 8, because tau_t warms up and beta rises. The measured fast-teacher margin at beta .938 is between 1.15 and
1.45 (post hoc fit 1 + 5(1 - beta) = 1.31), so the standard rule should clear the margin at about epoch 1.5.
Predictions:
- E1 (onset): the standard rule reaches top >= .4 in some epoch 1-3 (it did at constant settings: top 1.00 in epoch 1).
- E2 (recovery, the question): the standard rule recovers, meaning prototypes in use start to grow from their minimum
  by epoch 8 (crossing ~1.5 + the RT1 window of up to +6 epochs), and it ends healthy (>= 92 prototypes, the ImageNet-100
  tau .04 cut-off). Written beforehand, the other reading: if it stays collapsed past epoch 10 despite x/x* > 2, the
  measured margin is not what matters on ImageNet and the paper must say so.
- E3: ours never reaches top >= .9 and ends healthy (>= 92).
- E4: final kNN ours >= standard rule. The size of the gap is reported, not predicted (CIFAR-10 at 16x under the recipe:
  +3.1 points with recovery).

## B25 and B26: new model families on new datasets (Kaggle 2xT4). PRE-REGISTERED 2026-12-18 08:40 UTC, before launch.
Purpose: answer the objection that the evidence is mostly ResNet-18 on CIFAR-10 and ViTs on ImageNet. Five families not
tested before, each on a dataset not used before. Scripts kaggle_dino_b25.py (md5 9d12ac6b...) and kaggle_dino_b26.py
(md5 aa1e137e...), built by build_b25.py from the B22 worker (new backbones, generic dataset loader, kNN bank and linear
probe on labelled images only). CPU dry run of all five backbones passed (synthetic data); dataset downloads untested
here (a failed download skips that dataset's runs and is reported).
| batch | family                  | model            | dataset (resolution)                 | when |
|-------|-------------------------|------------------|--------------------------------------|------|
| B25   | mobile CNN, batch norm  | MobileNetV3-L    | PathMNIST, pathology (64 px), 9 cl.  | now (quota left this week) |
| B25   | MLP only                | MLP-Mixer /8     | EuroSAT, satellite (64 px), 10 cl.   | now |
| B26   | modern CNN, layer norm  | ConvNeXt-Tiny    | STL-10 (96 px), +100k unlabelled     | after the quota reset (Dec 19) |
| B26   | hierarchical attention  | Swin-T           | Tiny-ImageNet (64 px), 200 cl.       | after the reset |
| B26   | conv + attention hybrid | MaxViT (3 stages)| Food-101 (64 px), 101 cl.            | after the reset |
Per pair, four runs: a boundary pair at constant settings (beta .996, tau_t .04, x 1.25 and 2.5, batch 256) and a 16x
pair under DINO's schedules (base batch 64 -> 1024, beta0 .996^16, cosine beta, tau_t .04 -> .07 over 30% of training,
cosine weight decay and lr, lr x2, no local crops), standard rule (m .9, x 1.61) against ours (m .9^16, x 13.1).
Epochs: PathMNIST 15 / 30, EuroSAT 30 / 100, STL-10 10 / 25, Tiny-ImageNet 10 / 25, Food-101 10 / 35 (boundary / 16x),
chosen so the 16x runs make roughly 2,000 to 2,700 updates.
Checker: x 1.25 UNSTABLE, x 2.5 STABLE, 16x standard AT RISK, 16x ours STABLE.
Labels: D if top >= .9; U if Hind > .8; H if prototypes in use >= .4 x those of the pair's x 2.5 run; else P.
Predictions, for each pair:
- Q1 (Eq. 1): the x 1.25 run is not healthy (P, D or U) and the x 2.5 run is neither dominant nor uniform.
- Q2 (onset): the 16x standard-rule run reaches top >= .4 in some epoch 1-3.
- Q3: the 16x run with our rule never reaches top >= .9 and ends healthy (>= .4 x the x 2.5 run's count).
- Q4: final kNN of ours >= the 16x standard-rule run.
- Reported, not predicted: whether the standard rule recovers under the schedule (B24 tests this on ImageNet-100).
A pair counts as consistent with the paper if Q1-Q4 all hold. Every miss is reported.
- B25 launched on Kaggle 2xT4 as dino-b25 at 08:44 UTC Dec 18 (GPU quota 34.4 of 45 h used before launch; session guard 9 h). The three post-reset pairs are split into two sessions: B26 (ConvNeXt on gpu0, Swin on gpu1; md5 98c89312...) and B27 (MaxViT, boundary pair on gpu0 and 16x pair on gpu1; md5 0688f850...). Configs and predictions unchanged.

## B28: fill-in comparisons for Table 1 (Kaggle 2xT4). PRE-REGISTERED 2026-12-18 ~09:00 UTC, before launch (launch after the quota reset, when a session slot is free).
Purpose: put every alternative next to ours in Table 1 (user request). Script kaggle_dino_b28.py (md5 2c44d5f6...; the B25 worker
with a new config block). DINO's full recipe as the earlier CIFAR batch-scaling rows (100 epochs, 6 local crops, tau_t
.04 -> .07 over 30 epochs, cosine beta), base batch 64, lr x sqrt(batch/256). 8 runs, 4 per GPU.
| run                       | data      | batch | m   | beta0     | x at start | x/x* |
|---------------------------|-----------|-------|-----|-----------|------------|------|
| B28_C10_KB16_noscale      | CIFAR-10  | 1024  | .9  | .996      | 25         | 16.7 |
| B28_C10_KB16_fixedm0.5    | CIFAR-10  | 1024  | .5  | .93788    | 8.05       | 5.37 |
| B28_C10_KB16_fixedm0.8    | CIFAR-10  | 1024  | .8  | .93788    | 3.22       | 2.15 |
| B28_C10_KB16_SK           | CIFAR-10  | 1024  | --  | .93788    | (no centre)|      |
| B28_C100_KB32_noscale     | CIFAR-100 | 2048  | .9  | .996      | 25         | 16.7 |
| B28_C100_KB32_fixedm0.5   | CIFAR-100 | 2048  | .5  | .87963    | 4.15       | 2.77 |
| B28_C100_KB32_fixedm0.8   | CIFAR-100 | 2048  | .8  | .87963    | 1.66       | 1.11 |
| B28_C100_KB32_SK          | CIFAR-100 | 2048  | --  | .87963    | (no centre)|      |
Cut-offs: CIFAR-10 .4 x 1058 = 423 (as B19 K1); CIFAR-100 .4 x 854 (B19 ours) = 342.
Predictions:
- R1: fixed m .5 (both datasets) and fixed m .8 at 16x on CIFAR-10 (x 2.15 x*, above the measured margin) never reach top >= .9 and end healthy.
- R2: fixed m .8 on CIFAR-100 at 32x (x 1.11 x*, below the margin) reaches top >= .9 or < 20 prototypes in some epoch 1-3, as on CIFAR-10.
- R3: Sinkhorn-Knopp (both) never reaches top >= .9 and ends healthy.
- R4: no scaling (both) never reaches top >= .9. Its final state and accuracy are reported, not predicted (on CIFAR-10 at 32x it stayed near uniform).
- R5: no method beats ours by more than 1 point of kNN on the same row.

## B29: fixed-centre alternatives on ViT-S ImageNet-100 16x (Kaggle 2xT4). PRE-REGISTERED 2026-12-18 ~09:45 UTC, before launch.
Purpose: complete the ViT-S AdamW row of Table 1 (user: "Build ViT-S pair"). Script kaggle_dino_b29.py (md5 d374b63b...; the
B22 script with a new config block, budget 6 h). Run on the same Kaggle GPU worker as every other cell of that row
(B17/B19/B20/B22), not the TPU worker, so the numerics match. ViT-S/12 at 96 px, ImageNet-100, batch 4096 (16x), AdamW,
lr x4, K 4096, tau_t .04, tau_s .1, constant beta .996^16 = .93788, 30 epochs, seed 0, one run per GPU (~3 h).
| run                           | m  | x    | x/x* | checker |
|-------------------------------|----|------|------|---------|
| B29_vits16x_fixedm0.5_adamw   | .5 | 8.05 | 5.37 | STABLE  |
| B29_vits16x_fixedm0.8_adamw   | .8 | 3.22 | 2.15 | STABLE  |
Cut-off 92 prototypes (the ViT-S tau .04 ImageNet-100 cut-off used for V1/P2).
Predictions:
- F1: both runs keep top < .9 at every epoch and end healthy (nproto >= 92).
- F2: neither run beats ours on this row (kNN .052 mean of three seeds) by more than 1 point of kNN.
- Reported, not predicted: whether m .8 shows an early dip (its x/x* is the same 2.15 as the CIFAR-10 16x fixed-.8 run of B28).
Launch after the Dec 19 quota reset, queued behind B26/B27 with B28 (max 2 concurrent Kaggle sessions).

## B29 AMENDMENT (before launch, 2026-12-18 ~10:05 UTC): the CIFAR-10 2x row added. New md5 0308b8e5...
User asked to fill every empty cell of Table 1. Three short runs added (as B4's BS512 runs: ResNet-18, CIFAR-10, base m .99,
batch 512 = 2x, beta .996^2 = .99202, lr x sqrt 2, tau_t .04, constant schedules, 20 epochs, seed 0):
| run                  | m   | x     | x/x*  | checker | GPU |
|----------------------|-----|-------|-------|---------|-----|
| B29_BS512_fixedm0.5  | .5  | 62.6  | 41.8  | STABLE  | 0   |
| B29_BS512_fixedm0.8  | .8  | 25.1  | 16.7  | STABLE  | 1   |
| B29_BS512_SK         | --  | (SK)  |       | --      | 0   |
- F3: all three end healthy (nproto >= .4 x 324 = 130, the 2x cut-off of BS2) with top < .9 at every epoch.
- F4: none beats ours on that row (kNN .508 mean of two seeds) by more than 1 point.

## B30: the four alternatives of the ViT-S LAMB 16x row (Kaggle 2xT4). PRE-REGISTERED 2026-12-18 ~10:05 UTC, before launch.
Script kaggle_dino_b30.py (md5 4990aa9e...; B22 script, new config block, budget 11 h). As B17: ViT-S/12, ImageNet-100 96 px,
batch 4096, LAMB, lr x4, 30 epochs, tau_t .04, seed 0. ~4.6 h per run on a T4 (B17), two per GPU. Order on each GPU puts
the published alternatives first, so a cut budget loses fixed-centre cells first: GPU0 no scaling then fixed .8,
GPU1 SK then fixed .5.
| run                         | m  | beta    | x    | x/x* | checker |
|-----------------------------|----|---------|------|------|---------|
| B30_vits16x_noscale_lamb    | .9 | .996    | 25   | 16.7 | STABLE  |
| B30_vits16x_SK_lamb         | -- | .93788  | (SK) |      | --      |
| B30_vits16x_fixedm0.8_lamb  | .8 | .93788  | 3.22 | 2.15 | STABLE  |
| B30_vits16x_fixedm0.5_lamb  | .5 | .93788  | 8.05 | 5.37 | STABLE  |
- G1: no run reaches top >= .9 in any epoch. SK and both fixed-centre runs end healthy (nproto >= 92).
- G2: no scaling's final state and accuracy are reported, not predicted (with AdamW it ended H with 290 prototypes).
- G3: none beats ours on this row (kNN .064) by more than 1 point.

## B31 (Colab TPU v5e-1) and B32 (Colab A100): planned, PRE-REGISTERED 2026-12-18 ~10:05 UTC; launch needs the user's runtime.
B31, the four alternatives of the ViT-B 16x row, as B14c: ViT-B/12, ImageNet-100 96 px, batch 4096 (32 x 128), AdamW, lr x4,
2-epoch warm-up, 30 epochs, tau_t .04 constant, seed 0, TPU worker medium precision, defer mode, SYNC_MICRO=1. ~1.9 h per run.
Order: SK, no scaling (beta .996, m .9), fixed m .8, fixed m .5 (beta .93788 for all but no scaling).
B32, the four alternatives of the ImageNet-1k row, as B23: ViT-S/8, 64 px, batch 4096, AdamW, lr x4, 2-epoch warm-up,
5 epochs, tau_t .04, bf16 autocast, chunks of 512, seed 0, tpu_worker_in1k.py on CUDA. ~55 min per run plus ~1 h data prep.
Order: no scaling, SK, fixed .8, fixed .5. Cut-off 214 prototypes (.4 x the B23 base-batch reference).
- H1 (both): no run reaches top >= .9. SK and both fixed-centre runs end healthy (ViT-B cut-off 92, ImageNet-1k 214).
- H2 (both): no scaling is reported, not predicted.
- H3 (both): none beats ours on its row (ViT-B .045, ImageNet-1k .030) by more than 1 point of kNN.

## Run order for filling Table 1 (decided 2026-12-18 with the user: "smart allocation so that even if all runs cant be done,
## most are"). Ranked by Table 1 cells per hour; the user's breadth batches B26/B27 interleave.
Kaggle after the Dec 19 reset (45 h): B29 (5 cells, ~3.5 h) and B28 (8 cells, <= 11.5 h) at 00:10; then B26; then B30
(4 cells, ~9.3 h); then B27. Whatever does not fit runs after the Dec 26 reset.
Colab: B31 on a v5e-1 (4 cells, ~7.5 h) when the user connects one; B32 on an A100 (4 cells, ~42 units) if units allow.
- B31 ready (2026-12-18 ~10:20 UTC; user: "Will connect TPU" after B24 ends on the L4). Same procedure as run3 on Dec 13:
  setup bundle colab_tpu_setup.py (md5 53886720..., uploaded as setup.b64 in 3 chunks, md5 156d3132...), then
  b31_queue_cell.py (md5 bf3da9e2...): configs as B14c (vitb96, bs 4096, micro 128, lr_mult 4, 30 ep, tau .04 constant,
  seed 0), order SK, no scaling, fixed .8, fixed .5; env BACKEND=tpu PREC=medium TPU_MODE=defer SYNC_MICRO=1; log /content/b31/b31.log.

## B28 AMENDMENT (before launch, 2026-12-18 ~10:35 UTC; user: "we can drop res18 cifar 10 batch 16x, 2x and 32x already show
## two extremes"). The CIFAR-10 16x row leaves Table 1 (its standard-rule runs stay in the record; Fig. 2 and the text keep the
## collapse-then-recovery case). B28 now holds only the four CIFAR-100 32x alternatives, two per GPU, published alternatives
## first (GPU0 no scaling then fixed .8, GPU1 SK then fixed .5). New md5 51cf5e54...; budget 7 h. R1 to R5 apply to the
## CIFAR-100 runs only; the CIFAR-10 parts of R1 are withdrawn unrun. Saves ~4.5 h of Kaggle quota for B30.

## B33: the four alternatives at 16x for the five new families of B25-B27 (Kaggle 2xT4, user's second account).
## PRE-REGISTERED 2026-12-18 ~09:45 UTC, before launch.
Purpose: fill the alternative cells of the five new Table 1 rows (user: more models, no empty cells). Built by build_b33.py
from kaggle_dino_b25.py; same settings as each family's SCL runs in B25-B27 (base batch 64 -> 1024, cosine beta from beta0,
tau_t .04 -> .07 over 30% of training, cosine wd and lr, lr x2, no local crops, seed 0). No scaling: beta0 .996, m .9.
SK: beta0 .996^16, Sinkhorn-Knopp in place of centring. Fixed centre: beta0 .996^16, m .8 or .5.
| session | md5      | budget | GPU0                                      | GPU1                                      |
|---------|----------|--------|-------------------------------------------|-------------------------------------------|
| B33a    | 05c1e869 | 11 h   | MobileNetV3/PathMNIST, 30 ep: noscale, SK, m.8, m.5 | MLP-Mixer/EuroSAT, 100 ep: same order |
| B33b    | 57d8672e | 11 h   | ConvNeXt-T/STL-10, 25 ep: same order      | Swin-T/Tiny-ImageNet, 25 ep: same order   |
| B33c    | 48c8f200 | 8 h    | MaxViT/Food-101, 35 ep: noscale, m.8      | MaxViT/Food-101: SK, m.5                  |
Runs that would pass the session budget are skipped (fixed-centre runs last, by design).
Predictions, per family:
- T1: SK and both fixed-centre runs never reach top >= .9 and end healthy (cut-off .4 x the family's ours run in B25-B27).
- T2: no scaling is reported, not predicted.
- T3: no alternative beats ours on its row by more than 1 point of kNN.

## B24 RESULT 1: B24_in100_vits16x_ema_sched (standard rule under DINO's schedules; 08:09:58-10:05:56 UTC, 6,958 s)
Log dino/colab_b24_B24_in100_vits16x_ema_sched.txt (md5 f46fa330...), copied to results/logs/.
| ep | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 16 | 20 | 25 | 30 |
| nproto | 6 | 7 | 11 | 8 | 9 | 11 | 11 | 22 | 32 | 46 | 53 | 46 | 45 | 45 |
| top | .51 | .55 | .46 | .32 | .45 | .33 | .29 | .25 | .12 | .14 | .12 | .17 | .18 | .18 |
| Hind | .89 | .93 | .64 | .86 | .78 | .78 | .89 | .93 | .95 | .94 | .93 | .91 | .90 | .90 |
Final: 45 prototypes, top .18, Hind .90 -> label U (near-uniform). kNN .030, linear .066. rho_init (z) .781, rho_end .896.
- E1 HELD: top .51 / .55 / .46 in epochs 1-3 (>= .4).
- E2 PARTLY HELD: prototypes grew from their minimum (6 at ep 1) to 22 by epoch 8, as predicted, and it left the
  onset collapse (top <= .18 from epoch 10). But it did NOT end healthy: 45 < 92, and it settled into a near-uniform state
  (Hind .90-.95 from epoch 8 on) for the last 20 epochs although x/x* rose past 2 by epoch 9. So the second clause fails.
  The pre-written "other reading" applies in part: the onset collapse resolved as the margin predicts, but the run did
  not become healthy.
- Post hoc, not predicted: the plateau is the uniform side. After warm-up tau_t = .07, so tau_t/tau_s = .70, while rho
  rose from .78 to .90 during training. Theorem 1's escape from uniform slows as tau_t approaches rho tau_s (CIFAR-10: 20
  epochs at .08, 31 at .085), and this run sits near that edge with a fast-rising beta. To be checked against ours.
- B33 first launch (second Kaggle account, pushed 09:47 UTC Dec 18 via the Kaggle CLI on the Colab L4): B33a and B33b both
  ended in ERROR within minutes, before any training. The sessions had no internet (pypi.org unresolvable) and no GPU
  ("Torch not compiled with CUDA enabled") although the metadata asked for T4 and internet; most likely the account is
  not phone-verified. No results, no predictions scored. Relaunch unchanged once the user verifies the account ("later").

## B24 RESULT 2: B24_in100_vits16x_ours_sched (our rule under DINO's schedules; 10:05:56-12:01:55 UTC, 6,959 s)
Log dino/colab_b24_B24_in100_vits16x_ours_sched.txt (md5 c9df4272...), copied to results/logs/.
nproto 36, 82, 122, 178, 215 (ep 1-5), 311 (ep 10), 396 (ep 16), 462 (ep 28), 459 (ep 30); top <= .29 every epoch (.29 at
ep 1, <= .12 from ep 2, .04 at the end); Hind .73 at the end -> label H. kNN .044, linear .087 (standard rule .030 / .066).
- E3 HELD: ours never reached top >= .9 (max .29) and ended healthy (459 >= 92).
- E4 HELD: kNN .044 > .030 (+1.4 points, 1.5x); linear .087 > .066.
B24 overall: E1 held, E2 partly held (the standard rule left the onset collapse by epoch 8 but ended near-uniform with 45
prototypes, not healthy), E3 and E4 held. Under DINO's schedules on ImageNet-100 at 16x, the standard rule does NOT recover
to a healthy state in 30 epochs, while ours is healthy from the start. Runtime used: L4 08:05-12:06 (user told to disconnect).
- B31 LAUNCHED 2026-12-18 12:18 UTC on a new Colab v5e-1 (user connected it after B24; the L4 was released). Setup script
  fetched from the public repo (training/tpu/colab_tpu_setup.py, md5 53886720, same as Dec 13) instead of chunks. The
  unpinned install pulled torch 2.16.0 + libtpu 0.0.55, which failed to load torch_tpu 0.3.0 (undefined symbol). Fixed
  before any run by pinning the Dec 13 stack exactly: torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.54 (check.py passed:
  device tpu, n 1). So the numerics match B14c/B14d. ImageNet-100 prepared in 137 s. Queue order SK, no scaling, fixed .8,
  fixed .5; ~1.9 h per run, all four done ~20:00 UTC if the runtime stays up.

## B25 RESULTS (dino-b25, Kaggle 2xT4, 08:44 to ~12:15 UTC Dec 18; 8/8 runs finished, 0 failed; log kaggle_b25_stdout.txt)
| run                        | ep  | final nproto | top | Hind | max top ep1-3 | label | kNN  | linear |
|----------------------------|-----|--------------|-----|------|---------------|-------|------|--------|
| mbv3_path x1.25            | 15  | 13           | .30 | .04  | .60           | P     | .693 | .696   |
| mbv3_path x2.5             | 15  | 169          | .12 | .17  | .72           | H     | .757 | .783   |
| mbv3_path 16x standard     | 30  | 75           | .24 | .58  | .54           | H*    | .535 | .619   |
| mbv3_path 16x ours         | 30  | 295          | .11 | .47  | .52           | H     | .754 | .770   |
| mixer_eurosat x1.25        | 30  | 12           | .26 | .10  | .81           | P     | .723 | .719   |
| mixer_eurosat x2.5         | 30  | 243          | .11 | .14  | .75           | H     | .815 | .817   |
| mixer_eurosat 16x standard | 100 | 93           | .25 | .80  | .80           | P     | .660 | .654   |
| mixer_eurosat 16x ours     | 100 | 229          | .19 | .63  | .48           | H     | .816 | .802   |
Cut-offs .4 x the x 2.5 run: MobileNetV3 68, MLP-Mixer 97. *75 >= 68 after 4-15 prototypes in epochs 1-5: collapsed at the
start and recovered under the schedule.
- Q1 HELD (both): x 1.25 partial (13 and 12 prototypes), x 2.5 healthy (169, 243). The boundary holds on a mobile CNN
  and an MLP-Mixer.
- Q2 HELD (both): standard rule top .54 (ep 1) and .80 (ep 2).
- Q3 HELD (both): ours never reached .9 (max .52 and .48) and ended healthy (295, 229). Noted honestly: ours also
  passed .4 in epoch 1-2 on both (.52, .48) before settling, as ViT-B ours_s0 did in B14 (not a prediction, reported).
- Q4 HELD (both): kNN ours .754 vs .535 (+21.9 points) and .816 vs .660 (+15.6); linear +15.1 and +14.8.
Both pairs consistent with the paper (4/4 each).
- B29 LAUNCHED early on Kaggle 2xT4 as dino-b29 at 12:26 UTC Dec 18 (md5 0308b8e5; user: 7 h of this week's quota left, 37.2 of 45 h used; budget 6 h). Tonight's 00:10 launch now starts B28 and B26 together.
- PLAN (user, 2026-12-18): second seeds of the 16x pairs (standard rule and ours, seed 1) for the five new families of B25-B27, 10 runs, when the next weekly Kaggle quota arrives (Dec 26 reset, or earlier on the second account once verified). To be built from build_b25.py with seed=1 and pre-registered with the same Q2-Q4 before launch.
- B31 runtime lost ~14:10-14:30 UTC Dec 18 (the user reported a disconnect; the reconnected v5e-1 was a fresh machine,
  uptime 2 min, /content empty). Lost: B31_vitb16x_SK at epoch 28 of 30 (last seen at 14:05: 1,401 prototypes, top .00,
  Hind .55, i.e. healthy track) before its kNN/linear evaluation; no log had been copied off the runtime. My error: logs
  must be saved after each run. Relaunched unchanged at 14:36 UTC (same configs, same order, version pin now inside the
  queue script); the SK run is repeated from scratch. Expected end ~22:10 UTC.

## B29 RESULTS (dino-b29, Kaggle 2xT4, 12:26 to ~15:55 UTC Dec 18; log kaggle_b29_stdout.txt)
| run                          | final nproto | top | Hind | max top | label | kNN  | linear |
|------------------------------|--------------|-----|------|---------|-------|------|--------|
| B29_vits16x_fixedm0.5_adamw  | 325          | .02 | .12  | .15     | H     | .052 | .093   |
| B29_vits16x_fixedm0.8_adamw  | 296          | .03 | .12  | .34     | H     | .046 | .091   |
- F1 HELD: both never reached top .9 (max .15 and .34) and ended healthy (325 and 296 >= 92).
- F2 HELD: neither beats ours on this row (.052 mean of three seeds) by more than 1 point (.052 ties, .046 is lower).
- The three CIFAR-10 2x runs (F3, F4) were SKIPPED by the session guard, which estimates a run from the previous run's
  duration (~3.2 h for ViT-S) although these take ~10 min. Not run, not scored. They go into B29b (kaggle_dino_b29b.py,
  md5 51dc9a9a..., the same three configs, budget 2 h) at the next free slot after the Dec 19 reset; F3 and F4 apply unchanged.
- B29b LAUNCHED at 16:05 UTC Dec 18 as dino-b29b (md5 51dc9a9a; 4.3 h of this week's quota left, budget 2 h, ~40 min expected).

## B29b RESULTS (dino-b29b, Kaggle 2xT4, 16:05 to ~16:45 UTC Dec 18; log kaggle_b29b_stdout.txt)
| run                  | final nproto | top | Hind | max top | label | kNN  | linear |
|----------------------|--------------|-----|------|---------|-------|------|--------|
| B29_BS512_fixedm0.5  | 479          | .02 | .10  | .18     | H     | .517 | .612   |
| B29_BS512_fixedm0.8  | 488          | .02 | .10  | .20     | H     | .510 | .601   |
| B29_BS512_SK         | 1584         | .00 | .30  | .10     | H     | .533 | .620   |
- F3 HELD: all three healthy (>= 130) with top < .9 every epoch (max .20).
- F4 MISSED for SK: Sinkhorn-Knopp reached .533 against ours .508 (two seeds .490 / .525), +2.5 points, above the
  pre-registered 1-point bound; fixed .5 (+0.9) and fixed .8 (+0.2) are within it. At 2x from m .99 every alternative
  is healthy and they all land within a few points of each other; the methods separate only at 16x and 32x. Reported
  as a miss in the paper's record.
- B32 kit ready (2026-12-18 ~19:35 UTC; user: Colab units replenished, start after B31): training/a100/b32_launch_cell.py (md5 88b50b8c) fetches tpu_worker_in1k.py (36004ed6) and prep_in1k.py (324e1e8c, the process-pool version used in B23) from the repo, downloads ImageNet-1k with the user's Kaggle token, and runs no scaling, SK, fixed .8, fixed .5 (ViT-S/8 64 px, batch 4096, 5 epochs, bf16, kNN bank 50k). Scripts named to avoid stdlib clashes (b32_jobs.py).

## A100 plan after B31 (user, 2026-12-18 ~19:45 UTC: Colab units replenished to 231). One A100, in this order:
1. B32, ImageNet-1k alternatives (pre-registered above; ~42 units).
2. B33 moved to Colab: colab_dino_b33.py (md5 df26f352), the same 20 configs and predictions T1-T3 as the Kaggle B33a/b/c
   (not launched there), all on one GPU, ordered no scaling and SK for every model first, then fixed .8, then fixed .5;
   budget 16 h. Same fp16 GPU worker as B25-B27 (numerics as on the T4s; hardware differs). Kaggle B33 is withdrawn.
3. B34, second seeds of the five 16x pairs: colab_dino_b34.py (md5 74511ca0), seed 1, standard rule and ours per model,
   same settings as B25-B27; budget 12 h. PRE-REGISTERED here, before launch, per pair: Q2 (standard rule top >= .4 in
   some epoch 1-3), Q3 (ours never top >= .9 and ends healthy, cut-off .4 x the family's x 2.5 run), Q4 (kNN ours >=
   standard rule).
Both Colab scripts run with /kaggle/working and /kaggle/tmp created on the runtime (same paths as on Kaggle).
- B28 LAUNCHED early at 19:37 UTC Dec 18 as dino-b28 (user: use the 3.84 h left this week). Budget cut 7 h -> 3.5 h before launch (new md5 82b0754c; configs unchanged): no scaling (GPU0) and SK (GPU1) run first; the fixed .8 / .5 runs only if the guard says they fit. Skipped runs go first after the Dec 19 reset.

## B28 RESULTS (dino-b28, Kaggle 2xT4, 19:37 to ~23:05 UTC Dec 18; all 4 runs finished, none skipped; log kaggle_b28_stdout.txt)
| run                       | final ep | nproto | top | Hind | ep1-3 max top | label | kNN  | linear |
|---------------------------|----------|--------|-----|------|---------------|-------|------|--------|
| B28_C100_KB32_noscale     | 100      | 48     | .12 | .91  | .18           | U     | .140 | .280   |
| B28_C100_KB32_SK          | 100      | 1468   | .00 | .53  | .15           | H     | .423 | .546   |
| B28_C100_KB32_fixedm0.5   | 100      | 819    | .03 | .43  | .52           | H     | .389 | .507   |
| B28_C100_KB32_fixedm0.8   | 5 (diverged) | 4  | .95 | .65  | 1.00          | D     | .077 | .095   |
Cut-off 342 prototypes.
- R1 HELD for fixed .5 (never top .9, max .52 in ep 1-3; ends H with 819). (The CIFAR-10 parts of R1 were withdrawn unrun.)
- R2 HELD: fixed .8 (x/x* 1.11) reached top 1.00 and 1 prototype in epochs 1-3 and diverged after epoch 5.
- R3 HELD: SK never above top .15 and ends H (1468).
- R4 HELD as written (no scaling never top >= .9, max .19); its final state is U (48 prototypes, Hind .91), as on CIFAR-10 at 32x.
- R5 MISSED narrowly for SK: .423 against ours .411, +1.2 points against the 1-point bound. Fixed .5 (-2.2), fixed .8 and
  no scaling are below ours. Recorded as a miss in the supplement.
- B26 (dino-b26, md5 98c89312) and B30 (dino-b30, md5 4990aa9e) LAUNCHED at 00:11 UTC Dec 19 after the quota reset (0 of 45 h used). B27 follows when a slot frees.
- B18d (Kaggle TPU v5e-8, ImageNet-1k): left the queue and ran from ~01:40 UTC Dec 19 after ~58 h queued; by 03:18 its
  status was CANCEL_ACKNOWLEDGED (not cancelled by me). Log kaggle_b18d_stdout.txt: the TorchTPU check FAILED, the same
  version clash as on Colab on Dec 18 (unpinned install pulled torch 2.16.0 with torch-tpu 0.3.0), so no training run
  started; the ImageNet-1k data prep itself succeeded (1,281,167 train images, 0 bad). No results, N1-N4 not scored.
  A relaunch would need the pin torch 2.15.0 / libtpu 0.0.54 in the install step (user go-ahead needed; the queue was ~58 h).

## B31 RESULTS (ViT-B/12 ImageNet-100 16x alternatives, Colab TPU v5e-1, relaunch 14:39-~22:25 UTC Dec 18; saved 05:46 Dec 19)
Summary saved as colab_b31_summary.json (final metrics and prototypes per epoch; the full TPU log stayed on the runtime).
| run                      | m  | beta0  | final nproto | top | Hind | max top | label | kNN  | linear |
|--------------------------|----|--------|--------------|-----|------|---------|-------|------|--------|
| B31_vitb16x_SK           | -- | .93788 | 1392         | .00 | .56  | .08     | H     | .045 | .080   |
| B31_vitb16x_noscale      | .9 | .996   | 226          | .06 | .57  | .16     | H     | .038 | .071   |
| B31_vitb16x_fixedm0.8    | .8 | .93788 | 135          | .08 | .58  | .39     | H     | .032 | .060   |
| B31_vitb16x_fixedm0.5    | .5 | .93788 | 282          | .04 | .21  | .23     | H     | .041 | .079   |
Cut-off 92. Ours on this row .045 (two seeds), standard rule .017.
- H1 HELD: no run reached top .9 (max .39); SK and both fixed-centre runs end healthy (fixed .8 dipped to 13-46 prototypes
  for the first 19 epochs before recovering to 135).
- H2 (reported): no scaling ends healthy with 226 prototypes and .038.
- H3 HELD: SK ties ours (.0446 against .045); fixed .5 (.041), no scaling (.038) and fixed .8 (.032) are below ours.
The runtime (v5e-1) is no longer needed; the user is told to disconnect it.
- B33 LAUNCHED on a Colab L4 (the user connected an L4 instead of an A100) at 05:52 UTC Dec 19: colab_dino_b33.py (md5 df26f352, fetched from the repo), all 20 configs on one GPU in the pre-registered order. B32 waits for the user's Kaggle token on this runtime; its data download can run alongside B33.
- B32 data download started 05:55 UTC Dec 19 on the same L4 (user ran the Kaggle-token cell); worker 36004ed6 and prep 324e1e8c fetched from the repo and checked. Its job loop (b32_jobs.py) waits for the data and for B33 to finish, then runs no scaling, SK, fixed .8, fixed .5.

## B26 RESULTS (dino-b26, Kaggle 2xT4, 00:11 to ~05:50 UTC Dec 19; 8/8 runs finished, 0 failed; log kaggle_b26_stdout.txt)
| run                        | ep | final nproto | top | Hind | max top ep1-3 | label | kNN  | linear |
|----------------------------|----|--------------|-----|------|---------------|-------|------|--------|
| convnext_stl x1.25         | 10 | 55           | .23 | .08  | .23           | P     | .414 | .452   |
| convnext_stl x2.5          | 10 | 426          | .04 | .14  | .15           | H     | .439 | .468   |
| convnext_stl 16x standard  | 25 | 278          | .06 | .58  | .55           | H*    | .456 | .488   |
| convnext_stl 16x ours      | 25 | 722          | .05 | .48  | .15           | H     | .501 | .512   |
| swin_tin x1.25             | 10 | 85           | .14 | .09  | .36           | P     | .040 | .118   |
| swin_tin x2.5              | 10 | 519          | .02 | .13  | .17           | H     | .045 | .144   |
| swin_tin 16x standard      | 25 | 184          | .06 | .67  | .64           | P     | .022 | .080   |
| swin_tin 16x ours          | 25 | 930          | .01 | .47  | .10           | H     | .064 | .194   |
Cut-offs .4 x the x 2.5 run: ConvNeXt 170, Swin 208. *Collapsed at onset (13 prototypes, top .55) and recovered.
- Q1 HELD (both): x 1.25 partial, x 2.5 healthy.
- Q2 HELD (both): standard rule top .55 and .64 in epochs 1-3.
- Q3 HELD (both): ours never above top .15 and ends healthy (722, 930).
- Q4 HELD (both): kNN .501 vs .456 (+4.5) and .064 vs .022 (+4.2, 2.9x).
Both pairs consistent with the paper (4/4 each). B27 (MaxViT) launched into the free slot at 06:17 UTC (md5 0688f850).

## B30 RESULTS (dino-b30, Kaggle 2xT4, 00:11 to ~07:30 UTC Dec 19; 4/4 runs finished; log kaggle_b30_stdout.txt)
| run                         | final nproto | top | Hind | max top | label | kNN  | linear |
|-----------------------------|--------------|-----|------|---------|-------|------|--------|
| B30_vits16x_noscale_lamb    | 575          | .02 | .29  | .19     | H     | .054 | .107   |
| B30_vits16x_SK_lamb         | 1533         | .00 | .43  | .04     | H     | .074 | .138   |
| B30_vits16x_fixedm0.8_lamb  | 209          | .03 | .10  | .52     | H     | .062 | .129   |
| B30_vits16x_fixedm0.5_lamb  | 241          | .03 | .10  | .39     | H     | .066 | .130   |
Cut-off 92. Ours on this row .064 (B17), standard rule .025.
- G1 HELD: no run reached top .9 (max .52); SK and both fixed-centre runs healthy.
- G2 (reported): no scaling ends healthy with 575 prototypes and .054.
- G3 HELD exactly at its bound: SK .074 against ours .064 is +1.0 point (bound: no more than 1 point); fixed .5 +0.2,
  fixed .8 -0.2, no scaling -1.0. With LAMB, SK is the best method on this row.
- B34 MOVED to Kaggle (user, Dec 19) and LAUNCHED at 07:50 UTC as dino-b34: kaggle_dino_b34.py (md5 c4cf8e05), the same 10 configs and predictions Q2-Q4 as the pre-registered Colab version, split over 2xT4 with each pair kept on one GPU (GPU0 MaxViT, MobileNetV3, MLP-Mixer; GPU1 ConvNeXt, Swin), budget 11.5 h. Quota 14.3 of 45 h used before launch.

## B35: ImageNet-1k on the Kaggle TPU v5e-8, relaunch of B18 (user, Dec 19: "queue the tpu job too"). PRE-REGISTERED before launch.
Script kaggle_in1k_b35.py (md5 3972422c): kaggle_in1k_b18.py with (1) both install lines pinned to torch 2.15.0, torch_tpu
0.3.0, libtpu 0.0.54, the stack that passed on Colab (B18d failed on the unpinned torch 2.16.0), and (2) the three ViT-S
runs that duplicate B23 replaced by B32's four ViT-S alternatives. ViT-B/8 and ViT-S/8 at 64 px, 5 epochs, batch 4096 (16x)
or 256 (1x), TPU medium precision, one run per chip:
| chip | run                     | arch  | m       | beta     | norm   |
|------|-------------------------|-------|---------|----------|--------|
| 0    | B35_vitb16x_ours_s0     | ViT-B | .185302 | .93788   | centre |
| 1    | B35_vitb16x_ema_s0      | ViT-B | .9      | .93788   | centre |
| 2    | B35_vitb1x_s0           | ViT-B | .9      | .996     | centre |
| 3    | B35_vitb16x_ours_s1     | ViT-B | .185302 | .93788   | centre |
| 4    | B35_vits16x_noscale     | ViT-S | .9      | .996     | centre |
| 5    | B35_vits16x_SK          | ViT-S | --      | .93788   | SK     |
| 6    | B35_vits16x_fixedm0.8   | ViT-S | .8      | .93788   | centre |
| 7    | B35_vits16x_fixedm0.5   | ViT-S | .5      | .93788   | centre |
Predictions (ViT-B, as B18 N1-N4): ours ends H (>= .4 x the ViT-B 1x run) with top < .9 every epoch, both seeds; the
standard rule is not cleanly healthy (not H, or top >= .4 in some epoch); kNN ours > standard; the 1x reference ends H.
(ViT-S alternatives, as B32 H1-H3): no run reaches top .9; SK and both fixed-centre runs end H (cut-off 214, the B23 1x
reference); none beats ours on that row (.030) by more than 1 point. No scaling is reported. B32 on the Colab L4 stays
queued; whichever of B32 and B35 finishes first fills the ImageNet-1k cells, and if both run, both are reported.

## Independent audit of the paper against this log and the raw logs (2026-12-19 ~08:10 UTC; user: "run the audit now")
A fresh agent with no session memory checked ~210 numbers and claims in the paper and supplement against FINDINGS.md and
results/; ~190 matched. Verified and fixed (paper main_v48, supplement_v16; the paper is not in the repo):
- Supplement App. B: strong augmentation s_min is 0.08 (and weak 0.9), not 0.14. Boundary runs 10-30 epochs, not "20".
  B23 used a cosine learning rate.
- Body: "more than twice the accuracy" on ImageNet is now "one and a half to two and a half times" (ImageNet-1k 1.6x).
- Table 1: ViT-S AdamW standard rule letter C -> P (seeds 1 and 2 end partial).
- Body: "conclusions do not depend on the cut-off" replaced; accuracy changes little up to .4 and drops at .5 (C-5).
- Supplement: the excluded ImageNet-1k TPU round left the queue and failed its software check (not "never left").
- Body: SK "level with or just above ours" -> "close to ours, sometimes above and sometimes below".
- Supplement record: B1 "4 of 6 held, P4 in part"; B2 "4 held, T1 and VC2 in part"; both added to the misses list;
  B6 KB1 now says the predicted recovery (not persistence) was untested.
- Table 1: the R (recovered) marker was applied unevenly; dropped, superscripts now give the final state only.
- Minor: "almost every image" for the 100-epoch run; "one in six and one in four"; "more than sixtyfold"; Fig. 1 reference
  moved; nine backbones (ten once MaxViT lands); x/x* 1.67 at 2x; LaSalle cited; "several log entries corrected".

## B27 RESULTS (dino-b27, Kaggle 2xT4, 06:17 to ~10:15 UTC Dec 19; 4/4 runs finished, 0 failed; log kaggle_b27_stdout.txt)
| run                        | ep | final nproto | top | Hind | max top ep1-3 | label | kNN  | linear |
|----------------------------|----|--------------|-----|------|---------------|-------|------|--------|
| maxvit_food x1.25          | 10 | 57           | .16 | .07  | .45           | P     | .067 | .124   |
| maxvit_food x2.5           | 10 | 319          | .02 | .11  | .16           | H     | .075 | .128   |
| maxvit_food 16x standard   | 35 | 361          | .04 | .55  | .52           | H*    | .044 | .071   |
| maxvit_food 16x ours       | 35 | 708          | .02 | .50  | .23           | H     | .049 | .079   |
Cut-off .4 x the x 2.5 run: 128. *Collapsed at onset (4 prototypes, top .52 at epoch 1; 8 at epoch 2) and recovered.
- Q1 HELD: x 1.25 partial (57 < 128), x 2.5 healthy.
- Q2 HELD: standard rule top .52 at epoch 1.
- Q3 HELD: ours never above top .23 and ends healthy (708 prototypes, about twice the standard run's 361).
- Q4 HELD: kNN .049 vs .044 (+0.5), linear .079 vs .071 (+0.8). The gap is small; absolute accuracy is low after 35 epochs on Food-101.
Pair consistent with the paper (4/4).

## B33k: hand-off of the Colab B33 tail to the free Kaggle 2xT4 slot. REGISTERED 2026-12-19 ~11:20 UTC, before launch.
Script kaggle_dino_b33k.py (md5 bdebb154), built from kaggle_dino_b33a.py with only the config list and budget (9.5 h) changed.
Eight B33 configs, identical settings: fixed m .5 for all five families, and fixed m .8 for ConvNeXt, Swin and MaxViT.
gpu0 Mixer .5, ConvNeXt .5, MobileNetV3 .5, Swin .8, ConvNeXt .8; gpu1 MaxViT .5, Swin .5, MaxViT .8.
On the L4, B33 is stopped once its MobileNetV3 and Mixer fixed-.8 runs finish (a watchdog ends the worker when the ConvNeXt
fixed-.8 run starts, only while the flag /content/b33/handoff exists), so B32 starts about five hours earlier.
Predictions T1-T3 of B33 apply unchanged to these runs. Hardware differs from the other B33 runs (T4 instead of L4, same fp16 worker).
- B35 cancel requested by the user at 11:42 UTC Dec 19 (it had been queued since 07:54, probably holding a session slot ahead of B33k). The Kaggle connection refused the cancel (kernelSessions.cancel denied); the user is asked to stop it in the web UI. B33k (kernel id 153307218) queued since 11:31.
- B35 stopped by the user in the Kaggle web UI at ~11:44 UTC (status CANCEL_ACKNOWLEDGED; it never started). B33k left the queue and was RUNNING by 11:49 UTC, which confirms the queued TPU job was holding the second session slot. The ViT-B ImageNet-1k runs of B35 wait for the next quota; the ViT-S ImageNet-1k alternatives run as B32 on the L4.
- B33 L4 share COMPLETE (12/12) at 14:43 UTC; the watchdog stopped the worker at ConvNeXt fixed .8 as planned (8 configs are on Kaggle B33k).
  B32 did NOT start then: its wait loop used os.kill(pid, 0), which succeeds on the defunct (zombie) B33 parent, so the L4 sat idle
  14:43 to 15:42. Fixed by treating state Z as dead in b32_jobs.py and restarting the job runner; B32 noscale started 15:41:54 UTC.
  L4 results so far (kNN): MaxViT SK .074 (1553, H); MobileNetV3 fixed .8 .717 (195, H; max top .45); Mixer fixed .8 .852 (365, H;
  max top .55, above ours .816). Mixer SK ends with Hind .815 > .8, U by the label rule (a T1 miss unless rescored otherwise).

## B34 RESULTS (dino-b34, Kaggle 2xT4, 07:50 to ~16:00 UTC Dec 19; 10/10 runs finished, 0 skipped, 0 failed; log kaggle_b34_stdout.txt)
Seed 1 of the five 16x pairs (standard rule m .9 vs ours m .9^16). Cut-offs: MaxViT 128, MobileNetV3 68, Mixer 97, ConvNeXt 170, Swin 208.
| run (seed 1)               | ep  | final nproto | top | Hind | max top ep1-3 | min nproto | label | kNN  | linear |
|----------------------------|-----|--------------|-----|------|---------------|------------|-------|------|--------|
| maxvit_food standard       | 35  | 407          | .03 | .54  | .21           | 12         | H     | .048 | .075   |
| maxvit_food ours           | 35  | 995          | .01 | .35  | .19           | 30         | H     | .073 | .114   |
| mbv3_path standard         | 30  | 13           | .56 | 1.00 | .99           | 1          | U     | .529 | .445   |
| mbv3_path ours             | 30  | 393          | .08 | .44  | .43           | 10         | H     | .789 | .801   |
| mixer_eurosat standard     | 100 | 178          | .16 | .73  | .64           | 2          | H*    | .770 | .761   |
| mixer_eurosat ours         | 100 | 326          | .17 | .56  | .48           | 3          | H     | .846 | .834   |
| convnext_stl standard      | 25  | 211          | .09 | .60  | .52           | 3          | H*    | .431 | .457   |
| convnext_stl ours          | 25  | 749          | .03 | .47  | .26           | 73         | H     | .503 | .528   |
| swin_tin standard          | 25  | 756          | .01 | .48  | .53           | 19         | H*    | .063 | .191   |
| swin_tin ours              | 25  | 945          | .01 | .47  | .13           | 94         | H     | .062 | .200   |
*Collapsed at onset and recovered.
- Q2 (standard rule top >= .4 in epochs 1-3): HELD 4/5 (MobileNetV3 .99, Mixer .64, ConvNeXt .52, Swin .53). MISSED for MaxViT
  (max .21 in epochs 1-3; seed 0 reached .52). Its prototypes still fell to 12 at the start.
- Q3 (ours never top >= .9, ends healthy): HELD 5/5 (max top .48 at most; 326 to 995 prototypes).
- Q4 (ours kNN >= standard): HELD 4/5 (+2.5 MaxViT, +26.0 MobileNetV3, +7.6 Mixer, +7.2 ConvNeXt). MISSED narrowly for Swin
  (.062 vs .063, -0.1 kNN; linear .200 vs .191 favours ours). In seed 1 the Swin standard run recovered fully (756 prototypes)
  while in seed 0 it stayed partial (184), so the Swin gain in Table 1 shrinks from +4.2 (one seed) to +2.1 (two-seed mean).
13 of 15 predictions held. Two-seed kNN means (standard -> ours): MaxViT 4.6 -> 6.1, MobileNetV3 53.2 -> 77.2, Mixer 71.5 -> 83.1,
ConvNeXt 44.4 -> 50.2, Swin 4.3 -> 6.3. All ten runs with our rule across both seeds end healthy.
- B35 RELAUNCHED (user, Dec 19) at 16:39 UTC as dino-in1k-b35b (kernel id 153372304), the identical script kaggle_in1k_b35.py (md5 3972422c) and its pre-registered predictions; the first launch never trained. TPU quota 1.7 of ~20 h used before launch. Fallback agreed with the user: if still queued at 20:00 UTC, run the core ViT-B pair on a Colab TPU instead.

## B33 RESULTS (all 20 configs: 12 on the Colab L4, 8 as B33k on Kaggle 2xT4 11:47 to ~18:00 UTC Dec 19; 19 finished, 1 failed)
B33k log kaggle_b33k_stdout.txt. FAILED: ConvNeXt fixed .8 ran out of GPU memory in the evaluation after epoch 1 (ep1: 21 prototypes,
top .40), after Swin fixed .8 on the same GPU. Rerun as B33r (kaggle_dino_b33r.py, md5 f7d10809, the same config alone on a
fresh session), launched 18:03 UTC as dino-b33r.
kNN % (final prototypes; label with the family cut-offs of Table 1: 68, 97, 170, 208, 128):
| family     | no scaling   | fixed .5   | fixed .8   | SK           | ours s0 | ours 2-seed mean |
|------------|--------------|------------|------------|--------------|---------|------------------|
| MobileNetV3| 62.5 (35, U) | 77.7 (350) | 71.7 (195) | 73.3 (606)   | 75.4    | 77.2             |
| Mixer      | 75.1 (57, U) | 80.1 (211) | 85.2 (365) | 75.5 (323, U, Hind .815) | 81.6 | 83.1   |
| ConvNeXt   | 39.2 (281, U)| 51.9 (712) | FAILED     | 48.1 (1288)  | 50.1    | 50.2             |
| Swin       | 4.1 (354, U) | 6.5 (959)  | 6.2 (925)  | 6.45 (1513)  | 6.4     | 6.3              |
| MaxViT     | 3.5 (112, U) | 6.5 (787)  | 4.7 (280)  | 7.4 (1553)   | 4.9     | 6.1              |
Max top share in any epoch stays below .9 for every SK and fixed-centre run (largest .55, Mixer fixed .8).
- T1 (SK and both fixed centres never reach top .9 and end healthy, cut-off .4 x the family's ours run: 118, 92, 289, 372, 283):
  HELD for 12 of 14 scored runs. MISSED for Mixer SK (Hind .815 > .8, U) and MaxViT fixed .8 (280 < 283, P; healthy by Table 1's
  cut-off of 128). ConvNeXt fixed .8 pending (B33r).
- T2: no scaling ends near uniform (U) on all five families. Reported, not predicted.
- T3 (no alternative beats ours by more than 1 kNN point, against ours seed 0): HELD only for Swin (SK +0.05, fixed .5 +0.1).
  MISSED for MobileNetV3 (fixed .5 +2.3), Mixer (fixed .8 +3.6), ConvNeXt (fixed .5 +1.8), MaxViT (SK +2.5, fixed .5 +1.6).
  Against ours' two-seed mean the margins are fixed .5 +0.5 (MobileNetV3), fixed .8 +2.1 (Mixer), fixed .5 +1.7 (ConvNeXt),
  SK +1.3 (MaxViT), fixed .5 and SK +0.2 (Swin).
Reading: on these five families, the alternatives that also scale beta (SK, fixed .5, fixed .8) are as good as ours and sometimes
a few points better; our rule's clear win is over the standard rule and over leaving the momenta unscaled. Paper text updated
accordingly (6.1 alternatives paragraph, Discussion "Choosing among the alternatives").
- B32 noscale DONE 18:56 UTC (11,664 s on the L4, ~38 min/epoch): kNN .0188, linear .0427, 738 prototypes (H, cut-off 214), max top .12. Healthy but no more accurate than the standard rule (1.9) and below ours (3.0). SK started 18:56.
- B33r COMPLETE (dino-b33r, 18:03 to ~20:30 UTC Dec 19; log kaggle_b33r_stdout.txt). ConvNeXt fixed .8: kNN .501, linear .526,
  606 prototypes at the end (H; T1 cut-off 289), max top .40 at epoch 1, fewest prototypes 21 at epoch 1, then recovered.
  T1 HELD for it (13 of 15 overall). T3 HELD for it (50.1 vs ours 50.1 seed 0); the ConvNeXt row still misses T3 through fixed .5 (+1.8).
  (The traceback at the top of the log is the idle second worker, which had no config.) Table 1 now has every cell filled except
  the four ImageNet-1k alternatives, which B32 is producing on the L4.
- 2026-12-20 ~06:00 UTC: the Colab L4 runtime is GONE (list_runtimes empty; the session returns not found). B32 noscale was backed up
  (kNN .0188, 738 prototypes, H) and is now in Table 1. B32 SK finished ~22:10 UTC Dec 19 but was NOT backed up: the 22:20 backup
  call was interrupted waiting for approval and not retried before the runtime disappeared. Fixed .8 and fixed .5 are lost too.
  Three ImageNet-1k alternative cells (SK, fixed .8, fixed .5) remain empty. B35b (Kaggle TPU, which includes these four ViT-S runs)
  is still queued after 13.4 h. Kaggle GPU quota 32.2 of 45 h used (resets Dec 26).
- B32b registered (2026-12-20 ~06:10 UTC, user chose to rerun on a new Colab L4): training/a100/b32b_launch_cell.py, identical to b32_launch_cell.py except JOBS = SK, fixed .5, fixed .8 (same configs, seed 0, worker md5 36004ed6). Predictions of B32 unchanged. Each run is backed up off the runtime as soon as it ends.
- B32b DROPPED by the user (2026-12-20 ~06:10 UTC) before launch. The ImageNet-1k row of Table 1 keeps three empty alternative cells (SK, fixed .8, fixed .5); no scaling is filled. B35b stays queued on Kaggle and would fill them if it runs.
- 2026-12-20: fitted-line check requested by a simulated reviewer. On the 148 boundary runs a threshold on x/x* (LOO) and the best line x > a x* + b (in-sample grid) both reach 0.959, the same as Eq. (1); Eq. (1) (a=1, b=0) is among 365 tied (a, b) pairs (a from 0.62 to 1.38), so the data confirm Eq. (1) but do not pin the slope. Script results/analysis/fitted_line.py, output fitted_line_out.txt.

## B36: random-initialisation baselines (Kaggle 2xT4). REGISTERED 2026-12-20 ~11:15 UTC, before launch (user approved).
Purpose: a simulated reviewer asked whether "healthy" runs at 2-7% nearest-neighbour accuracy beat an untrained network.
Script kaggle_dino_b36.py (md5 a02222e0), built from kaggle_dino_b33a.py: epochs = 0, so the same evaluation (k-NN with 20
neighbours, linear probe, rho) runs on the untrained teacher (a copy of the randomly initialised student). Adds a ViT-B/12 at
96 px built like the ViT-S/12. Seeds 0 and 1 for each Table 1 setting except ImageNet-1k (no data on this worker):
ResNet-18 on CIFAR-10 and CIFAR-100, ViT-S/12 and ViT-B/12 on ImageNet-100, MobileNetV3/PathMNIST, MLP-Mixer/EuroSAT,
ConvNeXt-T/STL-10, Swin-T/Tiny-ImageNet, MaxViT-T/Food-101. Budget 5 h.
No prediction about the values. Reported: how far each trained run in Table 1 (standard rule, ours, alternatives) lies above
its random-initialisation value. If a row's trained values are within about a point of random initialisation, that row is
presented as a collapse test, not as evidence of feature quality.

## B37a / B37b: second seeds (seed 1) of the B33 alternatives for the five further families (Kaggle 2xT4). REGISTERED 2026-12-20 ~14:45 UTC (user: bring single-seed cells to two seeds).
kaggle_dino_b37a.py (md5 dbbe9115): SK and fixed m .5; kaggle_dino_b37b.py (md5 475220a1): no scaling and fixed m .8. Same configs as
B33 (seed 1 instead of 0), built from kaggle_dino_b33k.py; gpu0 Mixer, MobileNetV3, ConvNeXt, gpu1 Swin, MaxViT; budget 9 h each.
Predictions T1-T3 of B33 apply unchanged (T1: SK and fixed centres never reach top .9 and end healthy against .4 x ours; T3: no
alternative beats ours by more than one kNN point), scored per seed and on the two-seed means.
Queued behind B36 and the waiting TPU job B35b (the user keeps B35b queued).
- 2026-12-20: partial vs healthy accuracy in the 148 boundary runs (requested by a simulated reviewer). In all 11 settings that contain both outcomes, healthy runs have higher k-NN than partial runs, by 0.7 to 8.2 points (mean 3.3; ResNet-18/CIFAR-10 near-boundary slow-teacher: 53.4% healthy, n=25, vs 49.5% partial, n=25). Labels: 82 healthy, 60 partial, 4 dominant, 2 uniform. Script results/analysis/partial_knn.py.
- 2026-12-20: fast-teacher check requested by a simulated reviewer. Of the 148 boundary runs, 16 have 1-beta > 0.03 (beta .95/.97). Eq. (1) is right on 13 of 16 (0.81) vs 129/132 (0.98) for slow teachers; the discrete-time form x > x*/beta gives the same 13/16, so it does not explain the fast-teacher margin. Not added to the paper (which already states the margin is measured, not derived). Script results/analysis/fast_teacher.py.

## B38: real large batches (Kaggle 2xT4). REGISTERED 2026-12-20 ~15:00 UTC, before launch (user approved).
Purpose: five of six simulated reviewers objected that no batch is ever really enlarged. Script kaggle_dino_b38.py (md5 251eb818),
built from kaggle_dino_b33a.py: ResNet-18/CIFAR-10, DINO's recipe (REC: 100 epochs, tau .04 -> .07 over 30 epochs, 6 local crops),
from a base batch of 256: 1x reference (256), 16x (4,096) and 32x (8,192) images per step, lr scaled by sqrt(batch/256) as in all
CIFAR batch runs; standard rule (m .9, beta .996^k) vs ours (m .9^k), seeds 0 and 1. x: 1x 25; 16x standard 1.61 (x* 1.5, fast
teacher 1-beta .062, inside the 1.35 x* margin), ours 13.1; 32x standard 0.83, ours 8.0. gpu0: reference and the 32x runs;
gpu1: the 16x runs. Budget 9 h. Healthy cut-off: .4 x the reference run's final prototypes.
Predictions:
- L1: the 32x standard rule collapses at the start (top >= .9 in some epoch 1-3) and does not end healthy (or diverges), both seeds.
- L2: the 16x standard rule collapses at the start (top >= .4 or fewer than 20 prototypes in some epoch 1-3), both seeds.
  Its final state is reported, not predicted (it recovered under the schedule at base batch 64).
- L3: ours at 16x and 32x never reaches top >= .9 and ends healthy, all four runs.
- L4: ours reaches at least the standard rule's kNN at each k and seed.
- B38 AMENDED before launch (user, 2026-12-20 ~15:10 UTC): kaggle_dino_b38.py now md5 2983fdfa. Two runs added, the standard rule at the
  base learning rate (lr_mult 1.0, i.e. not scaled, 4x lower at 16x and 5.7x lower at 32x), seed 0: B38_L16_standard_baselr_s0 (gpu1),
  B38_L32_standard_baselr_s0 (gpu0). Purpose (a simulated reviewer): is the 32x gain only about avoiding divergence? Gradient clipping
  at norm 3 (DINO's default) is already on in every run. Budget 10 h. Prediction L5: the standard rule at the base learning rate still
  collapses at the start (top >= .4 or fewer than 20 prototypes in some epoch 1-3) at both k, since the learning rate does not enter x;
  whether it diverges or recovers is reported, not predicted.

- 2026-12-20 Table 2 under the ORIGINAL label (absolute cut-off of 150 prototypes; requested by simulated reviewers). 148 runs,
  71 healthy (82 under the relative label). Eq. (1): all .87, in scope (beta >= .97) .92, near boundary .87. No-training rules
  (all runs, LOO where fitted): m <= .9 .51, x > 1 .61, threshold on m .68, threshold on x .69; Eq. (1) still far ahead of them.
  Training statistics (LOO): epoch-10 mean entropy .92 (all), .91 (in scope); epoch-5 mean entropy .96 near the boundary. Under the
  absolute label, statistics read after 5-10 epochs therefore overtake Eq. (1); the main text's claim that no statistic from the
  first ten epochs does as well holds only under the relative label. Why the relative label: an absolute 150 ignores that settings
  differ in how many prototypes even their best run uses (reference runs use 121 to 501 at beta .95 to .999), so it labels near-best
  runs of fast-teacher settings as failures. Scripts results/analysis/baselines_abs150.py, simple_rules_abs150.py (+ _out.txt).

## B39: student-gain measurement (Kaggle 2xT4). REGISTERED 2026-12-20 ~15:45 UTC, before launch (user approved).
Purpose: every simulated reviewer said the fast-student assumption (g_s >> 1-beta) is never measured. Script kaggle_dino_b39.py
(md5 22c1ade9), built from kaggle_dino_b33a.py with one change: during the existing centre kick (frac .4 of tau_t on a zero-mean
+-1 pattern over the 256 most-used prototypes) it also records the student's mean logit u along the kick direction per step, with
the teacher's v and the centre c (KICKRAW line, 200 steps before and 300 after). Runs: ResNet-18/CIFAR-10, constant schedules,
x = 2.5, tau_t .04: beta .99 (AdamW), beta .996 (AdamW), beta .996 (LAMB); ViT-S/12 ImageNet-100, beta .996 (AdamW). Analysis:
fit u_{t+1} - u_t = g_s (r (v_t - c_t) - u_t) + const over the first steps after the kick (r = tau_s/tau_t); compare g_s with 1-beta.
Prediction S1: g_s exceeds 1-beta by at least a factor of ten in all four runs (the fast-student regime). If not, it is reported.

## B36 RESULTS (dino-b36, Kaggle 2xT4, ~14:00 to ~15:35 UTC Dec 20; 18/18 evaluations, log kaggle_b36_stdout.txt)
Untrained network (random initialisation), kNN % mean of seeds 0 and 1 (linear probe in brackets; ViT-B linear probe not returned):
ResNet-18 CIFAR-10 37.8 (42.9); ResNet-18 CIFAR-100 15.1 (19.9); ViT-B/12 IN-100 3.8; ViT-S/12 IN-100 4.1 (7.0);
MobileNetV3 PathMNIST 36.4 (34.5); MLP-Mixer EuroSAT 64.8 (63.5); ConvNeXt-T STL-10 25.7 (27.2); Swin-T Tiny-IN 2.4 (6.6);
MaxViT-T Food-101 2.9 (6.1). ImageNet-1k not measured (no data on this worker).
- Our rule is above the untrained network on every measured row: +45.7 (CIFAR-10), +26.0 (CIFAR-100), +40.8 (PathMNIST),
  +24.6 (STL-10), +18.3 (EuroSAT), +3.9 (Tiny-IN), +3.2 (Food-101), +2.3 (ViT-S LAMB), +1.1 (ViT-S AdamW), +0.7 (ViT-B).
- The standard rule falls BELOW the untrained network on five rows (CIFAR-10, CIFAR-100, ViT-B, ViT-S AdamW, ViT-S LAMB): collapse
  destroys the features. Fixed m .8 is below it on CIFAR-10, CIFAR-100 and ViT-B; no scaling on CIFAR-100 and ViT-S AdamW.
- Pre-registered rule applied: ViT-B (+0.7) and ViT-S AdamW (+1.1) lie within about a point of the untrained network, so these two
  rows are evidence about collapse, not about feature quality.
- 2026-12-20 ~16:05 UTC: B38 (md5 0d388800, budget cut to 9.5 h) and B39 (md5 66665b1f, budget cut to 2 h) LAUNCHED on Kaggle (user: run now). Only the session budgets changed, to keep both inside the 11.7 GPU-hours left this week (pay_to_scale is on). B37a/b wait for the Dec 26 reset.

## Fast-teacher margin from theory: momentum in the student's optimiser (2026-12-20, user request "try deriving the fast-teacher margin")
MODEL. Discrete-time common part with the worker's update order and a student that follows its gradient with gain kappa and Adam's
first-moment momentum b1 (second moment frozen): mom_t = b1 mom_{t-1} + (1-b1)(u_t - r(v_t - c_t)); u_{t+1} = u_t - kappa mom_t;
v_{t+1} = beta v_t + (1-beta) u_{t+1}; c_{t+1} = m c_t + (1-m) v_t. Characteristic polynomial
(z-beta)(z-m)[(z-1)(z-b1) + k z] - (1-beta) r k z^2 (z-1), k = kappa(1-b1). Scripts theory/margin_theory.py (roots and direct
simulation agree), theory/fastbound.py (frequency-domain boundary, cross-checked against the roots).
RESULT. X(beta; b1) = sup over student gains of the critical x. Without momentum (b1 = 0, gains up to one full step) X = x*/beta
exactly (the known discrete bound). With b1 = 0.9, X/x* = 1.005, 1.016, 1.043, 1.079, 1.125, 1.181, 1.263, 1.421, 1.658, 1.994 at
1-beta = .004, .01, .02, .03, .04, .05, .062, .08, .10, .12 (tau_t .04). Leading order: X ~ x*/(beta (1 - r Q (1-beta)^2)),
Q = ((1+b1)/(4(1-b1)))^2 = 22.6, accurate up to 1-beta ~ .03; the worst gain is kappa ~ 4(1-b1)/(1+b1) = 0.21 there. Mechanism: the
momentum student's in-phase response to an oscillating target exceeds one below its resonance, so the loop sees a gain above r once
its oscillation period (87 steps at 16x, 36 at 32x) approaches the momentum memory 1/(1-b1).
The 16x standard rule (beta .9379, m .9, x/x* 1.073) is unstable for every student gain in [0.126, 18.3] with b1 = .9 and stable for
every gain without momentum.
DATA (no fitted constant; results/analysis/momentum_margin_eval_out.txt): the rule x > X(beta; .9) is right on 145/148 boundary runs
(Eq. 1: 142), on 16/16 fast-teacher boundary runs (Eq. 1: 13, calibrated 1.35 margin: 13), on 12/15 runs of the B21 margin sweep
(Eq. 1: 10, calibrated: 11) and on 28/31 fast-teacher runs overall (Eq. 1: 23, calibrated: 24). Its three misses: beta .88 at
x/x* 1.6 and 2.0 (healthy, bound 2.0 is conservative there) and beta .95 at 1.25 (partial, 37 vs cut-off 48; bound 1.18).
CAVEATS. A worst case over the unknown student gain, so a bound, not a point prediction; not yet tested by intervention.

## B40m: CPU mini-experiment, does the optimiser's b1 move the collapse boundary? REGISTERED before launch (2026-12-20 ~17:00 UTC).
Script theory/mini_dino.py (md5 4b09f517): real CIFAR-10 (first 12,800 training images), small CNN (3 conv stages, width 16), the DINO head
(MLP 1024-1024-256, 4,096 normalised prototypes), same loss and per-step update order as the GPU worker, AdamW lr 5e-4 (2 warm-up
epochs, then constant), batch 128, 14 epochs (1,400 steps), tau_t .04, tau_s .1, constant beta = .88, x/x* in {1.15, 1.45, 2.0, 3.0},
AdamW b1 in {0, 0.9, 0.95}. 12 runs, CPU. A kick to the centre at steps 700 and 1100 in the x/x* = 3 runs records the student's response.
Healthy: top < .9, Hind <= .8 and prototypes in use >= 0.4 x the x/x* = 3 run of the same b1.
Theory bounds X/x* at beta .88: 1.14 (b1 0), 1.99 (b1 .9), 5.5 (b1 .95).
- M1 (holds for every student gain): with b1 = 0 the runs at x/x* = 1.45 and 2.0 are healthy.
- M2 (direction; needs the student's gain inside the unstable window): at x/x* = 1.15, 1.45 and 2.0 the prototypes in use do not
  increase from b1 = 0 to .9 to .95, and the lowest healthy x/x* does not decrease with b1.
- M3 (decisive): at x/x* = 1.45, b1 = 0 is healthy and b1 = .95 is not. If both have the same outcome, the mechanism is not supported here.

## One student gain reproduces the measured crossings (2026-12-20 ~16:50 UTC; post hoc, ONE fitted parameter; theory/one_gain.py)
All 31 fast-teacher runs with constant beta (16 boundary runs at beta .95/.97 and 15 runs of the B21 margin sweep at beta .95/.938/.88)
are ResNet-18 on CIFAR-10 at batch 256 with AdamW at lr 5e-4, so one peak student gain is expected. With b1 = .9 the momentum model's
critical x/x* at gain kappa is, for beta = .88/.938/.95/.97: kappa .15: 1.09/1.14/1.12/1.06; .20: 1.30/1.21/1.16/1.08;
.25: 1.47/1.25/1.18/1.08; .28: 1.55/1.26/1.18/1.08; .35: 1.70/1.26/1.18/1.08; .5: 1.90/1.25/1.16/1.07; 1.0: 1.96/1.18/1.12/1.05.
- A single gain kappa in [0.25, 0.29] classifies 30/31 runs (worst-case bound, no fit: 28/31; calibrated 1.35 margin: 24/31; Eq. 1: 23/31).
  It puts the crossing at beta .88 between 1.47 and 1.55, inside the measured bracket 1.45-1.6, which the worst-case bound (1.99) overshoots.
- Reading: the gain that fits is close to the worst-case gain for beta >= .938 (kappa* ~ 0.25-0.35), which is why the worst-case bound is
  tight at 8x and 16x and conservative only at 32x (kappa* ~ 0.7 there).
- Status: a one-parameter fit on the same runs it is scored on. It becomes evidence only if an independent measurement of the student's
  gain lands near it (B39, S2 below) or the b1 intervention moves the boundary (B40m).

## B39 additional analysis S2. REGISTERED 2026-12-20 ~17:00 UTC, before any B39 output was read (session still running).
Fit to each KICKRAW trace, on deviations from the mean of the 200 pre-kick steps: du_{t+1} = du_t - kappa mom_t,
mom_t = b1 mom_{t-1} + (1-b1)(du_t - a r d(v-c)_t), free-running over the 300 post-kick steps with the recorded v_t - c_t as input,
least squares on du. Free: kappa (log grid .002 to 2) and the DC gain a (linear). Models: b1 = .9 fixed, b1 = 0 (first order), b1 free.
- The kick is at epoch 10 of 12, where the cosine schedule has brought the learning rate to 0.0955 of its peak. If the gain scales with
  the learning rate (Adam), the peak gain 0.27 that fits the crossings predicts kappa_kick ~ 0.026 for the two ResNet-18 AdamW runs.
- S2a: fitted kappa (b1 = .9 model) in the two ResNet-18 AdamW runs lies in [0.013, 0.052] (factor two around 0.026).
- S2b (weak, near critical damping): the b1 = .9 model fits no worse than the first-order model (RSS ratio <= 1) in at least 3 of 4 runs.
- Stated in advance: B4's kicks showed that the trained state has saturated softmax outputs and neutral directions, so the DC gain a may
  differ from one and S2 can fail for reasons other than momentum. S2 is supporting evidence either way; the decisive test is the b1
  intervention (B40m on CPU, then on the paper's ResNet-18 setting when GPU quota allows).
- Consequence for S1 (g_s >= 10 (1-beta) at the kick): if kappa_kick ~ 0.026, S1 FAILS at both beta .99 (needs .1) and .996 (needs .04).
  S1 was written for the peak learning rate and the kick sits at 10% of it. Noted before the results; S1 is scored as registered.
- M4 (added 2026-12-20 17:00 UTC, when only the first run, x/x* 1.45 with b1 0, had finished and no kick run had started): fitting the
  momentum model with b1 free to the kick traces of the three x/x* = 3 runs (theory/kick_mom_fit.py, self-tested on synthetic traces)
  recovers a b1 that follows the optimiser's: fitted b1 <= 0.5 in the b1 = 0 run, in [0.8, 0.97] in the b1 = .9 run and >= 0.9 in the
  b1 = .95 run, in at least 4 of the 6 kicks. Caveat stated in advance: the kicks probe the trained state (B4's lesson), so a poor fit
  (R2 < 0.3) makes a kick uninformative, and it is then reported as such, not counted.

## Momentum margin: corrections, closed forms and consequences (2026-12-20 ~17:20 UTC)
- CORRECTION to the entry above. The leading-order coefficient is Q = 1/(4(1-b1)^2) = 25 for b1 = .9 (not ((1+b1)/(4(1-b1)))^2 = 22.6), and
  the worst gain for slow teachers is 2(1-b1) = 0.2 (not 4(1-b1)/(1+b1)). So X ~ x*/(beta - r ((1-beta)/(2(1-b1)))^2). Checked by
  theory/lead_check.py: the implied Q tends to 25.0, 6.25 and 1.00 for b1 = .9, .8 and .5 as 1-beta -> 0.
- Symbolic checks (theory/sym_checks.py, all pass): the quartic is the characteristic polynomial of the four-state map; without momentum the
  Jury condition 1 - c0^2 - c1 + c0 c2 > 0 equals F = (1-bm)(1-ba)(1-ma) - eb g r (1-bma) > 0, the other Jury conditions hold for all rates
  in (0,1], F is convex in m, F(m=1) < 0 and F at x = x*/beta equals r(r-1) eb^3 (1-g)/beta >= 0, so x > x*/beta suffices for every gain
  up to one and is exact at gain one; Gamma = Re H - tan(w/2) Im H in closed form; its maximum over the gain sits at
  g = (mu-1) chi/(1-sigma) and equals (mu-1)(1+sigma)/(2(mu sigma - 1)) = 1 + w^2/(4(1-b1)^2) + O(w^4).
- One-dimensional form (theory/xscan.py): the characteristic polynomial is D(z) + k N(z), so a root sits on the unit circle for some gain
  exactly when -D/N is real and positive, and "real" is a quadratic in m. X is the maximum of an explicit function of the frequency.
  It reproduces the two-dimensional search to four digits and is what the candidate checker uses (pure Python, 0.03 s).
- Table (b1 = .9, tau_t .04, beta = .996^k): X/x* = 1.005, 1.012, 1.030, 1.086, 1.264, 1.550, 2.001 at k = 1, 2, 4, 8, 16, 24, 32. At tau_t .07:
  1.005, 1.010, 1.025, 1.066, 1.196, 1.403, 1.719. Without momentum (all gains below two): 1.004 ... 1.069, 1.108, 1.151.
  Standard rule (m .9): x/x* = 2.11, 1.07, 0.73, 0.55 at k = 8, 16, 24, 32. Fixed .8: 2.15 at 16x (clears 1.26), 1.11 at 32x (below 2.00).
  Fixed .5: 5.37 and 2.77 (clears both). Ours: 8.74 and 5.35. So the margin also explains why fixed .8 trains at 16x and diverges at 32x,
  which Eq. (1) alone does not (1.11 > 1).
- NEW CONSEQUENCE (not yet tested): very fast teachers have no safe centre momentum for every gain. With b1 = .9 and tau_t .04 our rule is
  stable for every gain up to k = 40 (1-beta .148). At k = 48, 64, 100 it is unstable for gains above 1.48, 0.73, 0.50, and so is an
  instant-follow centre (m = 0), while the same loop without momentum is stable (rho .67 to .87). Direct simulation of the four-state
  recursion agrees with the roots (growth +0.005 to +0.009 per step). At tau_t .07 the every-gain range reaches k = 48. In the model SK
  (centre equal to the same step's batch mean) has no loop at all, so it stays safe. The paper's sentence that our rule "reaches scale-ups
  of roughly a hundred" came from x > x* with the calibrated margin and must change: every gain up to about 40x, gains below one half up to
  about 100x.
- Candidate checker with the derived margin (scratch checker_cand/, the repo's checker is unchanged so far), same 20% NEAR band:
  148 boundary runs 145/148 (was 142), close to boundary 64/67 (was 62), confident verdicts 130/131 (same); 28 held-out centring runs
  26/28 (same), confident verdicts 22/23 (was 21/21: the ViT-B 16x run from m .99 base, x/x* 1.59, moves from NEAR to STABLE and its
  seed 1 ended partial); margin sweep (17 runs): confident 6/6, NEAR healthy in 4 of 5, AT RISK not healthy in 4 of 6 (was 6/6, 3/4, 4/7).
  Crossover epochs of the recipe runs are unchanged (9.4, 15.6, 23.5, 44.7). 16x standard rule under DINO's schedule: required ratio
  cleared from epoch ~3.6.
- 2026-12-20 16:49 UTC: B38 and B39 both RUNNING on Kaggle (launched 16:05, exact start not logged). Result checks scheduled: B39 at 18:25 UTC, B38 at 01:50 UTC Dec 21. The TPU job dino-in1k-b35b is still queued and did not block them.

## B40: the optimiser's momentum on the paper's own sweep setting (Kaggle 2xT4). REGISTERED 2026-12-20 ~17:30 UTC, NOT launched (no quota until Dec 26).
Script kaggle_dino_b40.py (md5 dd591aad), built from kaggle_dino_b39.py with one change to the worker: AdamW and LAMB take betas = (cfg b1, 0.999),
default 0.9. Ten runs, ResNet-18 on CIFAR-10, exactly the B21 sweep recipe (20 epochs, constant beta, tau_t .04, batch 256, AdamW lr 5e-4), about
13 minutes each, session budget 1.6 h. Known when this was written: the first four CPU runs of B40m (small CNN, beta .88, x/x* 1.45: 171 prototypes
with b1 0, 31 with .9, 28 with .95; x/x* 2.0 with b1 0: 164).
Runs: beta .88 (32x) with b1 0 at x/x* 3.0, 1.15, 1.45 and with b1 .95 at 3.0, 1.6; beta .938 (16x) with b1 0 at 3.0, 1.15 and with b1 .95 at 3.0, 1.45, 2.0.
B21 with b1 .9, for comparison: beta .88: 26, 26, 38, 60, 71 prototypes at 1.15, 1.45, 1.6, 2.0, 3.0; beta .938: 43, 84, 97, 108 at 1.15, 1.45, 2.0, 3.0.
Theory. Worst case over gains, X/x*: beta .88: 1.15 (b1 0), 2.00 (.9), none (.95); beta .938: 1.07 (b1 0), 1.26 (.9), 1.71 (.95).
At the single gain that fits B21 (0.25 to 0.29) the crossing is at 0.92-0.96, 1.47-1.58, 1.97-2.17 for beta .88 and 0.99-1.01, 1.25-1.26, 1.68-1.71 for beta .938.
Healthy: top < .9, Hind <= .8 and prototypes >= 0.4 x the x/x* = 3 run of the same beta and b1.
- G0 (validity): each of the four references ends with at least 40 prototypes and top < .9. A group whose reference fails is reported as uninformative.
- G1 (no momentum removes the margin): with b1 0, beta .88 is healthy at x/x* 1.45 and at 1.15 (with b1 .9 both were not), and beta .938 at 1.15
  reaches at least 0.6 x its reference (with b1 .9 it reached 0.40).
- G2 (more momentum widens it): with b1 .95, beta .938 is not healthy at x/x* 1.45 (healthy with b1 .9, 0.78 of its reference) and healthy at 2.0;
  beta .88 is not healthy at 1.6 (healthy with b1 .9).
- G3 (direction, weaker): in each of the five non-reference settings the ratio prototypes/reference moves in the predicted direction relative to b1 .9.
If G1 and G2 both fail the momentum mechanism is not the explanation of the margin on this setting, and the paper keeps the measured margin.

## B39 RESULTS (dino-b39, Kaggle 2xT4, complete by 17:29 UTC Dec 20; 4/4 runs healthy, log kaggle_b39_stdout.txt; scripts theory/b39_score.py, theory/kick_mom_fit.py)
All four runs ended healthy (ResNet-18: 277, 305 and 183 prototypes; ViT-S: 468). The kick sits at 0.0955 of the peak learning rate for
ResNet-18 (epoch 10 of 12) and 0.3455 for ViT-S (epoch 5 of 7). The KICKRAW line holds 200 post-kick steps.
- S1 (registered: g_s >= 10 (1-beta) in all four runs, first-order fit over the first steps after the kick): FAILS in 4 of 4.
  The window was not fixed in advance, so three are given. g_s over the first 20 / 50 / 100 steps:
  ResNet-18 beta .99 AdamW:  0.014 / 0.020 / 0.016 (s.e. 0.03 / 0.011 / 0.008) = 1.4 to 2.0 x (1-beta); needed 0.10.
  ResNet-18 beta .996 AdamW: -0.028 / 0.019 / 0.023 (s.e. 0.022 / 0.011 / 0.007) = up to 5.7 x (1-beta); needed 0.04.
  ResNet-18 beta .996 LAMB:  -0.002 / 0.015 / 0.014 (s.e. 0.017 / 0.006 / 0.004) = up to 3.8 x (1-beta); needed 0.04.
  ViT-S beta .996 AdamW:     -0.075 / -0.019 / -0.004: no measurable response of the student along the kick direction (its mean logit
  moved by +0.002 where the target moved by -0.04 to -0.07; all fits R2 < 0.25). Uninformative, not a measurement of a slow student.
  So late in training, at a tenth of the peak learning rate, the ResNet-18 student is 1.4 to 6 times faster than its teacher, not ten
  times. I had noted before reading the results that S1 was likely to fail for this reason; it is scored as registered, as a FAIL.
  In Theorem 2 these gains put the exact boundary at x* - Delta with Delta = 0.10 to 0.42 (7 to 28 % of x*); at ten times the gain,
  which is what a gain proportional to the learning rate would give at the peak, Delta is below 0.01. The peak gain is not measured.
- S2a (registered: momentum-model gain of the two ResNet-18 AdamW runs in [0.013, 0.052], predicted 0.026 from the gain that fits the
  fast-teacher crossings): HOLDS. Fitted gain 0.039 in both runs (R2 0.79 and 0.85). If the gain scales with the learning rate this is 0.41
  at the peak, against 0.25 to 0.29 from the crossings: the two independent estimates agree within a factor of 1.5.
- S2b (registered as weak: the b1 = .9 model fits no worse than the first-order model in at least 3 of 4 runs): FAILS, 1 of 4
  (RSS ratios 0.99, 1.06, 1.64, 1.01). At this gain the response is close to critically damped, so the two models are nearly
  indistinguishable, as stated in advance. With b1 free the two AdamW ResNet-18 runs give b1 = 0.82 and 0.80 (R2 0.80 and 0.87),
  LAMB gives 0.20 (R2 0.95, first order fits best) and ViT-S is uninformative.
- The fitted DC gain a is 0.30 to 0.60, not 1: at the trained state the student's mean logit follows only a third to a half of the
  linearised target, as B4's kicks already suggested (saturated softmax). The kicks measure the trained state, not the start of training.
- Reading. B39 does not confirm the fast-student assumption as registered. It does give an independent, order-of-magnitude check of the
  student gain that the momentum model needs to reproduce the fast-teacher crossings. It says nothing decisive about momentum itself.

## B40m-2: dose-response in b1 at x/x* = 1.45, and second seeds (CPU). REGISTERED 2026-12-20 17:56 UTC, before launch.
Known when this was written: B40m runs 1 to 9 (prototypes at epoch 14: b1 0: 171, 164, 197 at x/x* 1.45, 2.0, 3.0; b1 .9: 31, 82, 133;
b1 .95: 28, 32, 37). The three runs at x/x* 1.15 are still running.
Same script and settings as B40m (theory/mini_dino.py, beta .88, 14 epochs). Six runs: b1 = 0.8 and 0.5 at x/x* 1.45 and 3.0 (seed 0),
and seed 1 of b1 = 0 and b1 = 0.9 at x/x* 1.45.
Theory: at beta .88 the worst-case required ratio is X/x* = 1.15 (b1 0), 1.19 (.5), 1.39 (.8), 2.00 (.9). So x/x* = 1.45 is above the
required ratio for b1 <= 0.8 (stable for EVERY student gain) and below it for b1 = 0.9. This is a parameter-free prediction that can fail.
Healthy: top < .9, Hind <= .8 and prototypes >= 0.4 x the x/x* = 3 run of the same b1 (seed 0 references: 197 for b1 0, 133 for b1 .9).
- D1 (falsifiable): b1 = 0.8 at x/x* 1.45 is healthy. If it is not, the lemma's "stable for every gain above X" fails on this network.
- D2: b1 = 0.5 at x/x* 1.45 is healthy.
- D3 (seeds): seed 1 at x/x* 1.45 is healthy with b1 0 and not healthy with b1 .9 (against the seed-0 references).
- D0 (validity): the references for b1 .5 and .8 at x/x* 3 end with at least 80 prototypes.

## Independent check of the margin lemma (2026-12-20 ~18:00 UTC; a fresh agent with its own code, scripts in scratch lemma_check/)
Brief: find errors in paper/app_momentum.tex without using any of my scripts. Verdicts: the quartic, the no-momentum condition (600,000 random
draws, 0 mismatches), the boundary relation (14,000 unit-circle roots) and the worst-gain formula are CORRECT, checked symbolically and
numerically. The one-dimensional computation of X matches its own brute-force search to 6e-10. Problems it found, all fixed in the draft:
- Three table cells were rounded wrongly by me: X/x* at k = 1 is 1.00, not 1.01 (tau_t .04 and .07, b1 .9), and 1.02, not 1.03, at k = 4, tau_t .07.
- The step "stable for every gain when x > X" rests on the fastest centre (m = 0) being stable for every gain, which I had only checked
  numerically at three temperatures. It is FALSE for large temperature ratios. Exact criterion (Jury at m = 0, re-derived by hand and
  checked on 300 random cases here): m = 0 is stable for every gain in (0, 2 mu) iff r <= R = (1+b b1)(1+b)(1-b1) / (2(1+b1)(1-b)(1-b b1)).
  With b1 = .9 this holds on the standard rule up to k = 39 at tau_t .04, k = 56 at .07, k = 33 at .03. The lemma is now stated for r <= R.
  For r > R an instant-follow centre is unstable for the largest gains, slightly slower centres can still be stable for every gain
  (beta .85: m in [0.005, 0.34]), and at still faster teachers no m is (beta .80). Our rule: stable for every gain up to k = 41 at
  tau_t .04 (k = 57 at .07); at k = 42 unstable for gains in [4.8, 27.6]; at k = 48, 64, 100 for gains above 1.5, 0.7, 0.5.
- Wording: "real and positive" needed the upper limit on the gain; k was used for two things (now q = g_s(1-b1)); X depends on r as well;
  the Adam second-moment horizon (1,000 steps) is NOT long against the loop period for slow teachers (1,300 steps at k = 1), only for fast
  ones; "the in-phase response exceeds one" was imprecise (Gamma combines overshoot and lag; without momentum Re H < 1); the leading-order
  formula is within 2% only up to 1-beta = .03 for b1 = .9, tau_t = .04 (it has a pole at .119), which the text now says.
- Not checked by anyone: gains that vary in time, the frozen second moment of Adam, and a proof that there is a single unstable band for r <= R.
- M4 of B40m (kick fits on the three reference runs; a logging bug in mini_dino.py lost the first of the two kicks in each run, so 3 kicks, not 6):
  b1 free gives 0.00 (optimiser b1 0, R2 .85), 0.97 (b1 .9, R2 .76) and 0.00 (b1 .95, R2 .62): 2 of 3 in the registered ranges. But the
  fitted DC gains are 24, -5 and 4 instead of about 1, so these traces do not follow the linear model at the trained state. M4 is
  UNINFORMATIVE and is not used as evidence in either direction.

## B40m RESULTS (CPU, 12/12 runs, 16:40 to 18:20 UTC Dec 20; theory/b40m_score.py; data margin/b40m.jsonl)
Prototypes in use at epoch 14 (beta .88, x/x* = 1.15 / 1.45 / 2.0 / 3.0):
  b1 0:   113 / 171 / 164 / 197      b1 .9:  14 / 31 / 82 / 133      b1 .95:  4 / 28 / 32 / 37
- M1 (b1 0 healthy at x/x* 1.45 and 2.0): HOLDS (171 and 164 against a cut-off of 78.8). b1 0 is also healthy at 1.15 (113).
- M2 (direction): prototypes fall with b1 at all three settings (113 > 14 > 4, 171 > 31 > 28, 164 > 82 > 32): HOLDS. "The lowest
  healthy x/x* does not decrease with b1", scored against the same-b1 reference as registered: 1.15 (b1 0), 2.0 (b1 .9), 1.45 (b1 .95):
  FAILS by its letter at b1 .95, because the b1 .95 reference at x/x* 3 itself uses only 37 prototypes, so its cut-off is 14.8.
- M3 (decisive: at 1.45, b1 0 healthy and b1 .95 not): FAILS by its letter for the same reason (28 prototypes against a cut-off of 14.8).
  Against the b1 0 reference (78.8) all four b1 .95 runs are not healthy. I did not register what to do when a reference does not train
  (B40 on GPU has G0 for this; B40m did not), so M3 is scored as FAILED. The theory predicts the degenerate reference (X/x* = 5.5 at
  b1 .95, above x/x* 3), but an optimiser that is simply worse at b1 .95 would give the same picture. Control B40m-3 below.
- b1 .9: healthy at 2.0 (82 against 53.2), not at 1.45 or 1.15. The worst-case X/x* is 1.99. b1 0: healthy at every x/x* tested,
  including 1.15, where X/x* = 1.15.
- M4: uninformative (see the independent-check entry).
B40m-2 so far: b1 .8 at x/x* 1.45 healthy (126 against 72.8; its reference 182): D1 HOLDS. Seed 1 of b1 0 at 1.45 healthy (140): first half of D3 holds.
So at beta .88 and x/x* 1.45 the outcome changes between b1 .8 (healthy, X/x* = 1.39) and b1 .9 (not, X/x* = 1.99), where the
parameter-free bound puts the change.

## B40m-3: control, is b1 .95 simply a bad optimiser setting here? REGISTERED 2026-12-20 18:24 UTC, before launch.
Same script, beta .97 (a teacher 2.5 times slower than at .88), x/x* 3, seed 0, b1 in {0, 0.9, 0.95}. Theory: X/x* = 1.03, 1.08, 1.19 and
R > r for all three, so all three are above the required ratio with a wide gap.
- C1: b1 .95 at beta .97 uses at least 0.4 x the prototypes of b1 0 at beta .97 (healthy by the b1 0 reference). If it fails, b1 .95 is
  intrinsically poor on this network and the b1 .95 arm of B40m is confounded; the b1 .8 / .9 contrast then carries the evidence.
- C2: the same for b1 .9.

## B40m-2 and B40m-3 RESULTS (CPU, 18:00 to 18:43 UTC Dec 20; data margin/b40m2.jsonl, b40m3.jsonl)
Prototypes at epoch 14, beta .88, x/x* 1.45 (reference at 3.0 in brackets): b1 0: 171 and 140 (two seeds; 197); b1 .5: 154 (228);
b1 .8: 126 (182); b1 .9: 31 and 29 (two seeds; 133); b1 .95: 28 (37).
- D0 (references for b1 .5 and .8 >= 80): HOLDS (228, 182).
- D1 (falsifiable, b1 .8 at 1.45 healthy, X/x* = 1.39 < 1.45): HOLDS (126 against 72.8).
- D2 (b1 .5 at 1.45 healthy): HOLDS (154 against 91.2).
- D3 (seed 1: b1 0 healthy, b1 .9 not, at 1.45): HOLDS (140 against 78.8; 29 against 53.2).
- C1 (b1 .95 at beta .97, x/x* 3, at least 0.4 x the b1 0 run): HOLDS (247 against 0.4 x 311 = 124.4).
- C2 (the same for b1 .9): HOLDS (288).
Reading. At x/x* 1.45 the outcome switches between b1 .8 and .9 in two seeds, where the parameter-free X/x* passes 1.45 (1.39 to 1.99).
Without momentum every run trains well at beta .88 down to x/x* 1.15. The b1 .95 optimiser trains well at a slower teacher (247 at
beta .97) but not at beta .88 at any x/x* tested, as the lemma predicts (X/x* = 5.5, close to the largest possible x/x* of 5.55). So the
failure is the interaction of a fast teacher and a slow student, not a poor optimiser. Over B40m, B40m-2 and B40m-3: 11 predictions
(M1, both halves of M2, M3, M4, D0 to D3, C1, C2), 8 held, 2 failed by their letter (M2 second half, M3: the same-b1 reference for
b1 .95 did not train), 1 uninformative (M4). [Count corrected 18:50 UTC; first written as 12 and 9.]
Limits: one small CNN on 12,800 CIFAR-10 images, 14 epochs, one seed for most cells, CPU. B40 (GPU, ResNet-18, the paper's sweep
setting) is registered and waits for quota.

## Derived margin APPLIED (user: "Apply derived margin", 2026-12-20 ~18:50 UTC)
Paper main_v85 and supplement_v33 now use the required ratio X of Lemma 1 (Appendix A.5); the repo checker uses momentum_bound with the closed-form limit R (README updated). Backups: paper/*_pre_margin.*, checker_pre_margin.py in scratch.
- B39 S1 wording (user, 2026-12-20 ~19:00 UTC): the student is faster than the teacher in all three ResNet-18 runs (1.6 to 5.7 times), so S1 held in direction and failed only in size (pass mark ten times). The supplement now says so. Future pre-registrations state a direction test and a size test separately, each scored on its own.
- Reviewer r15 (main paper only, 2026-12-20 ~19:10 UTC): 5 borderline, confidence 4, clarity 8. Fixes applied (user: "make all the fixes"): Lemma 1 stated in the main text; gains framed against the alternatives (abstract and Section 6.1); absolute cut-off scores added (Eq. 1 0.87, X 0.89); appendix pointer and numbers for the 24x run (standard rule diverged at epoch 5, 28.3%; ours 942 prototypes, 84.3%); "healthy" defined at first use. Paper main_v86 (7 pages, abstract 200 words), supplement_v35.
- Reviewer r16 (main paper only, ~19:30 UTC): 6 weak accept, confidence 4, clarity 7. Wording fixes applied (user: "yes fix them"): abstract gives 96% for Eq. (1) and 2.1 points; Lemma 1 now states R in closed form; X values labelled exact and the broken approximate formula replaced by its orders (1-beta from discrete updates, (1-beta)^2/(1-b1)^2 from momentum); Table 1 bolds the 0-of-10 tie of fixed .5; partial collapse defined consistently; four short trims to keep 7 pages. Paper main_v87.

## B38 RESULTS (dino-b38, Kaggle 2xT4, complete by 01:50 UTC Dec 21; 11/11 runs; log kaggle_b38_stdout.txt)
ResNet-18 / CIFAR-10, DINO recipe, REAL batches 256 (1x), 4,096 (16x), 8,192 (32x), lr x sqrt(batch/256). kNN (linear), final prototypes:
  1x reference: .814 (.852), 1,029 prototypes. Healthy cut-off 0.4 x 1,029 = 411.6.
  16x standard: s0 collapsed from epoch 1 (1 prototype, top 1.0) and diverged at epoch 16, .313; s1 collapsed, never recovered (25, near uniform), .316.
  16x ours: s0 .671 (.735), 273 prototypes; s1 .661 (.731), 137. Max top share in epochs 1-3: .41 and .48.
  16x standard at base lr: collapsed at epoch 1 (top 1.0), recovered slowly to 155 prototypes, .544 (.653).
  32x standard: both seeds collapsed from epoch 1 and diverged at epoch 13, .253 and .364 (measured at divergence).
  32x ours: s0 .330, s1 .338. Both stay at the uniform state for the whole run (Hind 1.00 from epoch 5 to 100, 15 and 10 prototypes;
       s0 touched top .90 at epoch 2). rho_end of the head .52 and .51, so tau_t = .07 after warm-up is above rho tau_s: Theorem 1 says
       the run cannot leave the uniform state, and it does not.
  32x standard at base lr: collapsed at epoch 1, ended near uniform (36 prototypes), .347 (.425), no divergence.
Scores:
- L1 (32x standard collapses at the start and does not end healthy, or diverges, both seeds): HOLDS (both diverged at epoch 13).
- L2 (16x standard collapses at the start, both seeds): HOLDS (top 1.0 in epoch 1). Final states: one diverged, one stuck near uniform.
- L3 (ours never reaches top >= .9 and ends healthy, all four runs): FAILS. Direction: ours avoids the standard rule's dominant collapse
  at 16x (top <= .48) and in one 32x seed (top <= .81). Size: no run ends healthy against the 1x reference (273 and 137 at 16x, 15 and
  10 at 32x, cut-off 412), and the 32x runs end in UNIFORM collapse.
- L4 (ours >= standard kNN at each k and seed): 3 of 4. 16x: .671 vs .313 and .661 vs .316 (+36, +35). 32x: .330 vs .253 (+8) and
  .338 vs .364 (-3; that standard run diverged at epoch 13 and was evaluated there).
- L5 (standard at base lr still collapses at the start at both k): HOLDS (top 1.0 in epoch 1 at 16x and 32x). Consistent with the
  derived margin, which predicts collapse at 16x for every student gain in [0.13, 18]; the base lr divides the gain by 4.
Reading.
- 16x with a real batch of 4,096 confirms the paper's main claim in direction and in size against the standard rule (+35 points kNN, two
  seeds), and the standard rule fails at both learning rates. But ours does not reach the base-batch reference (.66-.67 vs .81).
- 32x with a real batch of 8,192 on 50,000 images gives only 6 optimiser steps per epoch, 600 in total (19,500 at batch 256). Our rule
  avoids dominant collapse but never leaves the uniform state; the measured rho says the warmed-up teacher temperature is then above
  Theorem 1's threshold. No method trained well at 8,192 (we did not run SK or fixed centres there). So at this batch the binding
  constraint is the temperature condition and the step count, not the centring loop, and the paper's emulated 32x rows (base batch 64,
  2,400 steps) do not carry over to a real batch of 8,192 on CIFAR-10.
- For the paper: Table 1's batch rows are emulated (stated in Setup). B38 should be reported, including the 32x failure.
- B38 ADDED to the paper (user: "yes add B38 to both", 2026-12-21 ~07:00 UTC): main text Section 6.1 (two sentences: +35 points over the standard rule at a real 4,096 batch, 14 below the base batch; uniform at 8,192 with 600 steps, as Theorem 1 predicts from rho), supplement paragraph "Real large batches", record-table row and the L3 and L4 misses. "Keeps it healthy at no cost" in the Discussion changed to "prevents that collapse at no extra cost". Paper main_v88, supplement_v36.
- Reviewer r17 (main paper only, 2026-12-21 ~07:30 UTC): 6 weak accept leaning borderline, confidence 4. Fixes (user: "make all the fixes" plus the analyses that need no new runs): batches stated as real up to 8,192; X written X(beta, b1, r) with its one-dimensional search; the 8,192 failure explained through the features rho; rho named the excitation ratio in Fig. 1; Fig. 3 redrawn (X in colour, legend with x* and X); seed-noise caveat in 6.1. New analyses from existing logs: (a) x-blind label (per-setting Otsu split of log prototypes, analysis/xblind_label.py): Eq. 1 0.885, X 0.905, best no-training rule 0.845; (b) partial runs begin dominant (median top share 0.93 at epoch 1 vs 0.28 healthy; 38/60 runs below x* reach top 0.9 within 5 epochs vs 14/88 above); (c) seed spread of Table 1 (ours 0.2-3.5 points, standard up to 11). Main text 6.1/6.2 and supplement Appendix E updated; Discussion condensed to keep 7 pages. Paper main_v89, supplement_v37.
- Reviewer r18 (main paper only, 2026-12-21 ~08:30 UTC): 5 borderline, confidence 4 (r16 and r17 gave 6 on nearly the same text). Fixes (user: "make all the fixes"): base-batch accuracies in the Table 1 caption (81.8 CIFAR-10, 8.6 ViT-B, 4.8 IN-1k; other rows have none); "38 of the 60 runs below x*" reworded; introduction qualifies the 16x collapse ("on most backbones, sometimes only for a few epochs"); supplement notes the finite-sample bias of rho (simulated: <0.02 for rho >= 0.8, 0.03-0.07 at 0.5, 0.2-0.3 at independence); Fig. 3 y-label unclipped; internal-file comments stripped from the .tex sources; Scope states the base batches (64, 256) are below DINO s 1,024. Results roadmap sentence and a few phrases trimmed for 7 pages. Paper main_v90, supplement_v38.

## B41: student gain at the START of training (Kaggle 2xT4). REGISTERED 2026-12-21 ~08:38 UTC, before launch (launched 08:41 UTC) (user: "launch the gain measurement now").
Script kaggle_dino_b41.py (md5 b33fc464), built from kaggle_dino_b39.py with three changes: the centre kick comes at epoch 2.4 (step 468 on
CIFAR-10, 60 steps after the 2-epoch lr warm-up ends, so at the peak learning rate) with 60 pre-kick steps and 300 after; the kick step is
rounded to an integer; runs stop after 4 epochs (stop_ep) while the lr schedule is that of a 20-epoch (ResNet) or 30-epoch (ViT-S) run, so the
lr at the kick is ~99% of the peak. Runs (x = 2.5, tau_t .04): ResNet-18 CIFAR-10 AdamW at beta .99, .996 and .938 (= .996^16), LAMB at .996;
ViT-S/12 ImageNet-100 AdamW at .996. Budget 1.3 h (4.2 GPU-hours of quota left this week).
Analysis as B39 (first-order fit of du on r(v-c) - u over the first 50 and 100 post-kick steps; momentum-model fit with b1 = .9 and free,
theory/kick_mom_fit.py adapted to pre = 60). Predictions, with direction and size scored separately (user, 2026-12-21):
- G1 (direction): the first-order gain exceeds 1-beta in all four ResNet-18 runs.
- G2 (size, fast-student regime): the first-order gain is at least 10 (1-beta) in the three slow-teacher runs (beta .99 and .996 with AdamW,
  .996 with LAMB).
- G3 (fast teacher): at beta .938 the gain is above 1-beta but below 10 (1-beta) = 0.62, i.e. the 16x teacher is NOT in the fast-student
  regime, which is why the discrete, momentum-corrected ratio X matters there.
- G4 (momentum model): the b1 = .9 gain of the AdamW ResNet-18 runs lies in [0.13, 0.55], a factor two around the 0.27 that reproduces the
  fast-teacher crossings (B39 late-training value 0.039 scaled by 1/0.0955 = 0.41 is inside).
- G5 (larger than late): each ResNet-18 gain (both fits) is larger than the B39 value of the same run type.
ViT-S: reported, not predicted (its late-training kick was uninformative).
- Small fixes after r19 (user: "Apply small fixes", 2026-12-21 ~09:00 UTC): Table 1 caption now says the standard rule, no scaling and ours start from m = 0.9 (the fixed-m columns did not); Fig. 1 and Fig. 3 captions say which grey band is which (extra margin X in 1(c), the checker NEAR band just above X in Fig. 3). The bias-free-head point was already in Section 3 ("DINO itself normalises its prototypes and uses no bias ... we assume zero-mean features"), so no change. Paper main_v91. User: no more reviewer rounds.

## B41 RESULTS (dino-b41, Kaggle 2xT4, ~08:45 to ~10:15 UTC Dec 21; 5/5 runs; log kaggle_b41_stdout.txt)
Kick at step 468 (epoch 2.4, lr ~99% of peak). First-order gain g_s over the first 50 / 100 post-kick steps, as a multiple of 1-beta:
  ResNet-18 beta .99 AdamW: 0.163 / 0.121 = 16.3 / 12.1 x (1-beta)       (B39 late: 0.020 / 0.016)
  ResNet-18 beta .996 AdamW: 0.211 / 0.214 = 53 / 53 x                    (B39 late: 0.019 / 0.023)
  ResNet-18 beta .996 LAMB: 0.044 / 0.049 = 11.0 / 12.3 x                 (B39 late: 0.015 / 0.014)
  ResNet-18 beta .938 AdamW (16x teacher): 0.082 / 0.079 = 1.3 / 1.3 x
  ViT-S beta .996: uninformative again (no response for ~60 steps, then a large one; first-order gains negative or ~0).
Momentum-model fits (b1 .9 / b1 free): beta .99: kappa 0.74 (R2 .91) / b1 .80, kappa .41; beta .996: 1.28 (R2 .95) / b1 .88, 1.10, and the
b1 .9 model fits far better than first order (RSS ratio 0.26); beta .938: 0.13 (R2 .62) / b1 .50, 0.083; LAMB: 0.046 / b1 .85.
Scores (direction and size separately):
- G1 (direction, gain > 1-beta in all four ResNet runs): HOLDS 4/4 (at beta .938 only 1.3x).
- G2 (size, >= 10 (1-beta) in the three slow-teacher runs): HOLDS 3/3 in both windows (12-16x, 53x, 11-12x).
- G3 (beta .938 above 1-beta but below 10 (1-beta)): HOLDS (1.3x).
- G4 (b1 .9 gain of the AdamW ResNet runs in [0.13, 0.55]): FAILS, 1 of 3 (0.13 at beta .938 on the edge; 0.74 and 1.28 at the slow teachers).
  The gain is not one number: it is much larger with a slow teacher than with the 16x teacher at the same x.
- G5 (each gain larger than B39's late value, both fits): HOLDS 3/3 comparable runs (6-11x larger).
Reading.
- The fast-student assumption of Theorem 2 HOLDS at the start of training for slow teachers (11 to 53 times 1-beta), the regime where
  Eq. (1) is used and scores 129/132. B39's small late values reflect the lr schedule (10% of peak).
- With the 16x teacher the student is only 1.3 times faster, so Theorem 2's continuous-time necessity does not apply there (Delta = 1.42 at
  g_s .08, x 2.5). This is exactly the case where the paper uses the worst case X instead of any measured gain. At the measured momentum-model
  gain 0.13 the critical x/x* is 1.09 (standard rule at 16x: 1.07, so just unstable); with b1 free (0.5, 0.083) it is 0.75. So the measured
  gain does not by itself predict the 16x collapse; the worst-case X (1.26) does, without a measured gain. The gains were measured in a
  healthy run at x/x* 1.67, whose state differs from a collapsing run's.
- B41 ADDED to the paper (user: "Add B41 to paper", 2026-12-21 ~15:00 UTC): Section 4 now says the student is 11-53 times faster than a slow teacher just after warm-up but only 1.3 times faster than the 16x teacher, so fast teachers need Lemma 1; supplement paragraph "The student s gain at the start of training" (G4 miss included), record-table rows for B39 and B41 and their misses listed; run count 420. Paper main_v92, supplement_v39.
- Justifications for the two most common objections (user, 2026-12-21 ~16:00 UTC), no new runs. (1) Base batch: Setup now says scaling DINO s own base of 1,024 to 16k gives the same momenta (beta .938, m .9) and the same x = 1.07 x*, and batch size and gradient noise reach the loop only through the student gain, which X covers for every value; the supplement adds that a real 16k batch may still change the learning around the loop, which is untested. (2) Bias-free head: Section 3 says the shared logit is W mu, its rate scales with ||mu||^2 (harmless, Theorem 2 holds for every gain) and it couples to the sample part through the covariance along mu, which is neglected; the supplement derives the coupling term -alpha P (W S_delta/tau_s - Wbar C_delta/tau_t) mu, and cites the B41 kick fits (uncoupled common-part model R2 .93/.96/.93 with slow teachers, .72 with the 16x teacher). Trims to keep 7 pages: Theorem 3 aftermath sentence (in the appendix), DINOv2 sentence, Related Work controller clause, rho-estimation sentence, a Fig. 1 caption clause, the 22/23 clause in contribution 3 (still in 6.2), five paragraph endings. Paper main_v93, supplement_v40.
- Rebuttal round (simulated author response to r18, r19, r20, 2026-12-21 ~16:30 UTC): all three kept 5 (confidence 4), both objections "partly resolved"; r20 correctly noted the rebuttal overstated what X guarantees (stability only above X; between x* and X the outcome depends on the gain). Wording corrections (user): Setup now says the gain decides the outcome between x* and X where the 16x standard rule sits, so a real 16k run remains untested; Scope restores the base-batch caveat; Section 4 zero-mean sentence refers to the assumption; 6.1 states the unscaled-lr collapse at 4,096; five trims. Paper main_v94.

## B42: size of the neglected coupling for a bias-free head (Kaggle 2xT4). REGISTERED 2026-12-21 ~15:55 UTC, before launch at 15:58 UTC (user: "launch the coupling measurement now").
Script kaggle_dino_b42.py (md5 738636e8), built from kaggle_dino_b41.py: no kick; a forward-pass statistic at init and after epochs 1-3
(stop after 3; constant schedule of a 20-epoch run, batch 256, AdamW). With the student's normalised bottleneck features phi = mu + delta
and normalised prototypes W, the last-layer update of the shared logit u = W mu is proportional to ||mu||^2 E[p-q] (kept) plus
E[(p-q)(delta . mu)] (neglected coupling). Both are evaluated for the change in the teacher's targets caused by a push of the centre
(+-0.4 tau_t on a zero-mean +-1 pattern over the 256 most-used prototypes) on 2,048 training images. R = ||coupling|| / ||kept||,
Rd = the same ratio along the push. Smoke-tested on CPU with stand-in models.
Runs (tau_t .04): ResNet-18 CIFAR-10 at beta .996 x 2.5, beta .938 x 2.5, beta .938 x 1.61 (the 16x standard rule's ratio, x/x* 1.07);
MobileNetV3 PathMNIST and MLP-Mixer EuroSAT at .996 x 2.5; ViT-S/12 ImageNet-100 at .996 x 2.5. Budget 1.2 h (~3 GPU-hours left this week).
Predictions (direction and size scored separately):
- C1 (size): R < 0.3 at every checkpoint of the slow-teacher ResNet-18 run (the kick fit left 4-7% of variance unexplained there).
- C2 (direction): at epochs 1-3, R in the beta .938 x 2.5 run exceeds R in the beta .996 run (the kick fit was 72% vs 93-96%).
- C3 (direction): R rises from init to epoch 3 in every run, as the features spread and ||mu||^2 falls.
- Reported, not predicted: R for MobileNetV3, Mixer and ViT-S, and for the collapsing x/x* 1.07 run.

## B42 RESULTS (dino-b42, Kaggle 2xT4, 15:58 to ~16:50 UTC Dec 21; 6/6 runs, 24 checkpoints; log kaggle_b42_stdout.txt)
R = ||neglected coupling|| / ||kept term|| for the response to a push of the centre (Rd: along the push), at init and after epochs 1, 2, 3:
  ResNet-18 beta .996 x2.5:   R .0015 .011 .145 .023     Rd .000 .000 -.042 -.002
  ResNet-18 beta .938 x2.5:   R .0015 .053 .101 .058     Rd .000 -.009 .003 .044
  ResNet-18 beta .938 x1.61:  R .0015 .040 .025 .069     Rd .000 -.003 .010 .027   (the collapsing 16x standard-rule ratio)
  MobileNetV3 PathMNIST:      R .026 .017 .179 .178      Rd .017 -.004 -.084 -.029
  MLP-Mixer EuroSAT:          R .107 .058 .026 .020      Rd .040 .007 .028 .002
  ViT-S ImageNet-100:         R .041 .018 .092 .086      Rd .006 -.005 .000 .007
Over all 24 checkpoints: R at most 0.18 (median 0.04); along the push |Rd| at most 0.084.
- C1 (size, R < 0.3 at every checkpoint of the slow-teacher ResNet run): HOLDS (max 0.145). It also holds in all six runs.
- C2 (direction, R larger with the 16x teacher at epochs 1-3): FAILS, 2 of 3 (ep1 .053 vs .011, ep3 .058 vs .023; ep2 .101 vs .145).
  The coupling is not systematically larger with the fast teacher, so it does not explain the weaker kick fit (72%) there.
- C3 (direction, R rises from init to epoch 3 in every run): FAILS, 5 of 6 (MLP-Mixer falls from .107 to .020).
Reading: in every backbone and data set tested, the neglected coupling is at most a fifth of the kept term in size and under a tenth
along the pushed direction, in the first epochs where the analysis applies. This bounds the term reviewers asked about empirically
(not analytically). The weaker kick fit with the 16x teacher has another cause, probably the student's low gain there (1.3x).
- B42 ADDED to the paper (user: "Add B42 to paper", 2026-12-21 ~17:05 UTC): Section 3 now says the coupling, measured early in training on six backbones and datasets, stays below a fifth of the kept term and below a tenth along a push of the centre; Appendix A adds the measurement, Table (coupling ratios) and the failed direction predictions; record-table row B42 and the misses listed; run count 426. Paper main_v95, supplement_v41.
- CHECKPOINT 2026-12-21 ~17:45 UTC (user: "lets checkpoint this version"): paper main_v96 (reviewer r23: 6 weak accept, confidence 4) and supplement_v42, after adding the Malladi et al. (NeurIPS 2022) citation for the sqrt(k) learning-rate rule (bib entry written from memory, to be checked) and calling X "the required ratio" in the Fig. 1 caption. Self-contained bundle paper/checkpoint_2026-12-21.zip (tex, bib, style, figures, PDFs), rebuilt from scratch with 0 errors. Remaining user items: the red TODOs (code release; Use of AI), anonymity check, references added from memory (MaxViT, Food-101, MoCo v3, Malladi et al.). Planned: the cheaper seed set after the Dec 26 quota reset; B35b still queued.
- 2026-12-21 18:09 UTC: dino-in1k-b35b reports CANCEL_ACKNOWLEDGED (it never left the queue, ~49.5 h after submission). Not cancelled from this session (the connection cannot cancel). The scheduled queue check was removed. The three empty ImageNet-1k cells of Table 1 stay empty.
- B35 RELAUNCHED (user: "relaunch the tpu job", 2026-12-21 ~18:15 UTC) as dino-in1k-b35c: the identical script kaggle_in1k_b35.py (md5 3972422c) and its pre-registered predictions, TPU v5e-8 (TPU quota 1.7 of 20 h used).
- 2026-12-22 16:52 UTC: dino-in1k-b35c is RUNNING on the TPU v5e-8 (left the queue between 14:45 and 16:52 UTC, about 20-22 h after the relaunch). Budget 8.5 h, so it ends by about 01:30 UTC Dec 23; the log is only readable at the end.
- CORRECTION (2026-12-22 ~17:00 UTC): dino-in1k-b35b did NOT stay queued until it was cancelled. Its log (kaggle_b35b_stdout.txt) shows it started on the TPU at about 15:44 UTC Dec 21, passed the TorchTPU check (8 devices), and was preparing ImageNet-1k (641,000 of 1,281,167 training images after 72 min) when the log ends, about 4,925 s in, near 17:07 UTC. It was cancelled then (status CANCEL_ACKNOWLEDGED by 18:09). Not from this session; the cause is not recorded in the log. The ~1.3 h jump in TPU quota use matches this run. The queue checks at 14:50 and 18:09 missed the running period. Data preparation alone would have taken about 2.5 h, which also applies to b35c.
- 2026-12-22 18:08 UTC: dino-in1k-b35c reports CANCEL_ACKNOWLEDGED. Its log (kaggle_b35c_stdout.txt): started about 15:49 UTC, TorchTPU check passed (8 devices), ImageNet-1k fully prepared in 5,355 s with 0 bad images, the eight pinned runs launched at 5,365 s, then the log ends. No error or traceback. Not cancelled from this session. Both b35b (log ends ~4,925 s, still preparing data) and b35c (ends ~5,365 s, runs just launched) were cancelled about 80-90 min after starting; cause not recorded.
- B35 RELAUNCHED again (user: "relaunch the tpu job", 2026-12-22 ~18:15 UTC) as dino-in1k-b35d, identical script (md5 3972422c) and predictions.
- 2026-12-23 18:14 UTC: dino-in1k-b35d is RUNNING on the TPU v5e-8 (left the queue between 16:22 and 18:14 UTC, about 22-24 h after the relaunch). Budget 8.5 h. b35b and b35c were both cancelled about 80-90 min after starting, so this run is checked every 45 min.
- 2026-12-23 19:46 UTC: dino-in1k-b35d reports CANCEL_ACKNOWLEDGED (third in a row). Its log (kaggle_b35d_stdout.txt): started about
  18:12:45 UTC, TorchTPU check passed at 44 s (8 devices), pin test done at 108 s, then ImageNet-1k preparation; last line at 4,928 s
  (833,000 of 1,281,167 train images, 0 bad), about 19:35 UTC. No error or traceback. Not cancelled from this session.
  PATTERN over every Kaggle TPU session of this project that ran past an hour (B18d, b35b, b35c, b35d): all four were cancelled
  80-100 min after starting, with no error, while the TPUs sat unused during ImageNet-1k preparation on the CPUs. Last log line:
  b35b 4,925 s, b35d 4,928 s, b35c 5,365 s. b35c started 545 s late (its check passed at 589 s instead of 41-44 s) and lived 440 s
  longer, so the cut is NOT a fixed time from session start. Measured from the last TPU use (end of the pin test: 105 s, 108 s, 665 s)
  the cut falls 4,820-5,120 s later in b35b and b35d and more than 4,700 s later in b35c (which died just after launching its workers,
  before any of them reached a training step). INFERENCE, not confirmed by any Kaggle message: Kaggle cancels a TPU session whose
  accelerator has been idle for about 80-85 min. No Kaggle TPU session here has ever reached a training step on ImageNet-1k.
  Candidate fixes (not applied, need the user's go-ahead): (B) prepare ImageNet-1k once in a CPU-only Kaggle session (no queue, no
  accelerator quota; arrays are 16.3 GB, under the 20 GB output limit) and attach its output to the TPU session, so training starts
  within minutes; (A) a keep-alive that runs small matmuls on all 8 chips until the workers launch. B also returns ~90 min of the
  8.5 h budget to training.
- B35e REGISTERED 2026-12-23 ~19:55 UTC (user: "Relaunch with fix"). Same eight runs and the same predictions as B35; worker, pin
  test, probe and configs byte-identical to kaggle_in1k_b35.py (checked). Launcher changes only, in kaggle_in1k_b35e.py:
  (1) prep.py first looks under /kaggle/input for in1k_{train,test}_{x,y}.npy with the full shapes and copies them to the local data
  directory (test_y last, as the completion marker); if none is attached or the copy fails it prepares the data itself as before;
  (2) if the data is still not ready 10 min after the pin test, keep.py (pin.py's device code and matmul loop, 0.5 s on / 0.5 s off)
  runs on every chip and is stopped through a stop file before the workers launch.
  The arrays come from a new CPU-only kernel, dino-in1k-prep64 (kaggle_in1k_prep64.py): the very same PREP_SRC (64 px, short side
  resized, centre crop, shuffled with seed 0), NPROC 32, output in /kaggle/working (16.4 GB) plus in1k_meta.json. No accelerator
  quota, no TPU queue. Local CPU rehearsal with fake data: prep kernel passed; launcher rehearsal result below.
  What this tests besides B35 itself: the inference that Kaggle cancels TPU sessions after ~80-85 min of idle accelerator. If B35e
  is again cancelled 80-90 min in although its TPUs are training by then, the inference is wrong.
  Local CPU rehearsals of kaggle_in1k_b35e.py (LOCAL_TEST, fake data, 2 workers): (a) attached arrays found, checked and copied, runs
  launched; (b) with the copy delayed 170 s and KEEP_AFTER_S 5: keep-alive started on both workers 5 s after the pin test, stopped
  with rc 0 through the stop file, then the workers launched and started. The TPU device path of keep.py is pin.py's and cannot be
  rehearsed here.
- 2026-12-23 19:57 UTC: dino-in1k-prep64 LAUNCHED (CPU-only kernel 154458053, kaggle_in1k_prep64.py as pushed), RUNNING by 20:00.
  kaggle_in1k_b35e.py (final md5 below) is launched on the TPU only after this kernel completes and its output is verified.
  md5: kaggle_in1k_b35e.py b286a836; kaggle_in1k_prep64.py fd0b4497 (the version pushed to Kaggle).
- 2026-12-23 21:20 UTC: dino-in1k-prep64 COMPLETE (log kaggle_prep64_stdout.txt). 4 CPUs, 32 processes: train (1281167, 3, 64, 64),
  val (50000, 3, 64, 64), bad 0/0, 1,622 s (the same code took 4,700-5,400 s on the 224-CPU TPU machine). Output: in1k_train_x.npy
  15.74 GB, in1k_test_x.npy 0.61 GB, labels (train per-class counts 732-1300, val 50 each), in1k_meta.json with rc 0.
- 2026-12-23 21:21 UTC: B35e LAUNCHED as dino-in1k-b35e (kernel 154471051, kaggle_in1k_b35e.py md5 b286a836, TPU v5e-8), with
  dino-in1k-prep64 attached (kernel_data_sources confirmed from the notebook's metadata). Queued.
- 2026-12-25 05:38 UTC: dino-in1k-b35e is RUNNING on the TPU v5e-8 (left the queue between 03:37 and 05:38 UTC, 30-32 h after launch). Budget 8.5 h, so it ends by about 14:10 UTC at the latest. Checked every 45 min; the test of the idle-TPU inference is whether it is still running 90 min after its start.
- 2026-12-25 06:33 UTC: dino-in1k-b35e COMPLETE with NO RESULTS (log kaggle_b35_stdout.txt, 9,115 s). Started about 03:58 UTC; TorchTPU
  check passed (8 devices); pin chosen at 107 s. prep.log stayed EMPTY for the whole session ("prep progress: -" every 300 s), so
  the attached arrays were never found or copied; the launcher's 2.5 h preparation limit fired ("prep TIMEOUT") and the session
  ended itself with "ImageNet-1k preparation failed". No worker ran. B35's predictions are not scored.
  CAUSE (mine): B35e's prep.py searched for the attached arrays with a RECURSIVE glob over /kaggle/input. That walks the whole
  ImageNet competition tree (about 2 million entries; on the TPU machine even listing the train folders takes 298 s against 60 s on
  the CPU kernel) and did not return in 2.5 h. Nothing is printed before the glob returns, which matches the empty prep.log. The
  local rehearsal used a tiny directory and could not show this. Not verified by a stack trace.
  WHAT THE RUN DID SHOW: the keep-alive started on all 8 chips 600 s after the pin test and ran 8,400 s (rc 0 on all 8, ~2.2M
  matmuls each); the session lived 152 min and ended by itself. b35b, b35c and b35d, with idle TPUs, were each cancelled 80-90 min
  in. This supports the idle-accelerator inference (one run, so not proof).
- B35f REGISTERED 2026-12-25 ~06:50 UTC: kaggle_in1k_b35f.py = B35e with the search made shallow and non-recursive (the arrays'
  file name at depths 0-4 under /kaggle/input), a printed search result, and a `find -maxdepth 4` of /kaggle/input in the launcher
  log. Worker, configs, keep-alive and predictions unchanged. Before any TPU launch, the attached-data path is run on a CPU-only
  kernel (dino-in1k-attachtest, kaggle_in1k_attachtest.py: same PREP_SRC, competition data and dino-in1k-prep64 attached).
- 2026-12-25 06:40 UTC: dino-in1k-attachtest COMPLETE (CPU-only, log kaggle_attachtest_stdout.txt): the arrays are mounted at
  /kaggle/input/notebooks/<user>/dino-in1k-prep64/; the shallow search found them in 0.0 s with the competition data attached;
  16.4 GB copied to local disk in 94 s; shapes and the first-2,000-image means (114.0986 train, 114.0012 val) equal in1k_meta.json.
- 2026-12-25 06:40 UTC: B35f LAUNCHED as dino-in1k-b35f (kernel 154837900, kaggle_in1k_b35f.py md5 b57fead7, TPU v5e-8) with
  dino-in1k-prep64 attached (confirmed in the notebook's metadata). Queued. TPU quota: 8.5 of 20 h used this week (B35e took 2.5 h),
  reset Dec 26 00:00 UTC. Relaunched under the user's "Relaunch with fix" of Dec 23, since B35e never exercised the fix.
- 2026-12-26 07:29 UTC (user: "Launch seed batches"): B37a LAUNCHED as dino-b37a (kernel 155117959, kaggle_dino_b37a.py md5 dbbe9115)
  and B37b as dino-b37b (kernel 155117990, md5 475220a1), both as registered on Dec 20 (seed 1 of the B33 alternatives for the five
  further families; budget 9 h each; predictions T1-T3 of B33 unchanged). Kaggle refused B40 ("Maximum batch GPU session count of 2
  reached"); it is launched when one of the two finishes. GPU quota at launch: 0 of 45 h. The TPU job dino-in1k-b35f is still queued.
- 2026-12-26 09:33 UTC: dino-b37a and dino-b37b are both RUNNING, side by side (each left the queue between 09:02 and 09:33 UTC, 1.5-2 h after submission; the queued TPU job did not hold a slot this time). Budget 9 h each, so both end by about 18:30 UTC.
## B37a RESULTS (dino-b37a, ~09:15 to ~15:30 UTC Dec 26; log kaggle_b37a_stdout.txt): 8 of 10 runs finished, 2 FAILED
FAILED, both with CUDA out of memory in the evaluation after epoch 2 (the 2,048-image teacher pass of head_stats; 6-7 GiB reserved
but unallocated, i.e. fragmentation after earlier runs in the same process, as ConvNeXt fixed .8 in B33k): ConvNeXt fixed .5 s1
(6th run on its GPU) and MaxViT SK s1 (2nd run on its GPU). Rerun registered as B37r (kaggle_dino_b37r.py, md5 3d983cbe: the same
two configs, each alone and first on its GPU, budget 4 h; otherwise byte-identical to B37a), to launch when a session slot is free.
Seed 1, kNN % (final prototypes, max top share in any epoch; label: top < .9, Hind <= .8, prototypes >= .4 x ours seed 1 of B34:
157, 130, 300, 378, 398):
| family      | SK s1                         | fixed .5 s1              | ours s1 | SK 2-seed mean | fixed .5 2-seed mean | ours 2-seed mean |
|-------------|-------------------------------|--------------------------|---------|----------------|----------------------|------------------|
| MobileNetV3 | 77.5 (794, .19, H)            | 78.5 (407, .42, H)       | 78.9    | 75.4           | 78.1                 | 77.2             |
| Mixer       | 75.0 (334, .33, U: Hind .81)  | 83.4 (292, .43, H)       | 84.6    | 75.3           | 81.8                 | 83.1             |
| ConvNeXt    | 49.5 (1334, .04, H)           | FAILED (rerun B37r)      | 50.3    | 48.8           | pending              | 50.2             |
| Swin        | 6.6 (1491, .03, H)            | 6.4 (944, .11, H)        | 6.2     | 6.5            | 6.45                 | 6.3              |
| MaxViT      | FAILED (rerun B37r)           | 5.9 (725, .35, H)        | 7.3     | pending        | 6.2                  | 6.1              |
- T1 (never reach top .9 and end healthy): HELD for 7 of the 8 finished runs. MISSED for Mixer SK (Hind .81 > .8, near uniform),
  the same miss as in seed 0 (Hind .815). No run exceeded a top share of .43.
- T3 (no alternative beats ours by more than 1 kNN point), seed 1 against ours seed 1: HELD for all 8 finished runs (largest
  margin +0.4, Swin SK). On two-seed means against ours' two-seed mean: HELD for all 8 finished cells (largest +0.9, MobileNetV3
  fixed .5). In seed 0, T3 was missed on four of five families. CAUTION: the two pending cells (ConvNeXt fixed .5, MaxViT SK) are
  two of the cells that beat ours by more than a point in seed 0 (+1.8, +2.5), so the two-seed verdict on T3 is not complete.
- 2026-12-26 15:37 UTC: B40 LAUNCHED as a new version of the existing notebook dino-b40 (kernel 155118017, kaggle_dino_b40.py md5
  dd591aad; the first attempt at 07:29 had created the notebook without a run). Queued.
## B37b RESULTS (dino-b37b, ~09:15 to ~16:45 UTC Dec 26; log kaggle_b37b_stdout.txt): 8 of 10 runs finished, 2 FAILED
FAILED with the same CUDA out-of-memory error at the same two positions as in B37a (6th run on GPU 0: ConvNeXt fixed .8 s1; 2nd
run on GPU 1: MaxViT no scaling s1), so the failure follows the position in the session, not the method. Rerun registered as B37r2
(kaggle_dino_b37r2.py, md5 595ca610: these two configs, each alone and first on its GPU, budget 4 h), to launch when a slot is free.
Seed 1, kNN % (final prototypes, max top share in any epoch, label; cut-offs 157, 130, 300, 378, 398):
| family      | no scaling s1                 | fixed .8 s1              | ours s1 | no scaling 2-seed | fixed .8 2-seed | ours 2-seed |
|-------------|-------------------------------|--------------------------|---------|-------------------|-----------------|-------------|
| MobileNetV3 | 64.2 (34, .32, P: Hind .79)   | 76.6 (274, .58, H)       | 78.9    | 63.4              | 74.2            | 77.2        |
| Mixer       | 76.4 (62, .42, U: Hind .85)   | 72.4 (140, .52, H)       | 84.6    | 75.8              | 78.8            | 83.1        |
| ConvNeXt    | 39.7 (274, .15, U: Hind .85)  | FAILED (rerun B37r2)     | 50.3    | 39.5              | pending         | 50.2        |
| Swin        | 4.1 (292, .17, U: Hind .83)   | 6.2 (937, .18, H)        | 6.2     | 4.1               | 6.2             | 6.3         |
| MaxViT      | FAILED (rerun B37r2)          | 5.0 (479, .26, H)        | 7.3     | pending           | 4.85            | 6.1         |
- T1 (fixed .8 never reaches top .9 and ends healthy): HELD for all 4 finished runs (largest top share .58).
- T2 (reported, not predicted): no scaling is not healthy on all 4 finished families (3 near uniform, MobileNetV3 with 34 prototypes).
- T3: HELD for all 8 finished runs against ours seed 1, and for all 8 finished cells on two-seed means. Mixer fixed .8, the best
  cell of its row in seed 0 (85.2), scored 72.4 in seed 1: a 12.8-point spread between seeds, two-seed mean 78.8 against ours 83.1.
- 2026-12-26 16:56 UTC: B37r LAUNCHED as dino-b37r (kernel 155238279, md5 3d983cbe). B40 still queued since 15:37.
- 2026-12-26 17:00 UTC: dino-in1k-b35f is RUNNING on the TPU v5e-8 (left the queue between 14:59 and 17:00 UTC, 32-34 h after launch). Budget 8.5 h, so it ends by about 01:30 UTC Dec 27 at the latest. This is the first run with the attached data and the shallow search.
- 2026-12-26 18:37 UTC: dino-in1k-b35f still RUNNING, at least 97 min after its start (it started before 17:00). b35b, b35c and b35d were cancelled 80-90 min in; this run, whose TPUs should be training since the first minutes, has passed that mark. What it is doing is not visible until it ends.
## B35 RESULTS (as B35f, dino-in1k-b35f, TPU v5e-8, ~16:05 to ~19:33 UTC Dec 26; log kaggle_b35_stdout.txt, copy kaggle_b35f_stdout.txt)
First Kaggle TPU session of this project to finish its runs. TorchTPU check passed (8 devices); the attached arrays were found in
0.1 s and copied in 77 s; the eight pinned runs launched 264 s after the session start and all ended with rc 0 ("SESSION END ok",
12,452 s = 3.46 h). No keep-alive was needed. Epoch time: ViT-B about 2,240 s, ViT-S about 1,000 s per chip.
ImageNet-1k, 64 px, 5 epochs, batch 4,096 (16x) or 256 (1x), kNN % / linear % (final prototypes, max top share over epochs, Hind):
| run                    | kNN  | linear | prototypes | max top | Hind | label |
|------------------------|------|--------|------------|---------|------|-------|
| ViT-B 1x reference     | 4.74 | 11.44  | 514        | .02     | .08  | H (cut-off for ViT-B: .4 x 514 = 206) |
| ViT-B 16x ours s0      | 1.83 | 4.44   | 304        | .06     | .10  | H |
| ViT-B 16x ours s1      | 2.18 | 5.26   | 294        | .04     | .09  | H |
| ViT-B 16x standard s0  | 0.32 | 0.70   | 3          | 1.00    | .42  | D (dominant collapse; final top .57) |
| ViT-S 16x no scaling   | 1.63 | 3.36   | 654        | .11     | .23  | H (cut-off 214) |
| ViT-S 16x SK           | 1.65 | 3.88   | 1451       | .01     | .45  | H |
| ViT-S 16x fixed .8     | 2.50 | 5.72   | 264        | .05     | .09  | H |
| ViT-S 16x fixed .5     | 2.37 | 5.21   | 336        | .04     | .10  | H |
Predictions, ViT-B (B18 N1-N4):
- Ours ends H with top < .9 at every epoch, both seeds: HELD (304 and 294 prototypes against the cut-off 206; top <= .06).
- The standard rule is not cleanly healthy: HELD, and strongly (top share 1.00, 3 prototypes at the end).
- kNN ours > standard: HELD in direction (1.83 and 2.18 against 0.32). Size: +1.5 and +1.9 points, a factor of 6 to 7; no size was
  predicted.
- The 1x reference ends H: HELD.
  Not predicted, reported: ours at 16x reaches 39% and 46% of the base-batch kNN (4.74) in the same 5 epochs (16 times fewer steps).
Predictions, ViT-S alternatives (B32 H1-H3):
- No run reaches a top share of .9: HELD (largest .11, no scaling).
- SK and both fixed centres end H: HELD, 3 of 3.
- None beats ours on that row (3.0) by more than 1 point: HELD; the best, fixed .8 at 2.50, is 0.5 below ours.
  No scaling (reported): healthy, kNN 1.63.
CAUTION on comparing across machines: the row's existing cells come from GPUs (ours 3.0 and standard 1.9 from B23 on an A100,
no scaling 1.88 from B32 on an L4); these four ran on the TPU at its medium precision. The one cell run on both, no scaling, gives
1.88 (L4) and 1.63 (TPU): a 0.25-point gap, same seed. Ours' margin over fixed .8 (0.5) is twice that gap but rests on one seed.
All eight predictions held; nothing missed.
## B40 RESULTS (dino-b40, Kaggle 2xT4, ~18:50 to ~20:20 UTC Dec 26; log kaggle_b40_stdout.txt): 10 of 10 runs finished
ResNet-18, CIFAR-10, the B21 sweep recipe, AdamW with b1 = 0 or .95 (B21 used .9). Final prototypes (ratio to the x/x* = 3 run of
the same beta and b1), kNN %, largest top share in any epoch:
| beta | b1  | x/x* 3.0 (reference) | 1.15            | 1.45            | 1.6            | 2.0            |
|------|-----|----------------------|-----------------|-----------------|----------------|----------------|
| .88  | 0   | 131, 56.4, .19       | 93 (.71), 50.7  | 81 (.62), 52.5  |                |                |
| .88  | .9  | 71 (B21)             | 26 (.37)        | 26 (.37)        | 38 (.54)       | 60 (.85)       |
| .88  | .95 | 21, 50.2, .52        |                 |                 | 29 (1.38), 45.1|                |
| .938 | 0   | 141, 55.5, .14       | 97 (.69), 50.6  |                 |                |                |
| .938 | .9  | 108 (B21)            | 43 (.40)        | 84 (.78)        |                | 97 (.90)       |
| .938 | .95 | 89, 54.3, .24        |                 | 47 (.53), 46.5  |                | 48 (.54), 51.6 |
- G0 (each reference ends with at least 40 prototypes and top < .9): HELD for three of the four groups. FAILED for beta .88 with
  b1 .95 (21 prototypes), so that group is uninformative as registered. (The worst-case theory has no stable x there at all.)
- G1 (no momentum removes the margin): HELD in full. With b1 0, beta .88 is healthy at x/x* 1.45 (.62 of its reference) and at 1.15
  (.71), where b1 .9 gave .37 and .37; beta .938 at 1.15 reaches .69 of its reference (>= .6 predicted; .40 with b1 .9).
- G2 (more momentum widens it): MISSED on its main clause. With b1 .95, beta .938 at x/x* 1.45 ends at .53 of its reference, which
  is healthy by the registered rule (predicted not healthy); at 2.0 it is healthy (.54) as predicted. Direction held (the ratio
  fell from .78 with b1 .9 to .53), size did not: no crossing shows between 1.45 and 2.0. The beta .88 clause sits in the
  uninformative group.
- G3 (direction of the ratio relative to b1 .9): HELD in 5 of the 6 non-reference settings; the exception is beta .88 at 1.6 with
  b1 .95, in the group whose reference failed G0.
- Not predicted, reported: at x/x* = 3 the prototype count falls monotonically with b1 at both teacher rates (beta .88: 131, 71, 21;
  beta .938: 141, 108, 89).
Reading: on the paper's own sweep setting, removing the optimiser's momentum removes the extra margin (G1, three of three), as
Lemma 1 says. Raising it lowers prototype counts everywhere but did not produce the predicted loss of health at beta .938,
x/x* 1.45. G1 and G2 did not both fail, so the registered fall-back (keep only the measured margin) does not apply.
- 2026-12-26 20:29 UTC: B37r2 LAUNCHED as dino-b37r2 (kernel 155278864, md5 595ca610). B37r RUNNING since ~20:00.
- PAPER main_v97 / supplement_v43 (2026-12-26 ~21:30 UTC; user: "Update paper", for the ImageNet-1k results and B40; the two-seed
  means of the five further families wait for B37r and B37r2). Main paper: Table 1 gains the three ViT-S ImageNet-1k cells (fixed
  .5 2.4, fixed .8 2.5, SK 1.7) and a ViT-B/8 ImageNet-1k row (standard 0.3 D, ours 2.0, gain +1.7); the summary rows now cover 11
  rows (standard 9 of 11 not healthy; shortfalls unchanged); caption shortened, with the base-batch 4.7 for ViT-B/8 and a note that
  the ImageNet-1k rows ran partly on other accelerators; 6.1 says the standard rule stays collapsed with ViT-B on ImageNet-1k and
  counts twenty-nine runs of ours from DINO's defaults. Five small trims on pages 6-7 keep the Conclusion on page 7 (7 pages, 0
  errors, 0 overfull). Supplement (15 pages): ImageNet-1k paragraph extended (ViT-S alternatives, ViT-B, the 0.25-point gap of the
  no-scaling run between GPU and TPU, seven predictions all held); Table of Table-1 runs extended; new paragraph and Table
  tab:gpumom for B40 with the G2 miss; record table rows for B35 and B40, the B40 item in the list of failed predictions; run count
  426 -> 444. B40's miss stays in the supplement only. The checkpoint zip of Dec 21 is unchanged (main_v96).
- Reviewer r24 (fresh agent, main paper main_v97 only, 2026-12-26 ~22:05 UTC): 5 borderline, confidence 4 (r23: 6). Axes:
  originality 6, soundness 6, significance 5, clarity 6, experiments 4, reproducibility 4. It re-derived the main-text mathematics
  and found it correct. Weaknesses in its order: the failure regime is constructed (base batches 64-256, no real 1,024 -> 16k);
  ImageNet accuracies of 2-7% and scaled runs far below their base-batch runs; no advantage shown over fixed m .5 or SK and the
  "only method within 2.1 points" claim is post hoc and rests on one single-seed row; the label is tied to the predictor and Table 2
  lacks baselines under the other labels; theory-method gap; appendix reliance; DINOv2/v3 use SK; no standard deviations;
  "twenty-nine runs" unexplained; the abstract's 24x claim has no data in the main paper; the new ViT-B/8 row is mostly empty.
  Asked for +1: mean and std over >= 3 seeds, the 2.1 claim qualified, fair evaluation of diverged runs, baselines under
  label-independent criteria, one ImageNet-100 row trained to a meaningful accuracy. For +2: a real large-batch run and a case
  where m^k beats fixed m .5.
- PAPER main_v98 (2026-12-26 ~22:25 UTC; user: "yes make the fixes"; supplement unchanged at v43). (1) Abstract and 6.1 no longer
  say "the only method": ours "stays within 2.1 points of the best method on every row", and 6.1 says every alternative but fixed
  m .5 ends not healthy on some row and that one trails by up to 5.1 points on a row with one seed. (2) Prediction paragraph gives
  the best no-training rule under the two other labels (0.69 and 0.85). The supplement's 0.92 for the best 5-to-10-epoch statistic
  under the absolute cut-off stays in the supplement only (the user's rule on failures); flagged to the user. (3) The abstract
  names 32 times only; "twenty-nine runs that start from DINO's defaults" became "all twenty-three runs of our rule in Table 1,
  every seed of every row" (the 23 is the sum of the seeds column of the supplement's table; the composition of the earlier 27/29
  could not be re-derived from the log). (4) The 55-point gain is said to compare against a run that diverged within ten epochs and
  was evaluated then. Trims to hold 7 pages: first sentence of "Reading the results", "above it on some and below on others",
  "yet does best on the satellite images" (now known to rest on one seed: 85.2 then 72.4), and two shortened phrases in Prediction.
  7 pages, Conclusion ends on page 7, abstract 196 words, 0 errors, 0 overfull.
## B37r RESULTS (dino-b37r, ~20:00 to ~22:20 UTC Dec 26; log kaggle_b37r_stdout.txt): both runs finished, no out-of-memory error
Each run alone and first on its GPU, as planned.
| run                          | kNN % | linear % | prototypes | max top | Hind | label (cut-off) |
|------------------------------|-------|----------|------------|---------|------|-----------------|
| ConvNeXt-T, fixed .5, seed 1 | 51.4  | 53.3     | 689        | .15     | .50  | H (300)         |
| MaxViT-T, SK, seed 1         | 8.2   | 11.7     | 1541       | .03     | .55  | H (398)         |
- T1 (ends healthy, never reaches top .9): HELD for both.
- T3 (no alternative beats ours by more than 1 kNN point), seed 1 against ours seed 1: MISSED narrowly for ConvNeXt fixed .5
  (51.4 against 50.3, +1.1); HELD for MaxViT SK (8.2 against 7.3, +0.9).
- T3 on two-seed means against ours' two-seed means: MISSED for both. ConvNeXt fixed .5: 51.65 against 50.2 (+1.45).
  MaxViT SK: 7.8 against 6.1 (+1.7). These are the two cells flagged as open in the B37a results.
Two-seed picture so far (B37r2 pending for ConvNeXt fixed .8 and MaxViT no scaling): of the 18 finished alternative cells of the
five families, 16 are within a point of ours or below it on two-seed means, and 2 beat ours by more than a point.
## B37r2 RESULTS (dino-b37r2, ~22:10 UTC Dec 26 to ~00:30 UTC Dec 27; log kaggle_b37r2_stdout.txt): both runs finished, no out-of-memory error
| run                            | kNN % | linear % | prototypes | max top | Hind | label (cut-off)              |
|--------------------------------|-------|----------|------------|---------|------|------------------------------|
| ConvNeXt-T, fixed .8, seed 1   | 48.2  | 49.7     | 514        | .30     | .52  | H (300)                      |
| MaxViT-T, no scaling, seed 1   | 6.7   | 11.1     | 254        | .12     | .76  | P (398; seed 0 was U at 112) |
- T1: HELD for ConvNeXt fixed .8. T2 (reported): no scaling on MaxViT is again not healthy, with more prototypes and 3.2 points
  more kNN than in seed 0. T3: HELD for both against ours seed 1 (-2.1 and -0.6) and on two-seed means.
## B37 COMPLETE: two-seed means for the five further families (seed 0 from B33/B33r, seed 1 from B37a/b/r/r2), kNN %
| family      | standard | no scaling | fixed .5 | fixed .8 | SK    | ours | best          | ours behind best |
|-------------|----------|------------|----------|----------|-------|------|---------------|------------------|
| MobileNetV3 | 53.2     | 63.35      | 78.1     | 74.15    | 75.4  | 77.2 | fixed .5      | 0.9              |
| Mixer       | 71.5     | 75.75      | 81.75    | 78.8     | 75.25 | 83.1 | ours          | 0                |
| ConvNeXt    | 44.4     | 39.45      | 51.65    | 49.15    | 48.8  | 50.2 | fixed .5      | 1.45             |
| Swin        | 4.3      | 4.1        | 6.45     | 6.2      | 6.5   | 6.3  | SK            | 0.2              |
| MaxViT      | 4.6      | 5.1        | 6.2      | 4.85     | 7.8   | 6.1  | SK            | 1.7              |
T1 over both seeds: 27 of 30 SK and fixed-centre runs end healthy and none reaches a top share of .9 (misses: Mixer SK in both seeds,
near uniform; MaxViT fixed .8 seed 0, 280 against 283). T3 on two-seed means: held for 18 of 20 alternative cells; missed for
ConvNeXt fixed .5 (+1.45) and MaxViT SK (+1.7). Per seed, T3 held on 1 of 5 families in seed 0 and on 4 of 5 in seed 1
(ConvNeXt fixed .5 +1.1).
What this does to Table 1's summary rows if applied (11 rows): ours' largest shortfall from the best falls from 2.1 to 1.7 (MaxViT
SK); fixed .5 from 5.1 to 3.4 (CIFAR-100, one seed); SK from 9.7 to 7.9 (Mixer); rows not healthy unchanged (standard 9, no scaling
7, fixed .5 0, fixed .8 2, SK 1, ours 0). GPU quota after B37 and B40: 17.9 of 45 h used.
- PAPER main_v99 / supplement_v44 (2026-12-27 ~01:15 UTC; user: "Update to two-seed means"). Two-seed means computed from the raw
  values (seed 0 from colab_b33_results.json and the B33k/B33r logs, seed 1 from the B37 logs), rounded half up; two cells differ
  by 0.1 from the means of rounded seeds quoted earlier (MobileNetV3 no scaling 63.3, ConvNeXt no scaling 39.4).
  Table 1, rows marked with the section sign (standard and ours unchanged):
  MobileNetV3 63.3 U / 78.1 / 74.2 / 75.4; Mixer 75.8 U / 81.8 / 78.8 / 75.3 U; ConvNeXt 39.4 U / 51.7 / 49.2 / 48.8;
  Swin 4.1 U / 6.5 / 6.2 / 6.5; MaxViT 5.1 U / 6.2 / 4.9 / 7.8 (no scaling, fixed .5, fixed .8, SK). Bold moved on the Mixer row from
  fixed .8 to ours. Superscripts keep the worse state over seeds (MaxViT no scaling is healthy by Table 1's cut-off of 128 in seed 1
  and uniform in seed 0; MobileNetV3 no scaling is uniform then partial). Summary rows recomputed from the displayed cells by
  script: rows not healthy unchanged (9, 7, 0, 2, 1, 0 of 11); largest shortfall 54.7, 34.7, 3.4, 52.7, 7.8, 1.7.
  Text: abstract and 6.1 say "within 1.7 points"; fixed .5 "trails by up to 3.4 points, on a row with one seed" (CIFAR-100);
  the seed sentence adds "and one alternative by 12.8"; no scaling "ends uniform on seven rows".
  Supplement: Table of Table-1 runs gives two-seed linear accuracies and prototype ranges for the 20 alternative cells; record
  table row B37 and its item in the list of failed predictions (T1 missed for Mixer SK again; T3 missed for ConvNeXt fixed .5 in
  seed 1 and, on two-seed means, for that cell and MaxViT SK); seed-spread paragraph extended; run count 444 -> 464.
  7 pages, Conclusion ends on page 7, abstract 196 words, supplement 15 pages, 0 errors, 0 overfull in both.
## B43a / B43b: third seeds (seed 2) of all six methods at 16x for the five further families (Kaggle 2xT4)
## REGISTERED 2026-12-27 ~02:10 UTC, before launch (user: "lets build third seed"; NOT launched yet, launch needs the user's go-ahead).
Purpose: three seeds, so means with standard deviations, in the five rows of Table 1 marked with the section sign (reviewers' most
frequent request). 30 runs: standard rule, ours, no scaling, fixed .5, fixed .8 and SK for MobileNetV3/PathMNIST, MLP-Mixer/EuroSAT,
ConvNeXt-T/STL-10, Swin-T/Tiny-ImageNet and MaxViT/Food-101. Built by build_b43.py from kaggle_dino_b37a.py; every config equals its
seed-1 twin of B34 or B37 except name, seed and GPU (checked by script, 30 of 30).
Scripts: kaggle_dino_b43a.py (md5 1f2d73e6) and kaggle_dino_b43b.py (md5 67829c84), budget 11.3 h each.
| session | GPU 0 (est. h)                                           | GPU 1 (est. h)                                                       |
|---------|----------------------------------------------------------|----------------------------------------------------------------------|
| B43a    | Swin: ours, standard, .5, SK, .8 (10.0)                  | MobileNetV3: the same five (1.25); ConvNeXt: the same five (8.75)     |
| B43b    | MobileNetV3 no scaling, Mixer ours, MaxViT: five (10.2)  | Mixer: standard, .5, SK, .8, no scaling; no scaling of ConvNeXt, MaxViT, Swin (10.3) |
Two launcher changes against B37 (training code untouched): the worker takes ONLY=<run name>, and the launcher runs each GPU's
queue as one fresh process per run (B37a/b lost the 6th run on GPU 0 and the 2nd on GPU 1 to CUDA out-of-memory inside a
long-lived process; the reruns alone in a fresh process passed). CPU smoke test of the new launcher with three tiny CIFAR-10 runs:
each ran in its own process, in order, a run assigned to an absent GPU was left out, results and summary written.
Quota: 27.1 of 45 GPU hours left this week; expected use about 20.5 h, at most 24 h if both sessions hit Kaggle's 12 h limit.
Cut-offs as in Table 1 (.4 x the family's reference run): MobileNetV3 68, Mixer 97, ConvNeXt 170, Swin 208, MaxViT 128.
Predictions for seed 2 (direction and size are scored separately where both are stated):
- U0 (technical): no run ends with an out-of-memory error.
- U1: ours ends healthy on all five families and never reaches a top share of .9. (10 of 10 in seeds 0 and 1.)
- U2: the standard rule reaches a top share of at least .4 in some epoch 1 to 3 on at least four of the five families. Its final
  state is reported, not predicted (it recovered on three families in seed 1).
- U3: ours has a higher kNN than the standard rule on MobileNetV3, Mixer, ConvNeXt and MaxViT, and is within 0.3 points of it on
  Swin (seed 1: 6.2 against 6.3).
- U4: fixed .5, fixed .8 and SK end healthy and never reach top .9, with one stated exception: SK on Mixer ends near uniform again
  (Hind > .8), as in both earlier seeds.
- U5: no scaling ends not healthy (near uniform, or below the cut-off) on at least four of the five families.
- U6 (three-seed means, size): ours is within 2.0 kNN points of the best method on each of the five rows (two seeds: 0 to 1.7).
- U7: the three-seed mean of fixed .8 on Mixer is below ours (seed 0 was 85.2, seed 1 72.4, ours 83.1 on two seeds).
- 2026-12-27 07:15 UTC (user: "Launch third seeds"): B43a LAUNCHED as dino-b43a (kernel 155397245, md5 1f2d73e6) and B43b as dino-b43b (kernel 155397287, md5 67829c84). Both queued. GPU quota at launch: 17.9 of 45 h used.
## B44: a real batch scale-up from DINO's tuned base, 1,024 -> 16,384, ImageNet-1k on the Kaggle TPU v5e-8
## REGISTERED 2026-12-27 ~07:45 UTC, before launch (user: "launch the new tpu job").
Purpose: every simulated reviewer asked for a real scale-up from DINO's base batch of 1,024, which the paper calls untested.
Script kaggle_in1k_b44.py (md5 0096bd07), built from kaggle_in1k_b35f.py; worker, pin test, probe, data code and keep-alive are
byte-identical; only the run list, the epoch count (20) and three per-epoch lists in the summary rows differ. ViT-S/8 at 64 px,
constant schedule (tau_t .04, constant beta), lr 5e-4 x sqrt(batch / 256), one run per chip, prepared arrays attached:
| chip | run                  | batch  | lr  | beta    | m       | x/x*  |
|------|----------------------|--------|-----|---------|---------|-------|
| 0    | reference, seed 0    | 1,024  | x2  | .996    | .9      | 16.7  |
| 1, 3 | ours, seeds 0, 1     | 16,384 | x8  | .93788  | .185302 | 8.74  |
| 2, 4 | standard, seeds 0, 1 | 16,384 | x8  | .93788  | .9      | 1.07  |
| 5    | fixed .5             | 16,384 | x8  | .93788  | .5      | 5.37  |
| 6    | SK                   | 16,384 | x8  | .93788  | (SK)    |       |
| 7    | no scaling           | 16,384 | x8  | .996    | .9      | 16.7  |
A 16k step is accumulated over 128 micro-batches of 128, so memory per chip is as in B35. 20 epochs at 16,384 are 1,560 steps, the
number B35 had at 4,096 over 5 epochs; the reference has 25,020 steps. Expected about 1,000 s per epoch, 5.6 h of training.
What the theory says: the standard rule sits at x = 1.07 x*, above the boundary of Eq. (1) and below the required ratio X = 1.26 x*,
where the outcome depends on the student's gain. The same momenta collapsed in every earlier 16x run (B23 ViT-S partial, B35 ViT-B
dominant), at batches of 4,096.
Predictions (direction and size separately):
- R1 (direction): in both seeds ours never reaches a top share of .9 and ends with more prototypes in use and a higher kNN than
  the standard rule.
- R2 (the standard rule): it is not cleanly healthy in both seeds: final prototypes below .4 x the reference, or a top share of at
  least .4 in some epoch 1 to 5. If it is cleanly healthy in both seeds, the paper must say that at a real 16k batch the standard rule
  survived, and the Setup sentence on 16k changes accordingly.
- R3 (size, uncertain): ours ends with at least .4 x the reference's prototypes. The reference has 16 times more steps, so a miss
  here with R1 held means slow training at few steps (as in B38), not collapse, and is reported as such.
- R4: the reference ends healthy by construction of the cut-off and never reaches top .9 (validity; if it fails the batch is uninformative).
- R5: fixed .5 and SK never reach a top share of .9.
- R6 (reported, not predicted): no scaling at 16,384, and every 16k run's kNN as a fraction of the reference's.

## B45: ours against a fixed centre momentum of .5 at very large scale-ups (Kaggle 2xT4)
## REGISTERED 2026-12-27 ~07:45 UTC, before launch (user: "do the test"). Launch waits for a free GPU session and enough quota.
Purpose: reviewer r24 asked for a case where the rule m^k beats fixed m .5. A fixed centre loses speed relative to the teacher as k
grows: x/x* for m .5 is 1.90, 1.47, 1.04 and 0.83 at 48x, 64x, 96x and 128x, against 3.79, 2.94, 2.09 and 1.66 for ours.
Script kaggle_dino_b45.py (md5 a3883be7), built from kaggle_dino_b40.py; only the configs and the budget (2.7 h) differ. ResNet-18,
CIFAR-10, the sweep recipe of B21 (20 epochs, constant beta .996^k, tau_t .04, batch 256, AdamW lr 5e-4, b1 .9), 18 runs of about
13 minutes: ours, fixed .5 and the standard rule (m .9) at 48x, 64x, 96x, 128x; second seeds of ours and fixed .5 at 96x and 128x;
SK at 64x and 128x. Momenta only: the batch stays 256, as in the sweep, so the step count does not shrink with k.
Limits known in advance: beyond about 40x the temperature ratio exceeds the instant-centre limit R of Lemma 1, so the lemma
guarantees no centre momentum, ours included (ours is then within a hair of m = 0, the fastest centre there is). A teacher with
beta .6 to .8 is far outside any published recipe.
Predictions:
- W1: the standard rule reaches a top share of .9 at all four scales (x/x* .17 to .38).
- W2 (Eq. 1): fixed .5 at 128x (x/x* .83) reaches a top share of at least .9 in some epoch, in both seeds.
- W3 (direction): at 96x and 128x ours ends with more prototypes in use and a higher kNN than fixed .5, in both seeds.
- W4 (NOT predicted, both readings written down): whether ours stays free of dominant collapse at 64x to 128x. (a) It does where
  fixed .5 does not: the separating case, for the paper. (b) It does not: the limit of the rule beyond R, for the supplement.
- W5: SK never reaches a top share of .9 at 64x and 128x.
Reported: final prototypes against the sweep's 32x cut-off of 28, kNN, and the top-share curve of every run.
- B44 local CPU rehearsal (LOCAL_TEST, fake data, 2 workers, 1 epoch at batch 256): pin, data, launch, one full run with evaluation
  and the summary row with the three new per-epoch lists all passed ("SESSION END ok"). The second worker was killed by this
  container's 15 GB memory limit while both trained at once (rc -9), which is a limit of the rehearsal machine, not of the script;
  the TPU machine has 377 GB. A batch of 16,384 itself cannot be rehearsed here; it changes only the number of micro-batches per step.
- 2026-12-27 07:32 UTC (user: "launch the new tpu job"): B44 LAUNCHED as dino-in1k-b44 (kernel 155400644, kaggle_in1k_b44.py md5
  0096bd07, TPU v5e-8), with dino-in1k-prep64 attached (confirmed in the notebook's metadata). Queued. TPU quota 3.5 of 20 h used.
- B45 (user: "do the test") is NOT launched yet: both GPU session slots are held by B43a and B43b. It launches when a slot is free
  and the quota allows its 2.7 h budget.

## 2026-12-27: CHANGE OF PRACTICE (user instruction)
User: the recorded predictions were my own targets, set for the most favourable outcome, and a win by a smaller margin than I
aimed for is not a failure. From here on: no predictions are recorded before a run, and no result is scored as held or missed
against one. Each experiment is reported by what it shows (who wins, by how much, final states), and a result that contradicts
a claim of the paper is still stated as a result. The entries U0-U7 (B43), R1-R6 (B44) and W1-W5 (B45) above are NOT to be
scored; read them only as a description of what each batch measures.
Paper: main_v100 / supplement_v45. Main text, results paragraphs reworded to lead with the outcomes (ours beats the standard rule
on 12 of 12 rows, best mean rank 1.82, best or within a point of the best on 8 of 11 complete rows, never more than 1.7 behind;
label-robustness sentence states the lead over rules without training). Removed from the main text and kept in the supplement:
"some margins are within seed noise", the within-a-point-of-untrained note for the ViT-B and AdamW ViT-S rows, "14 below the
base batch". Supplement: Appendix D is now "List of Experiments" (round, what it tests, runs); the columns of predictions and
outcomes, the paragraph on later changes and the list of failed predictions are removed; seven sentences in Appendix E that scored
recorded predictions are reworded as results. Every measured number they carried is still in Appendix E or Table 1. Backups:
body_pre_present.tex, supplement_pre_present.tex.

## 2026-12-27: the released checker on every cell of Table 1 (script table1_checker.py; user: "Run checker on Table 1")
Each cell checked from its configuration alone (beta .996^k, tau_t .04 at the start, optimiser momentum .9, DINO's schedules for the
CIFAR rows and the five further families, constant for the ViT rows), compared with the cell's final state in Table 1.
- STABLE, centring with a scaled teacher (ours 12, fixed .5 11, fixed .8 at 16x 9): 32 cells, 32 healthy.
- UNSTABLE (standard rule at 32x, CIFAR-10 and CIFAR-100): 2 cells, both diverge.
- AT RISK (standard rule at 16x, 10 cells; fixed .8 at 32x, 2 cells): 10 of 12 collapse. The two that end healthy are the standard
  rule on ConvNeXt-T and MaxViT-T, where the schedules lift x above X by epoch 3.6.
- No cell is in the NEAR band, so the fitted factor 1.2 plays no part in any of these verdicts.
- No scaling (11 cells, STABLE): no dominant or partial collapse; 4 healthy and 7 uniform, which the centring verdict does not address.
- Sinkhorn-Knopp (11 cells, no centring loop): 10 healthy, 1 uniform (MLP-Mixer).
Paper main_v101 / supplement_v46: one sentence at the end of the Prediction subsection (all 34 confident verdicts right, 10 of 12
at-risk cells collapse) and the full breakdown in Appendix C. To keep the Conclusion on page 7, the alternatives paragraph of 6.1 was
shortened (its sentence that SK and fixed .5 finish within a few points of ours is gone; Table 1 shows it) and two clauses were cut.
- 2026-12-27 09:00 UTC: B43a and B43b are RUNNING (both started about 08:48 UTC; GPU quota 18.27 of 45 h used). B44 still queued on the TPU. B45 waits for a free GPU session.
- 2026-12-27 ~09:25 UTC: reviewer r25 on main_v101 (fresh agent, main text only): 5 borderline, confidence 4; axes 7/6/6/6/5/4
  (r24 was 6/6/5/6/4/4). Summary in paper/sim_paper/review_r25_summary.md. No change applied.
- 2026-12-27 ~09:50 UTC (user: "Make small fixes", from reviewer r25): main_v102 (supplement unchanged, v46). (1) Table 1's superscript
  for a diverged run is now the infinity sign, no longer X, which is the required ratio. (2) The model paragraph of section 3 now states
  the zero-mean assumption that section 4 refers to. (3) Fig. 1(a): the gradient arrow leaves the loss box from its side, clear of the
  "prediction" label. (4) "Boundary" was checked: every use in the main text means x*, and X is always "the required ratio"; no change.
  0 errors, 0 overfull, Conclusion ends on page 7. Backups body_pre_r25fix.tex, figs/fig_overview_pre_r25fix.tex.
- 2026-12-27 ~11:45 UTC (user: "code we will release upon acceptance"): main_v103. The code-release placeholder in the Setup paragraph is now "We will release the code and the stability checker upon acceptance." Two red TODOs remain, both in the Use of AI section (the authors' own statement of their checks).
- 2026-12-27 ~11:55 UTC (user: "remove the use of ai section, mark it as complete, I will add myself"): main_v104. The Use of AI section is removed from the paper and is no longer a pending item; the user writes it. The removed draft is kept in paper/use_of_ai_removed_draft.tex. No red TODO is left in the paper.
- 2026-12-27 ~14:25 UTC: reviewer r26 on main_v104 (fresh agent, main text only): 6 weak accept, confidence 4; axes 6/7/6/7/5/5
  (r25 on nearly the same text: 5, axes 7/6/6/6/5/4). Summary in paper/sim_paper/review_r26_summary.md. No change applied.
- 2026-12-27 ~14:40 UTC (user: "Fix wording slips", from reviewer r26): main_v105 / supplement_v47. (1) 6.3 no longer says "(one seed
  each" for the five further rows. (2) "exactly" dropped before the searched values of X. (3) The 8,192 sentence again names rho near
  0.5, which is what ties the uniform run to Theorem 1. (4) "8 of the 11 rows with every method" explains the 11 against the twelve.
  (5) "Application" is now its own section 5, so section 4 has no lone subsection; Experiments, Results, Discussion and Conclusion
  are sections 6 to 9 (all references are by label; the supplement cites only sections 3 and 4). (6) The unused placeholder macro is
  removed from both sources. 0 errors, 0 overfull, Conclusion ends on page 7. Backups body_pre_r26fix.tex, preamble_pre_r26fix.tex.
- 2026-12-27 18:47 UTC: B43a COMPLETE (15 of 15 runs, every process rc 0, no out-of-memory; one fresh process per run worked). Log
  dino/kaggle_b43a_stdout.txt. Seed 2, kNN % (final prototypes):
  | family                | standard    | fixed .5    | fixed .8    | SK           | ours        |
  | MobileNetV3, PathMNIST| 67.9 (88)   | 78.0 (352)  | 76.0 (314)  | 75.7 (638)   | 78.0 (367)  |
  | ConvNeXt-T, STL-10    | 37.7 (86)   | 50.1 (683)  | 49.2 (567)  | 48.2 (1340)   | 48.6 (718)  |
  | Swin-T, Tiny-ImageNet | 3.4 (324)   | 6.5 (967)   | 6.4 (953)   | 6.5 (1514)   | 6.5 (976)   |
  Ours is ahead of the standard rule by 10.1, 10.9 and
  3.1 points and level with the best on MobileNetV3 and Swin. No-scaling runs of these families are in B43b, still running.
- 2026-12-27 18:47 UTC: B45 LAUNCHED as dino-b45 (kernel 155543977, md5 a3883be7) in the slot B43a freed. GPU quota 37.6 of 45 h used;
  worst case with B43b's remaining time and B45's 2.7 h budget is 42.3 h.
- 2026-12-27 ~19:00 UTC (user: "too many words in italics"): main_v106. Italics kept only on six defined terms (dominant, uniform, centre momentum, excitation ratio, healthy, partial); removed from 14 others. Theorem and lemma statements are still italic (the default style, about 220 words); the user is asked whether to set them upright. Backup body_pre_italics.tex.
- 2026-12-27 ~19:35 UTC (user: "fig 2 can be shifted to theory"): main_v107. Fig. 2 (prototypes in use under scale-ups) now sits in
  section 4, at the top of page 4 beside Theorem 2, and is cited there ("one prototype takes over (Fig. 2)"); section 7.1 still cites
  it. The move left a stretched column on page 7 and pushed the Conclusion two lines over, so three cuts were made: Fig. 2's caption
  says "DINO's schedules" and no longer "where the curve ends" (the plot marks the divergence), and Table 2's caption lost "The row
  with X uses its exact value for beta_1 = 0.9". 0 errors, 0 overfull, Conclusion ends on page 7. Backup body_pre_fig2move.tex.

## B43 RESULTS (third seeds; dino-b43a and dino-b43b, Kaggle 2xT4, 08:48 to ~19:45 UTC Dec 27; 30 of 30 runs finished, every process rc 0,
## no out-of-memory, nothing skipped). Logs kaggle_b43a_stdout.txt, kaggle_b43b_stdout.txt; script b43_three_seed.py, data b43_three_seed.json.
Three-seed mean +- sample standard deviation of kNN %, with the final state of each seed (H healthy, P partial, U uniform; Table 1
cut-offs 68, 97, 170, 208, 128; every seed relabelled from the raw logs):
| row                    | standard        | no scaling      | fixed .5        | fixed .8        | SK              | ours            |
| MobileNetV3, PathMNIST | 58.1+-8.5 HUH   | 61.6+-3.1 UPU   | 78.1+-0.4 HHH   | 74.8+-2.7 HHH   | 75.5+-2.1 HHH   | 77.4+-1.8 HHH   |
| MLP-Mixer, EuroSAT     | 71.0+-5.6 PHP   | 71.7+-7.1 UUU   | 81.7+-1.7 HHH   | 80.7+-7.2 HHH   | 76.7+-2.5 UUH   | 82.5+-1.8 HHH   |
| ConvNeXt-T, STL-10     | 42.1+-4.0 HHP   | 39.5+-0.3 UUU   | 51.1+-0.9 HHH   | 49.2+-1.0 HHH   | 48.6+-0.8 HHH   | 49.7+-0.9 HHH   |
| Swin-T, Tiny-ImageNet  | 4.0+-2.1 PHH    | 4.1+-0.1 UUU    | 6.5+-0.1 HHH    | 6.3+-0.1 HHH    | 6.5+-0.1 HHH    | 6.4+-0.2 HHH    |
| MaxViT-T, Food-101     | 4.5+-0.2 HHH    | 5.3+-1.7 UHH    | 6.5+-0.6 HHH    | 5.0+-0.3 HHH    | 7.9+-0.4 HHH    | 6.6+-1.5 HHH    |
What it shows:
- Ours is healthy in all 15 runs and ahead of the standard rule on all five rows, by 19.3, 11.5, 7.5, 2.4 and 2.1 points.
- Ours is best on MLP-Mixer and within 0.1 (Swin), 0.6 (MobileNetV3), 1.3 (MaxViT, behind SK) and 1.5 (ConvNeXt, behind fixed .5).
- Largest standard deviation over the five rows: ours 1.8, fixed .5 1.7, SK 2.5, no scaling 7.1, fixed .8 7.2, standard 8.5.
- The standard rule is now not healthy in at least one seed on four of the five rows (ConvNeXt seed 2 ends with 86 prototypes
  against a cut-off of 170); only MaxViT stays healthy in all three. SK on MLP-Mixer is healthy in seed 2 (438 prototypes, 79.6).
Table 1 as a whole with these means (11 complete rows; the other seven rows unchanged):
| method     | mean kNN | mean rank | best | within 1 pt | largest shortfall | rows not healthy |
| standard   | 20.6     | 5.64      | 0    | 0           | 54.7              | 10 |
| no scaling | 23.6     | 4.64      | 0    | 1           | 34.7              | 7  |
| fixed .5   | 33.1     | 2.09      | 4    | 9           | 3.4               | 0  |
| fixed .8   | 24.6     | 4.09      | 0    | 3           | 52.7              | 2  |
| SK         | 32.7     | 2.36      | 6    | 7           | 5.8               | 1  |
| ours       | 33.3     | 1.73      | 5    | 8           | 1.4               | 0  |
Ours beats the standard rule on 12 of 12 rows. The checker's tally changes in one cell: the standard rule on ConvNeXt is now partial,
so 11 of the 12 at-risk cells collapse (was 10). Paper not changed yet.
- 2026-12-27 ~20:20 UTC (user: "Update Table 1"): main_v108 / supplement_v48 (script apply_b43.py). Table 1: the five further rows show
  three-seed means with the standard deviation after a small +-, worst state as superscript, best per row in bold, gains +19.3,
  +11.5, +7.6, +2.4, +2.1; summary rows 10, 7, 0, 2, 1, 0 of 11 not healthy and largest shortfall 54.7, 34.7, 3.4, 52.7, 5.8, 1.4.
  Text: abstract and 7.1 say within 1.4 points of the best; 28 runs of ours healthy; standard deviation at most 1.8 against up to
  7.2 (fixed .8) and 8.5 (standard rule); SK uniform on EuroSAT in two of three seeds, almost six points below ours; checker 11 of
  12 at-risk cells collapse (table1_checker.py rerun on the new table: 32 stable healthy, 2 unstable diverged, 11 of 12 at risk).
  Supplement: full Table 1 rows updated (linear, prototype ranges, 3 seeds), new three-seed table (tab:threeseed), seed-spread
  paragraph rewritten, B43 in the list of experiments, 494 runs, Appendix C checker sentence. Untrained-network counts unchanged
  (standard rule below it on five rows). 0 errors, 0 overfull in both, abstract 196 words, Conclusion ends on page 7.
  Backups body_pre_b43.tex, supplement_pre_b43.tex.
- 2026-12-27 ~20:35 UTC (user: "have the standard deviations go to the supplement and only mention them in main"): main_v109 (supplement unchanged, v48). Table 1 shows the three-seed means without +- values; its caption says "three seeds, with standard deviations in Appendix E"; section 7.1 keeps the sentence on standard deviations (1.8 for ours, 7.2 for fixed .8, 8.5 for the standard rule). 0 errors, 0 overfull, Conclusion ends on page 7. Backup body_pre_nosd.tex.

## B46: third seeds for the two CIFAR rows of Table 1 (ResNet-18, 32x, DINO's recipe). User, 2026-12-27: "send the cifar seeds job to kaggle".
Purpose: bring every cell of the CIFAR-10 and CIFAR-100 rows to three seeds. Built by build_b46.py from kaggle_dino_b43a.py (one fresh
process per run). All 18 configs equal the earlier runs of the same cell (B19, B20, B28) except name, seed and GPU (checked by script).
- B46a, CIFAR-10, 6 runs (kaggle_dino_b46a.py md5 940e8dc3, budget 3.5 h): fixed .5 seeds 1 and 2, fixed .8 seeds 1 and 2, no scaling
  seed 2, SK seed 2. (Standard and ours already have three seeds.) About 3.3 h.
- B46b, CIFAR-100, 12 runs (kaggle_dino_b46b.py md5 874b71e4, budget 7.5 h): seeds 1 and 2 of standard, ours, no scaling, fixed .5,
  fixed .8 and SK. About 6.5 h.
Only 6.8 of 45 GPU hours were free this week and 2.7 are held for B45, so B46a goes now and B46b after the quota reset of
2027-01-02 00:00 UTC (pay_to_scale is on).
- 2026-12-27 20:03 UTC: B46a LAUNCHED as dino-b46a (kernel 155557802). GPU quota 38.23 of 45 h used; worst case with B45 (2.7 h)
  and B46a (3.5 h) is 44.4 h.
- 2026-12-27 ~20:25 UTC (user: "cifar 100 and imagenet 100 I'll handle on Colab"): the Jan 2 Kaggle launch of B46b is CANCELLED (scheduled
  task deleted). Two Colab scripts built by build_colab_seeds.py, for one GPU, one fresh process per run, resuming from results.jsonl,
  with a copy to Google Drive after every run when Drive is mounted (CPU smoke test of launcher and resume passed for both):
  - training/colab/colab_b46b_cifar100.py (md5 9cde0467): the 12 CIFAR-100 runs of B46b, standard and ours first. About 14 T4-hours.
  - training/colab/colab_b47_in100_vits.py (md5 e44ca708): B47, seeds 1 and 2 for the two ViT-S ImageNet-100 rows, 20 runs named
    B47_vits16x_<kind>_<adamw|lamb>_s<seed>, built from kaggle_dino_b30.py (the worker that produced those rows); every config equals
    its seed-0 run (B17, B20, B29, B30) except name, seed and GPU. Order: LAMB standard and ours (seeds 1, 2), then the alternatives,
    seed 1 before seed 2. About 3.3 T4-hours per run, 66 in all; RUNS=n keeps the first n.
  Not prepared: the ViT-B/12 ImageNet-100 row (10 runs), which used the TPU worker.
- 2026-12-27 20:50 UTC: B45 is RUNNING (started about 20:33 UTC; GPU quota 38.52 of 45 h). B46a and B44 still queued.
- 2026-12-27 21:40 UTC: B46a is RUNNING (started about 21:19 UTC); B45 still running; GPU quota 39.70 of 45 h, projected at most 44.4 h when both end. B44 still queued.

## B45 RESULTS (dino-b45, Kaggle 2xT4, about 20:33 to 23:10 UTC Dec 27; 18 of 18 runs finished). Log kaggle_b45_stdout.txt.
Ours against a fixed centre momentum of .5, the standard rule and SK at the momenta of 48x to 128x scale-ups (ResNet-18, CIFAR-10,
sweep recipe: batch 256, 20 epochs, constant beta .996^k, tau_t .04). kNN % (prototypes in use at the end):
| scale | x/x* ours | x/x* fixed .5 | ours                     | fixed .5               | standard (diverges) | SK           |
| 48x   | 3.79      | 1.90          | 57.1 (74)                | 40.4 (5)               | 28.8 (5)            |              |
| 64x   | 2.94      | 1.47          | 49.3 (23)                | 44.9 (17)              | 32.9 (4)            | 63.2 (1530)  |
| 96x   | 2.09      | 1.04          | 41.1 (10), 42.4 (22)     | 40.6 (8), 30.9 (5)     | 30.7 (4)            |              |
| 128x  | 1.66      | 0.83          | 43.3 (24), 40.4 (4)      | 37.0 (3), 38.2 (3)     | 29.6 (4)            | 63.1 (1523)  |
What it shows:
- Ours is ahead of fixed .5 at every scale: +16.7 points at 48x, +4.4 at 64x, +6.0 at 96x and +4.2 at 128x (means over seeds).
- At 48x ours is healthy (74 prototypes, final top share .03, never above .28) while fixed .5 ends with 5 prototypes and a top share
  of .45. This is the separating case: a fixed value that was safe at 16x and 32x is no longer safe, and the scaled one is.
- From 64x on both centring methods lose prototypes (ours 23, 10 to 22, 4 to 24; fixed .5 17, 5 to 8, 3), below the sweep's healthy
  level (cut-off 28), with ours still ahead in accuracy. No centring run reaches a top share of .9; one fixed .5 seed at 96x ends
  uniform and stops at epoch 7.
- SK stays healthy at 64x and 128x (about 1,500 prototypes, 63%), well ahead of both centring methods there, which matches the
  paper's advice that SK is the fallback beyond the range where Lemma 1 covers centring (about 40x).
- The standard rule collapses in the first epochs and diverges within 3 to 5 epochs at every scale (29 to 33%).
Caveats: momenta only (batch stays 256), one seed at 48x and 64x.
- 2026-12-27 23:20 UTC: B46a still running; GPU quota 42.53 of 45 h, at most 44.0 h when it ends. B44 still queued.

## B46a RESULTS (dino-b46a, Kaggle 2xT4, about 21:19 to 00:45 UTC; 5 of 6 runs finished). Log kaggle_b46a_stdout.txt.
The sixth run, SK seed 2, was left out by the session's time guard by 0.01 h (elapsed 1.92 h + estimate 1.59 h against a budget of
3.5 h). It cannot run on Kaggle this week (GPU quota 43.68 of 45 h used), so it is now the first run of the Colab script
colab_b46b_cifar100.py (13 runs, md5 below), which the user runs.
CIFAR-10 at 32x, kNN % per seed (prototypes):
| method     | seeds                  | mean +- sd   | prototypes     | final state |
| standard   | 30.1, 30.1, 26.1       | 28.8 +- 2.3  | 2, 3, 1        | diverged    |
| no scaling | 49.3, 48.2, 50.4       | 49.3 +- 1.1  | 39, 39, 69     | uniform     |
| fixed .5   | 82.8, 82.9, 83.4       | 83.0 +- 0.3  | 778, 781, 904  | healthy     |
| fixed .8   | 30.8, 30.0, 31.3       | 30.7 +- 0.7  | 5, 5, 8        | diverged    |
| SK         | 83.2, 83.7 (two seeds) | 83.5         |                | healthy     |
| ours       | 83.4, 83.6, 83.5       | 83.5 +- 0.1  | 906, 855, 900  | healthy     |
What it shows: every state repeats across seeds. Ours is 54.7 points above the standard rule with a standard deviation of 0.1,
level with SK and 0.5 above fixed .5; fixed .8 diverges in all three seeds. Table 1 would change in three cells of this row
(no scaling 48.8 -> 49.3, fixed .5 82.8 -> 83.0, fixed .8 30.8 -> 30.7) and in the summary row (largest shortfall of no scaling
34.7 -> 34.2, of fixed .8 52.7 -> 52.8). Paper not changed yet.
  colab_b46b_cifar100.py md5 cbae97e9 (13 runs).
- 2026-12-28 ~03:50 UTC (user: "Update paper with both"): main_v110 / supplement_v49 (script apply_b45_b46.py).
  B46a: Table 1's CIFAR-10 row now has three-seed means for no scaling (49.3), fixed .5 (83.0) and fixed .8 (30.7); the summary row's
  largest shortfall is 34.2 for no scaling and 52.8 for fixed .8. Supplement: full Table 1 rows (linear, prototype ranges, 3 seeds)
  and the seed-spread paragraph give the CIFAR-10 seeds and standard deviations.
  B45: Discussion, "Choosing among the alternatives" now says that a fixed .5 holds at 32 times but collapses at 48, where our rule
  stays healthy and 17 points ahead. Supplement: new paragraph "Beyond the scales of Table 1" with Table tab:beyond (48x to 128x,
  including SK and the loss of prototypes of both centring methods from 64x on, and the one-seed caveat).
  List of experiments has B45 (18 runs) and B46 (5 runs); 517 runs. To keep the Conclusion on page 7, the sentence on the 8,192
  batch left the main text (it is in the supplement's "Real large batches" paragraph). Mean rank, rows within a point and the
  checker tally were recomputed and the text's counts still hold. 0 errors, 0 overfull in both.
  Backups body_pre_b45b46.tex, supplement_pre_b45b46.tex.
- 2026-12-28 ~04:05 UTC: reviewer r27 on main_v110 (fresh agent, main text only): 5 borderline, confidence 4; axes 5/6/5/6/4/5
  (r26: 6; r25: 5). Summary in paper/sim_paper/review_r27_summary.md. No change applied.
- 2026-12-28 ~04:25 UTC (user: "Make wording fixes", from reviewer r27): main_v111 (supplement unchanged, v49). (1) The introduction
  now says "diverges at 32 times" and "explains the failures at 32 times", as the abstract does. (2) The 16x claim is softened in
  three places: the abstract ("puts 16 times at risk"), the introduction ("shows that 16 times is at risk") and section 5 ("The first
  is at risk and the second collapses."). (3) Table 1's caption says the base-batch runs "take k times more steps". Abstract 198
  words, 0 errors, 0 overfull, Conclusion ends on page 7. Backup body_pre_r27fix.tex.
- 2026-12-28 18:39 UTC (user: "L4 runtime active, proceed"): Colab seed runs STARTED on the user's L4 runtime through the Colab
  connector. /content/run_all.sh runs colab_b46b_cifar100.py (md5 cbae97e9, 13 runs, OUT=/content/out_b46b, log /content/b46b.log)
  and then the first four runs of colab_b47_in100_vits.py (md5 e44ca708, RUNS=4: LAMB standard and ours, seeds 1 and 2;
  OUT=/content/out_b47, log /content/b47.log). The only change on the runtime is that each script reads OUT from the environment, so
  the two keep separate result files. Creating /content/STOP stops the chain after the CIFAR part. Drive is not mounted (it cannot
  be mounted through the connector), so results.jsonl is copied to the scratchpad at each check. First run B46_C10_KB32_SK_s2 at
  about 27 s per epoch on the L4 (about 45 minutes per 100-epoch run, half the T4 time): CIFAR part about 7 h, ImageNet-100 part about 7 h.
- 2026-12-28 19:25 UTC: Colab, first run done: B46_C10_KB32_SK_s2 kNN 83.6, linear 86.1, 1,432 prototypes, healthy (2,722 s on the L4).
  CIFAR-10 SK now has three seeds, 83.2, 83.7 and 83.6 (mean 83.5, sd 0.3); the Table 1 cell is unchanged. Saved as
  results/logs/colab_b46b_results.jsonl. The CIFAR-100 runs follow.
- 2026-12-28 ~19:40 UTC (user: "make sure ijcai-2027 up to date"): repository synced. Logs, training scripts and this log already
  matched the scratchpad. Added: theory/lemma_check/ (26 scripts), theory/closed_forms.py and prof.py, results/logs/margin_pilot.jsonl,
  analysis/b37_two_seed.json and table1_three_seed_rows.json, the first Colab result. README rewritten where stale: run, backbone and
  dataset counts, four new result rows, the layout, the batch table through B47, and the scope paragraph; MASTER_TABLE.md marked as
  covering R to B17. Left out on purpose: the paper and supplement (kept separately), the Kaggle launch helpers (they hold the account
  name), and scratch work from unrelated earlier topics.
- 2026-12-28 19:59 UTC: Colab: B46_C100_KB32_ema_s1 done (standard rule, CIFAR-100 seed 1): one prototype takes every image at the start, loss diverges at epoch 10, kNN 4.9, 4 prototypes (seed 0: 9.8). B46_C100_KB32_ours_s1 at epoch 62 with 770 prototypes.
- 2026-12-28 20:40 UTC: Colab: B46_C100_KB32_ours_s1 done: kNN 40.3, linear 51.3, 872 prototypes, healthy (seed 0: 41.1). B46_C100_KB32_ema_s2 done: diverged at epoch 10, kNN 8.3, 1 prototype. B46_C100_KB32_ours_s2 at epoch 42 with 797 prototypes. 4 of 13 runs done.
- 2026-12-28 ~20:55 UTC: colab_b47_in100_vits.py now takes START=k to skip the first k runs (md5 8e1dd92b; run order and configs unchanged, checked), so its remaining 16 runs can be split over further runtimes. The copy already running on the first runtime is the earlier build (e44ca708) with RUNS=4 and is unaffected.

## Colab seed runs, state when the user closed the runtime (2026-12-28 22:15 UTC; user: "save results, I'm closing Colab for now")
8 of the 13 CIFAR runs finished and are saved (dino/colab_b46b_results.jsonl, also in the repository): final kNN, linear accuracy,
prototypes, top share, Hind, epochs and the largest top share of each run. The per-epoch curves were not saved: the runtime's file
download host is not allowed from this session and Drive was not mounted.
| run (CIFAR-100, 32x unless noted) | kNN % | linear % | prototypes | state |
| CIFAR-10 SK seed 2                | 83.6  | 86.1     | 1432       | healthy |
| standard seed 1                   | 4.9   | 6.3      | 4          | diverged at epoch 10 |
| standard seed 2                   | 8.3   | 7.4      | 1          | diverged at epoch 10 |
| ours seed 1                       | 40.3  | 51.3     | 872        | healthy |
| ours seed 2                       | 43.9  | 56.0     | 987        | healthy |
| fixed .8 seed 1                   | 5.9   | 3.6      | 7          | diverged at epoch 7 |
| fixed .8 seed 2                   | 5.7   | 4.3      | 8          | diverged at epoch 5 |
| SK seed 1                         | 44.2  | 55.0     | 1457       | healthy |
With seed 0 (standard 9.8, ours 41.1, fixed .8 7.7, SK 42.3): standard 7.7 +- 2.5 (diverges in all three seeds), ours 41.8 +- 1.9
(healthy in all three), fixed .8 6.4 +- 1.1 (diverges in all three), SK 43.3 on two seeds. Ours is 34.1 points above the standard rule.
NOT run: fixed .5 seed 1 (was at epoch 34 when the runtime closed, lost), no scaling seed 1, and seed 2 of SK, fixed .5 and no
scaling (5 CIFAR-100 runs); none of the ImageNet-100 runs (B47) started. To resume on a new runtime without repeating the 8
finished runs, write their names into /content/out_b46b/results.jsonl before launching (the launcher skips names found there).
Table 1's CIFAR-100 row is not updated yet: three of its six cells have three seeds.
- 2026-12-29 00:05 UTC: B44 (dino-in1k-b44) still queued on the Kaggle TPU, 40.5 h after submission; no error, no TPU quota used (3.46 of 20 h). Longer than any earlier TPU wait (20 to 34 h). The user is told to look at the notebook on the Kaggle site.
- 2026-12-29 06:06 UTC (user: "colab runtime active, proceed"): Colab chain RESUMED on a new runtime, a T4 with 12 GB RAM and 2 CPUs (session seeds2). The 8 finished runs were written into /content/out_b46b/results.jsonl so the launcher skips them; the 5 remaining CIFAR-100 runs (fixed .5 s1, no scaling s1, SK s2, fixed .5 s2, no scaling s2; about 1.5 h each on a T4) run first, then RUNS=4 of colab_b47_in100_vits.py (md5 8e1dd92b). Drive is not mounted. Open risk: the ImageNet-100 preparation was only ever run with 30 GB of RAM.

## B44 RESULTS: a real batch of 16,384 from DINO's base of 1,024, ImageNet-1k (dino-in1k-b44, Kaggle TPU v5e-8)
Queued 07:32 UTC Dec 27, started about 06:30 UTC Dec 29 (47 h in the queue), ran 5.95 h; 8 of 8 runs finished, "SESSION END ok".
Log kaggle_b44_stdout.txt. ViT-S/8, 64 px, 20 epochs, constant schedule, lr x sqrt(batch / 256); prepared data attached (found in 0.2 s).
Healthy cut-off: .4 x the reference's 671 prototypes = 268.
| run                     | batch  | kNN % | linear % | prototypes | largest top share | final state |
| reference               | 1,024  | 7.75  | 15.64    | 671        | .02               | healthy |
| ours, seed 0            | 16,384 | 1.76  | 3.85     | 425        | .07               | healthy |
| ours, seed 1            | 16,384 | 2.13  | 4.72     | 436        | .11               | healthy |
| standard rule, seed 0   | 16,384 | 0.74  | 1.52     | 22         | .42               | partial (8 to 31 prototypes throughout) |
| standard rule, seed 1   | 16,384 | 0.20  | 0.42     | 1          | 1.00              | dominant from epoch 2 to the end |
| fixed .5                | 16,384 | 1.39  | 3.15     | 360        | .12               | healthy |
| Sinkhorn-Knopp          | 16,384 | 1.57  | 3.80     | 1499       | .04               | healthy |
| no scaling              | 16,384 | 1.01  | 2.44     | 451        | .17               | healthy (prototypes still rising at the end) |
What it shows:
- At a real 16k batch scaled from DINO's own base, the standard rule collapses in both seeds, once partially and once onto a single
  prototype for the whole run. Our rule is healthy in both seeds with 425 and 436 prototypes.
- Ours is the most accurate method at 16k: mean 1.95 kNN against 0.47 for the standard rule (4.1 times), 1.57 for SK, 1.39 for
  fixed .5 and 1.01 for no scaling.
- Every 16k run is far below the 1,024 reference (ours reaches a quarter of its kNN): at 20 epochs a 16k batch takes 1,560 steps
  against 25,020. This is the cost of the short schedule, shared by all methods.
- This removes the paper's statement that a real 16k run remains untested. Paper not changed yet.
- 2026-12-29 12:59 UTC: Colab (T4): four more CIFAR-100 runs done: fixed .5 seed 1 39.5 (847 prototypes, healthy), no scaling seed 1
  14.1 (60, uniform), SK seed 2 43.2 (1454, healthy), fixed .5 seed 2 40.7 (867, healthy). The last CIFAR run (no scaling seed 2) is
  at epoch 56. The 06:39 check did not run (its tool call went unanswered), so nothing was reported between 06:08 and 12:59.
- 2026-12-29 ~13:35 UTC (user: "Add 16k result"): main_v112 / supplement_v50 (script apply_b44.py plus fitting edits).
  Main text: Table 1 has a thirteenth row (ViT-S/8, ImageNet-1k, real batch of 16,384 from DINO's base of 1,024: standard 0.5 dominant,
  no scaling 1.0, fixed .5 1.4, SK 1.6, ours 1.9, gain +1.4; no fixed .8 run, so the two summary rows still cover 11 rows). Setup no
  longer says a real 16k run is untested. Section 7.1 reports the run (standard rule collapses in both seeds, once on one prototype for
  the whole run; ours healthy in both and the most accurate method) and now counts thirty runs of ours and thirteen rows. Section 7.2:
  all 36 confident checker verdicts right, twelve of the 13 at-risk cells collapse (table1_checker.py rerun). Abstract mentions the real
  16k batch (199 words). Scope says all but one base batch lie below 1,024 and that run is short.
  Removed from the main text to fit page 7: the CIFAR-10 4,096-batch sentence (in the supplement), three caption sentences of Table 1
  ("partly on other accelerators", which methods start from m = .9, the pointer to seeds and linear probes), "does not depend on the
  labelling" shortened.
  Supplement: new paragraph "A real batch of 16,384 from DINO's base" with Table tab:real16k (all eight runs), the row in the full
  Table 1, B44 in the list of experiments, 525 runs, Appendix C checker counts (34 stable, 12 of 13 at risk, 12 unscaled cells).
  0 errors, 0 overfull in both, Conclusion ends on page 7. Backups body_pre_b44.tex, supplement_pre_b44.tex.
- 2026-12-29 ~13:30 UTC: reviewer r28 on main_v112 (fresh agent, main text only): 5 borderline leaning weak reject, confidence 4; axes
  5/6/4/6/4/5. The "no real large-batch run" objection is replaced by "one configuration, two seeds, 20 epochs, 64 px, near chance".
  Summary in paper/sim_paper/review_r28_summary.md. No change applied.
- 2026-12-29 ~13:40 UTC (user: "Restore both details", from reviewer r28): main_v113 (supplement unchanged, v50). Section 7.2 again says the second alternative label "ignores x", and the Measuring paragraph points to Appendix E for the linear probe. 0 errors, 0 overfull, Conclusion ends on page 7. Backup body_pre_r28fix.tex.
- 2026-12-29 ~14:10 UTC (user: make the wording fixes, look up Busbridge, and present partial collapse as future scope): main_v114 /
  supplement_v51.
  What Busbridge et al. ran for DINO (their Appendix H.11, read from the PDF): ViT-B/16 on CIFAR-10, base batch 1,024, centre momentum
  0.9 with "Center Momentum Scaling Rule: None", scaled only to 2, 3 and 4 times (2,048 to 4,096), and only with a gradual batch
  increase between epochs 100-120 and 180; a sharp batch transition collapsed with and without the EMA rule; they call preventing
  collapse in DINO above batch 1,024 "an open research problem". At 4x the standard rule has x = 4.2 x*, far above our required
  ratio, so their surviving runs agree with our condition. Their sharp-transition collapse at 2 to 4 times is NOT explained by our
  condition (they attribute it to the sudden change); the paper does not claim to explain it.
  Main text: Related Work now says they scale DINO to 4 times its base batch and call collapse above a batch of 1,024 an open problem.
  Conclusion ends with partial collapse as future work ("Most failures end in partial collapse, which starts as our analysis predicts
  and settles outside its linear range. Predicting that final state and restoring full use of the prototypes is future work.").
  Wording: no scaling ends uniform "where its slow teacher has too few steps to leave the uniform state"; the rule clears X, "a worst
  case", up to about 40 times; "For training with centring, as in DINO"; "best mean per row in bold".
  Removed to keep the Conclusion on page 7: the sentence on why the standard rule recovers on CIFAR-10 at 16 times (Discussion),
  "such as medical or satellite images", and the Conclusion's list of backbone and image types (now "ten backbones and nine datasets").
  Supplement: the no-scaling paragraph no longer says "We had predicted" or "found after the fact".
  0 errors, 0 overfull, abstract 199 words. Backups body_pre_scope.tex, supplement_pre_scope.tex.

## B46b RESULTS: CIFAR-100 at 32x, seeds 1 and 2 of all six methods (Colab, L4 on Dec 28 and T4 on Dec 29; 13 of 13 runs done 13:38 UTC Dec 29)
Results in dino/colab_b46b_results.jsonl (final numbers; per-epoch curves not saved). Three-seed kNN %, with seed 0 from B19 and B28:
| method     | seeds            | mean +- sd   | final state |
| standard   | 9.8, 4.9, 8.3    | 7.7 +- 2.5   | diverged in all three |
| no scaling | 14.0, 14.1, 17.2 | 15.1 +- 1.8  | uniform in all three |
| fixed .5   | 38.9, 39.5, 40.7 | 39.7 +- 0.9  | healthy |
| fixed .8   | 7.7, 5.9, 5.7    | 6.4 +- 1.1   | diverged in all three |
| SK         | 42.3, 44.2, 43.2 | 43.2 +- 1.0  | healthy |
| ours       | 41.1, 40.3, 43.9 | 41.8 +- 1.9  | healthy |
What it shows: every final state repeats across seeds. Ours is 34.1 points above the standard rule, 2.1 above fixed .5 and 1.4 below SK.
Table 1 would change to 7.7, 15.1, 39.7, 6.4, 43.2, 41.8 with a gain of +34.1; fixed .5's largest shortfall becomes 3.5 (was 3.4) and
the text's "1.1 to 31 points on the other rows" becomes 1.1 to 34. Paper not changed yet.
- 2026-12-29 13:53 UTC: Colab chain moved on to B47 at 13:38. ImageNet-100 prepared in 413 s on the 12 GB runtime with no memory
  failure. First run B47_vits16x_ema_lamb_s1 at 357 s per epoch on the T4 (about 3 h per 30-epoch run; four runs done about 02:00 UTC Dec 30).
- 2026-12-29 ~14:15 UTC (user: "Update CIFAR-100 row"): main_v115 / supplement_v52 (script apply_c100.py). Table 1's CIFAR-100 row is
  now 7.7 (diverged), 15.1 (uniform), 39.7, 6.4 (diverged), 43.2 (bold), 41.8, gain +34.1; fixed .5's largest shortfall 3.5; the text
  says gains of 1.1 to 34 points on the other rows and that fixed .5 trails by up to 3.5. Supplement: the full Table 1 rows (linear,
  prototype ranges, 3 seeds, CIFAR-10 SK now 3 seeds), the seed-spread paragraph (CIFAR-100 seeds and standard deviations; CIFAR-10 SK
  83.2, 83.7, 83.6), B46 as 18 runs, 538 runs in all. Summary statistics and the checker tally recomputed: unchanged (ours best mean
  rank 1.73, within a point on 8 of 11, at most 1.4 behind; 36 confident verdicts right, 12 of 13 at risk collapse). Seven of the 13
  rows now have three seeds for every method. 0 errors, 0 overfull, Conclusion ends on page 7.
- 2026-12-29 14:52 UTC (user: "colab got disconnected reconnect"): the Colab runtime came back as a fresh T4 (up 7 minutes, /content
  empty). Lost: B47_vits16x_ema_lamb_s1, about an hour in (at epoch 3 it had 7 prototypes and a top share of .54); nothing from B47
  had been saved. All 13 CIFAR runs were saved earlier. Relaunched on the fresh T4: /content/run_all.sh with RUNS=4 of
  colab_b47_in100_vits.py (md5 8e1dd92b, OUT=/content/out_b47, log /content/b47.log), session .../sessions/seeds3. The user would
  prefer an A100 or L4 and can switch at any time.
- 2026-12-29 ~17:00 UTC (user: remaining work as branches with instructions, a readme of what was done and found, and the tex and
  pdf): main_v116 (one figure corrected: "Over three seeds its standard deviation is at most 1.9 points", since ours' standard
  deviation on CIFAR-100 is 1.9; supplement unchanged, v52). On main: HANDOVER.md (what was done, findings, state of the paper,
  recurring objections, practical notes), TODO.md (the list of remaining tasks) and a refreshed README. Five branches, each with a
  TASK.md and its scripts:
  todo/in100-vits-seeds (B47, 20 runs, Colab GPU; the script's launcher now reads OUT from the environment, as on the runtime),
  todo/real16k-seeds (B50, kaggle_in1k_b50.py md5 82e9f4d9, 8 runs, one TPU session of about 6 h),
  todo/in1k-seeds (B48, kaggle_in1k_b48a.py md5 1120367e and b48b.py md5 e4a583b9, 15 runs, two TPU sessions),
  todo/in100-vitb-seeds (B49, b49_queue_cell.py, 10 runs, Colab TPU v5e-1), todo/paper-polish (checklist, no runs).
  The three ImageNet-1k scripts were built by build_b48_b50.py from the scripts that ran as B35 and B44; they compile and differ
  from their sources only in the run list and the one-chip fallback order (checked by diff). The ViT-B cell's settings match
  b31_queue_cell.py key by key. None of the four new scripts has been run.
- 2026-12-29 18:28 UTC: Colab (T4), first ImageNet-100 run done and saved (dino/colab_b47_results.jsonl): B47_vits16x_ema_lamb_s1
  (standard rule, ViT-S/12, LAMB, seed 1) kNN 2.7, linear 6.3, 25 prototypes (cut-off 92: partial), largest top share .61, 11,979 s.
  Seed 0 of the same cell: kNN 2.5, 19 prototypes, partial. B47_vits16x_ours_lamb_s1 started 18:13 (epoch 1: 91 prototypes).
- 2026-12-29 18:40 UTC (user: "i'll disconnect now, and we'll do the rest later"): Colab stopped by the user. B47 stands at 1 of 20
  runs: B47_vits16x_ema_lamb_s1 saved; B47_vits16x_ours_lamb_s1 was about 25 minutes in and is lost. The Colab check is switched
  off. Nothing is running on Colab or Kaggle. main_v117 / supplement_v53: the LAMB row's standard rule is now the mean of two seeds
  (2.6, partial; gain +3.8, was 2.5 and +3.9), the supplement's full table shows both seeds (linear 5.5, 19 and 25 prototypes) and
  lists B47 with 1 run; 539 runs. Checker tally and summary rows unchanged. 0 errors, 0 overfull, Conclusion ends on page 7.
- 2026-12-30 (user: "all of these, with where they should run, have as branches in the repo, ill run from there"): Colab is gone;
  the remaining runs are planned for the local RTX 4060 (8 GB) now and Kaggle GPU and TPU from 2 January 2027. New scripts, none
  run on their target machine yet: training/local/local_b51_cifar_k48_k64.py (B51: seeds 1 and 2 at the momenta of 48x and 64x,
  ours and fixed .5, B45's recipe; one full run on CPU with truncated data passed), training/local/local_b47_in100_vits.py (the nine
  LAMB runs of B47 left after the Colab run, centring at micro-batch 64), training/local/local_b49_vitb.py (B49 on the 4060 through
  tpu_worker.py in CUDA mode, TF32, micro-batch 32; two runs and a restart on CPU with made-up data passed),
  training/gpu/kaggle_dino_b47k{a,b,c}.py (B47's four SK runs and six AdamW alternatives on Kaggle 2xT4). Branches: todo/k48-seeds
  (new), todo/in100-vits-seeds and todo/in100-vitb-seeds (rewritten for the new machines), todo/real16k-seeds, todo/in1k-seeds,
  todo/paper-polish. TODO.md has the schedule.
