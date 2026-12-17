# DINO's centring and sharpening as a feedback loop: theory, draft v0 (2026-12-02)

Status labels: **[P]** proved here; **[N]** checked numerically; **[E]** checked in the toy; **[R]** checked at real
scale (ResNet-18/CIFAR-10, FINDINGS R and R2); **[O]** open.

v0.1 (2026-12-03): reframed after the literature sweep (reports/DINO stability analysis novelty check.md).

## Positioning: what is new and what is not

**Not ours. Cite it and build on it; do not claim it.**
- *The eigenvalue ratio.* ρ_max = λ_max(S^{-1/2}CS^{-1/2}) has the same eigenvalues as Tian et al.'s Σ_dΣ_s⁻¹
  (Tian, Chen & Ganguli, ICML 2021, App. D, arXiv 2102.06810). There, "all eigenvalues < 1 ⇒ collapse is stable" for
  linear BYOL/SimSiam without a predictor. Close relatives: Ziyin et al. ICLR 2023 (2210.00638, Σ^{-1/2}BΣ^{-1/2});
  PEIRA (Arbel, Terver & Ponce, NeurIPS 2026, 2605.17671, canonical-correlation threshold); Ponce et al. ICLR 2026
  (2507.01028, moment condition).
- *A critical temperature equal to a top eigenvalue.* This is classical in deterministic annealing (Rose, Gurewitz & Fox,
  PRL 1990: T_c = 2λ_max).
- *EMA mean subtraction as an integrator.* Proved in Online Normalization (Chiley et al., NeurIPS 2019, 1905.05894,
  App. Claim 2). Integral control of a logit bias toward uniform usage appears in MoE routing (Hou & Yurtsever,
  arXiv 2611.09252, Nov 2026). Broader PID/PI precedents against collapse or constraint violation: ControlVAE (ICML 2020),
  PID Lagrangian (ICML 2020), GAN control theory (Xu et al., 1909.13188).
- *Lyapunov and linearization analysis of EMA/stop-gradient self-distillation.* Tian 2021 (V = ½‖w‖²), Ponce 2026
  (Jacobian stability), PEIRA 2026 (explicit Lyapunov; EMA-rate stability left open).
- *Critical slowing down near a collapse threshold.* Known generically: Ziyin 2023 ("divergent timescale at the critical
  point"), Simon et al. ICML 2023 (escape time ∝ log/eigenvalue), plateau theory (Saad & Solla 1995).
- *The DINO facts themselves.* Caron et al. 2021 (2104.14294) report the two collapse modes, the constant-τ_t threshold
  (**"higher than 0.06 … converges to ln(K)"**), the 0.04 → 0.07 warm-up, and collapse at m = 0.999 (App. D).

**Ours, hedged with "to our knowledge":**
1. The first **closed-loop stability analysis of DINO's softmax–centering–EMA system**: Theorems A, B, B-NL and B-NL′,
   and Corollary C. The integrator identity is known; the closed loop it forms with temperature-scaled sharpening and
   the EMA teacher is not.
2. **The uniform-collapse threshold τ_t = ρ_max·τ_s.** This is the DINO counterpart of the Tian/Ziyin quantity, acting
   through temperature rather than a predictor or weight decay. It is independent of the teacher rate and of centering,
   which gives a mechanism for warm-up and explains why DINOv3 still needs warm-up after replacing centering with
   Sinkhorn–Knopp.
3. **The m–β coupling.** 1 − m > (1 − β)(τ_s/τ_t − 1), with boundary m* = 1 − (1 − β)(γ − 1). We found no precedent for
   this; it is our strongest claim. Stability depends explicitly on **both EMA rates**, the case PEIRA leaves open.
4. A **DINO-specific rate** for the critical slowing down, with temperature as the control parameter, confirmed
   quantitatively [R].
5. A **second, instability-induced route to usage-level partial collapse** (Remark 4). This is not an explanation of
   the weight-level partial prototype collapse documented by Govindarajan 2024 and Arteaga 2026.

**Novelty re-check (2026-12-06, targeted).**
- Busbridge et al., "How to Scale Your EMA" (NeurIPS 2023, App. H.11, Table 16):
  - DINO's centre momentum is fixed at 0.9 with "Center Momentum Scaling Rule: None"; they "do not scale" it.
  - They call DINO collapse above batch 1024 "an open research problem". A sharp batch transition collapses "with and
    without the EMA Scaling Rule"; smooth progressive scaling fixes it.
  - Our m -> m^k rule is therefore NOT in their paper.
  - BUT our condition does NOT explain their collapse. At their settings (m .9, beta .996/.992, k <= 4), x = 6.3/3.2,
    still well above x* (<= 1.5). Their failure is a transition effect. Do not claim to explain it.
  - Our rule bites for default m = .9 only at k >~ 17 (beta .996) or k >~ 8 (beta .992) at tau_t .04.
- Jha et al. 2024 (arXiv 2402.14957), "Common Stability Mechanism": centring as center-vector minimisation, heuristic
  plus one ablation. No m–beta condition, no temperature threshold, no control framing.
- Scardecchia 2025 (arXiv 2510.03606) is a survey and qualitative only.
- [O] Before submission: sweep the ICLR 2027 OpenReview submissions (public since ~Oct 2026) for concurrent work.

**Paper type (decided 2026-12-08): an ANALYSIS paper. Practical value must be explicit. The practical rules the paper
states, each tied to evidence:**
1. Batch scaling (centring-based DINO/iBOT): when beta -> beta^kappa, also set m -> m^kappa.
   - Without it, default settings fail at a 16x scale-up (partial collapse for 12 ep) and are catastrophic at 24-32x
     (3/3 runs, kNN .28-.30 vs .83). [B6, B7]
   - SK-based training needs no change. [B10, pending]
2. Check a configuration before training: x = (1-m)/(1-beta) must exceed x* = tau_s/tau_t - 1 (+ margin; stricter if
   kappa > .03).
   - This beats monitoring early training: 0.98 vs <= 0.86 by ep 5.
   - It matters when moving off the defaults: new domains, faster teachers, sharper teachers, higher m. [BASELINES]
3. Diagnose "few prototypes used": if x < x*, the cause is the centring-teacher race. Fix: lower m, raise tau_t, or use
   SK. The state persists while violated and recovers once the condition holds. Early violations still cost accuracy
   (-3 to -11 kNN at ep 100). [B3 L1, B5, B6]
4. Choosing a normaliser: centring is fine inside the window. For aggressive settings (fast teacher, big batch scale-up,
   low tau_t), SK removes the failure. [B1, B4, B9/B10 pending]
5. Temperature: the uniform-collapse limit is the RATIO tau_t/tau_s. When tau_s changes, scale tau_t with it. The fixed
   "0.06" heuristic fails when tau_s != 0.1. This explains why warm-up is needed, including with SK. [S1, BASELINES]
Honest limit: standard DINO defaults (m .9, beta .996, batch ~1k) are deep inside the safe region. The value is for
anyone leaving the defaults, and for centring-based variants.
Artefact to release: a small "stability checker" (beta, m, tau_t, tau_s, kappa, schedules -> safe/unsafe + crossover
epoch) and a table of safe m for common configurations.

**Scope statement for the paper.** The analysis concerns *full* collapse (uniform or dominant) and the centring loop.
It does not address prototype redundancy at stable settings.

## Setup (model L: linear readout of features, around the uniform state)

**Model and data.**
- Features φ: X → R^p. Logits ℓ_θ(x) = Wφ(x) + b ∈ R^K. The teacher θ̄ = (W̄, b̄) is an EMA of the student with rate
  β, written κ = 1 − β. The centre c is updated as c⁺ = m c + (1−m)·E[ℓ_θ̄]; write ε_m = 1 − m.
- Two views x₁ = a₁(x), x₂ = a₂(x) are drawn i.i.d. given x. Define
  - S = Cov φ(x₁), the single-view covariance;
  - C = Cov(φ(x₁), φ(x₂)) = Cov E[φ | x], the cross-view covariance. C is symmetric and 0 ⪯ C ⪯ S.
- **Excitation ratio:** ρ_max := λ_max(S^{-1/2} C S^{-1/2}) ∈ [0, 1]. This is the largest fraction of a readout's variance
  that survives augmentation.
- Assume E φ = 0. (Remark 3 covers the non-centred case.)

**Loss.** L = E CE( softmax((ℓ_θ̄(x₁) − c)/τ_t), softmax(ℓ_θ(x₂)/τ_s) ), with a stop-gradient on the teacher.

**Uniform fixed point.** W = W̄ = 0 and b = b̄ = c (mod 1).

**Linearisation.** Use softmax(z) ≈ (1/K)(1 + Pz), where P projects out the all-ones vector 1. Gradient descent with step
η, writing α = η/(Kτ_s), gives two decoupled blocks:

- **Sample block:**
  W⁺ = W − α P(W S/τ_s − W̄ C/τ_t),  W̄⁺ = βW̄ + (1−β)W⁺
- **Common block:**
  b⁺ = b − α P(b/τ_s − (b̄ − c)/τ_t),  b̄⁺ = βb̄ + (1−β)b⁺,  c⁺ = m c + (1−m) b̄

**Observation 0 [P].** The centring state c enters **only** the common block. To first order, centring can neither
cause nor prevent uniform collapse.
- [E] In E1/E3 the uniform-collapse boundary does not depend on m.

---

## Theorem A (uniform collapse is set by the excitation ratio) [P], [N], [E]

**Statement.** Use the continuous-time limit with α, κ > 0 arbitrary (equivalently, small step η with any β ∈ [0,1)).
Let A = S/τ_s and B = C/τ_t. Then the sample block is
- **asymptotically stable** iff A ≻ B, i.e. τ_t > ρ_max·τ_s (uniform collapse is an attractor);
- **unstable** iff τ_t < ρ_max·τ_s (training escapes the uniform state).

The threshold does not depend on the teacher rate κ, the learning rate, or the centring.

**Proof.**
1. The rows of W evolve independently, so take one row w with teacher row w̄. The system is
   ẇ = −α(wA − w̄B), ẇ̄ = κ(w − w̄).
2. Let s be an eigenvalue with left eigenvector (x, y). Then x = (s+κ)y/κ, and y·Q(s) = 0 where
   $$Q(s)=s^2I+s(\kappa I+\alpha A)+\alpha\kappa(A-B).$$
3. **Stability when A ≻ B.** Suppose y·Q(s) = 0 with y ≠ 0. Multiplying by y* gives
   s²‖y‖² + s(κ‖y‖² + α yAy*) + ακ y(A−B)y* = 0.
   All three coefficients are real and positive, so Re s < 0.
4. **Instability when A − B has a negative eigenvalue.** For real s, Q(s) is symmetric. λ_min(Q(0)) < 0, and
   λ_min(Q(s)) → +∞ as s → ∞. By continuity there is an s > 0 at which Q(s) is singular, which is an unstable eigenvalue.
5. Discrete time with small η follows by continuity. [N]: 0 disagreements in 3,000 random (S, C, τ_t, α, κ) and in 3,000
   discrete-time cases with arbitrary β. ∎

**Relation to prior work.**
- The criterion "A ≻ B" is the generalized-eigenvalue condition λ_max(C, S) < τ_t/τ_s. The same matrix pencil decides
  collapse stability in Tian et al. 2021, App. D (Σ_dΣ_s⁻¹ < 1 ⇒ W = 0 stable, linear BYOL/SimSiam without a predictor)
  and in Ziyin et al. 2023.
- What is new here: (i) the threshold is set by the **temperature ratio** τ_t/τ_s instead of 1 or a weight-decay level.
  (ii) It is **exactly independent of κ, α and the centring**. Tian's EMA enters the same way, but our proof covers
  arbitrary κ, α and the discrete-time case. (iii) The collapsed state is the **uniform softmax** with centring present.
- The structural analogue is the deterministic-annealing critical temperature (Rose et al. 1990). The difference is the
  teacher–student, cross-view structure: C, not S alone, drives the instability.
- Present Theorem A as "DINO's threshold reduces to the Tian/Ziyin quantity, scaled by τ_s". Do not present it as a
  new quantity.

**Corollary A4 (escape rate near the threshold) [P, first order].** Let μ = λ_min of (A − B) restricted to the row space
(μ < 0 means unstable), with unit eigenvector y. From step 3 with s small,
$$s_{\rm esc}\approx\frac{-\alpha\kappa\,\mu}{\kappa+\alpha\,yAy^{*}}\;\propto\;|\mu|\;\propto\;\rho_{\max}\tau_s/\tau_t-1 .$$
The time to leave the uniform state is ≈ log(1/δ₀)/s_esc. It diverges like 1/(ρ_max τ_s − τ_t) at the threshold.
- [R] Escape epochs 3, 6, 20, 31, >40 for τ_t = 0.04 … 0.09 (smin 0.4), and 3, 8, 15, 35 (smin 0.14).
- The phenomenon is generic (Ziyin 2023; Simon et al. 2023). New here: τ_t is the control parameter and the rate is
  explicit.
- **This is the result the escape-time data test.** B-NL′ is a different rate, for the centring loop.
- [O] A caveat for the paper: ρ grows during training (A3), so the measured escape is not a pure fixed-ρ linear escape.
  Show that the >40-epoch runs are not a separate stable uniform state reached within the training budget.

**Corollary A1 (weight decay as leakage, i.e. σ-modification) [P].** Decoupled weight decay λ replaces A by
A + (λ/α)I. The escape condition becomes
$$\lambda_{\min}\Big(\tfrac{S}{\tau_s}+\tfrac{\lambda K\tau_s}{\eta}I-\tfrac{C}{\tau_t}\Big)<0 .$$
So leakage shifts the threshold down.
- [O] Under Adam the factor K/η is replaced by an effective preconditioner. The K-dependence predicted for SGD needs an
  Adam version.

**Corollary A2 (the threshold depends on the model class) [P].** In function space the fast student fits r·𝒯(teacher),
where 𝒯f(x₂) = E[f(x₁) | x₂] is the augmentation operator and r = τ_s/τ_t. For a hypothesis class ℱ, ρ_max is the top
eigenvalue of 𝒯 compressed to ℱ.
- Richer classes have larger ρ.
- Linear readouts of the raw input give a **lower bound** on the threshold of any network that can represent them.
  [E] E3 predicts within one grid step, and slightly conservatively.
- For a universal class, ρ is the top nontrivial eigenvalue of the augmentation graph. This links to the
  spectral-contrastive line of work (HaoChen et al. 2021).

**Corollary A3 (warm-up ceiling and hysteresis) [P for the ceiling; mechanism partly O].**
- During training, φ is learned and ρ(φ_t) rises as the features become invariant.
- A healthy state with features φ* stays linearly non-collapsing while τ_t < ρ(φ*)·τ_s. So a warm-up can reach
  τ_t up to ρ_trained·τ_s, whereas a constant schedule must start below ρ_init·τ_s.
- Since ρ ≤ 1, **no schedule can reach τ_t ≥ τ_s**. That is a hard ceiling. In DINO, τ_s = 0.1 and the warm-up ends at
  0.07, consistent with the ceiling.
- [E] E4: constant 0.10 collapses, warm-up to 0.10 survives, and 0.11 or more always collapses (the ceiling is 0.1 in the toy).
- [O] Whether the hysteresis is subcritical (a bistable window) or only a transient effect.
- **DINO numbers.** The constant-τ_t threshold of 0.06 in Caron et al. (App. D) implies ρ_init ≈ 0.6 for ViT/ImageNet
  with τ_s = 0.1. Warming up to 0.07 works because ρ grows during training. [O] Measure ρ̂ along a real DINO run to
  test this directly. Note that 0.06 is the constant-schedule threshold; 0.07 is reachable only after warm-up.
- **DINOv3.** Theorem A does not involve the centring, so it predicts that warm-up stays necessary when centring is
  replaced by Sinkhorn–Knopp. That matches DINOv3, which drops every schedule except the τ_t warm-up "for the training
  to start properly" (arXiv 2508.10104). [O] Re-derive A with a Sinkhorn teacher. The linearization at the uniform state
  should keep the same pencil (S, C).
- [R] Real scale: a constant τ_t threshold of ≈0.094–0.099 (smin 0.4) or ≈0.087 (smin 0.14), inside [ρ_init, ρ_end]·τ_s.
  Warm-up to 0.09 survives where constant 0.09 does not.

---

## Theorem B (dominant collapse is set by centring speed versus teacher speed) [P], [N]

**Statement.** Use continuous time, with student gain g_s = α/τ_s, g_t = α/τ_t, r = τ_s/τ_t > 1, teacher rate κ = 1−β
and centring rate ε_m = 1−m. The common block is
$$\dot u=-g_su+g_t(v-c),\qquad \dot v=\kappa(u-v),\qquad \dot c=\varepsilon_m(v-c).$$
Its characteristic polynomial is s³ + a₂s² + a₁s + a₀, with
- a₂ = g_s + κ + ε_m,
- a₁ = κ g_s(1−r) + ε_m(g_s + κ),
- a₀ = g_s κ ε_m.

Routh–Hurwitz: the block is stable iff a₁ > 0 and a₂a₁ > a₀.

**(B1) No centring (ε_m = 0) [P].** Then a₀ = 0 and a₁ = κg_s(1−r) < 0, so the block is unstable whenever τ_t < τ_s.
That is dominant collapse.
- [E] In E2, m = 1 collapses in every seed.

**(B2) A parameter-free sufficient condition [P].**
$$1-m\;>\;(1-\beta)\Big(\frac{\tau_s}{\tau_t}-1\Big)\quad\Longrightarrow\quad\text{stable, for every student gain }g_s>0 .$$

*Proof.* Write f = ε_m ≥ κ(r−1).
- a₁ ≥ κ(r−1)(g_s+κ) − κg_s(r−1) = κ²(r−1) ≥ 0, and a₁ > 0 when r = 1.
- With k := κg_s(r−1) ≤ g_s f:
  a₂a₁ − a₀ = (g_s+κ+f)(f(g_s+κ) − k) − g_sκf ≥ f[(g_s+κ+f)(g_s+κ) − (g_s+κ+f)g_s − g_sκ] = f(κ² + κf) > 0. ∎

[N]: 0 failures in 200,000 random cases.

**(B3) Tightness in the two-timescale limit [P via Tikhonov; N].** When g_s ≫ κ (fast student, slow teacher), the
quasi-steady student is u = r(v − c). The reduced slow system is
$$\dot v=\kappa\big((r-1)v-rc\big),\qquad \dot c=\varepsilon_m(v-c),$$
with trace κ(r−1) − ε_m and determinant κε_m > 0. So it is stable **iff** ε_m > κ(r−1), and the bound in B2 is exact.
The reduced system also has a quadratic Lyapunov function.
- [N] The exact 3×3 boundary is within 1–2% when g_s ≥ 10κ, and more lenient when the student is slow.
- [E] Experiments E5, E8 and E9 (β ∈ {0.998, 0.999}, τ_t ∈ {0.04, 0.06}):
  - Use γ (the trained-state gain from B-NL) in place of r. The boundary 1 − m* = (1−β)(γ−1) then matches all four
    settings.
  - Just above the boundary, convergence is slow, with time constant about 1/(ε_m − κ(γ−1)).
  - Just below it, the loop saturates in partial prototype collapse rather than total collapse.

**Check against DINO, with no fitted constants.**
- Settings: β = 0.996 at the start (κ = 0.004), τ_t = 0.04 at the start (r = 2.5).
- B2 gives m < 1 − 0.004·1.5 = 0.994.
- DINO App. D: m ∈ {0, 0.9, 0.99} are healthy and m = 0.999 collapses ✓.

**Remark (teacher EMA).** With no teacher EMA (β = 0) the loop has no slow variable, and the required ε_m grows with the
effective gain g_s (see common_mode.py).
- [E] E2: β = 0 with m = 0.99 degrades.
- This is consistent with DINO Tables 14/15: without a momentum teacher, centring alone collapses.

**Relation to prior work (Theorem B).**
- That ċ = ε_m(v − c) is an integrator is **known** (Online Normalization, Chiley et al. 2019, App. Claim 2). So is
  integral control of a logit bias toward uniform usage (MoE routing, Hou & Yurtsever 2026; static map, one-step delay,
  large-gain instability only empirical).
- New: the **closed** third-order loop it forms with temperature-scaled sharpening (gain g_t = α/τ_t) and the EMA teacher.
  Also new: the Routh–Hurwitz conditions in **both** EMA rates (κ, ε_m), and the boundary m* = 1 − (1−β)(γ−1).
- Frame it as "building on the known integrator identity, we analyse the closed loop".

**External check against DINO's own m ablation (App. D) [weak].**
- With β = 0.996 and τ_s = 0.1, the sufficient condition gives m < 0.994 at τ_t = 0.04 and m < 0.998 at τ_t = 0.07.
- Reported: m ∈ {0, 0.9, 0.99} trains and m = 0.999 collapses. That is on the predicted side either way.
- It is weak because the predicted boundary lies in the untested gap between 0.99 and 0.999. [O] Confirm which τ_t was
  active in that ablation.
- The m = 0.999 run is at roughly chance kNN, so it is probably total collapse. Do not cite it for Remark 4.
- [R] Our own data: 16/16 pre-registered RB runs, and 3 seeds on the sharp test (FINDINGS R and R2).
- [R] Batch 1 (FINDINGS B1) is a phase diagram over beta ∈ {0.98, 0.99, 0.996, 0.999}.
  - The outcomes collapse onto x = (1−m)/(1−β), with a boundary x ∈ (1.25, 1.75] at 3 of the 4 betas.
  - The parameter-free x* = τ_s/τ_t − 1 = 1.5 fits 27/28 runs.
  - The measured-γ refinement fits only 21/28, because measured γ drifts with β (1.6 → 5.0) while the boundary does not.
  - Lead with B2/B3's r − 1 and treat γ as an open estimator problem.
- [R] Batch 2 (FINDINGS B2): the boundary moves with τ_t as x* = τ_s/τ_t − 1.
  - x = 1.25 fails 8/8 at τ_t = .04 and is healthy at τ_t = .06. Thresholds hold at three temperatures.
  - The rule scores 34/35 at β ≥ 0.99. It replicates on ViT-Tiny and on CIFAR-100 (8/8). The γ − 1 rule is rejected (3/10).
  - The deviation at β = 0.98 (boundary x ∈ (2.0, 2.5]) is open.
  - Theorem A: the threshold depends on τ_t/τ_s alone over a 4× range of τ_s.
- [R] Batch 3 (FINDINGS B3):
  - Boundary points sit on x* = τ_s/τ_t − 1 at τ_t = .04, .05, .06 and .07. At τ_t = .03 the boundary is (3, 5]
    against a predicted 2.33.
  - Fast teacher: the line holds at β = .97. At β = .95 the boundary shifts to (1.75, 2.5]. Most of the β = .98
    deviation was the absolute N0.
  - Both misses are stricter than B2, which the continuous-time linear model cannot produce (B3 [N]: a slow student is
    more lenient). [O] Derive a discrete-time (Jury) version of B2. Scope the claim to κ ≤ 0.03 and τ_t ≥ 0.04.
  - The partial state below x* persists for 100 epochs (flat). Its accuracy cost is small (−2 kNN, −1 linear).
  - Theorem A: strong augmentation lowers ρ_init_z to 0.39 and the threshold to (0.065, 0.08], the predicted direction.
    Pixel ρ is the wrong proxy. The weak-augmentation threshold (0.085, 0.095] sits below the predicted [0.097, 0.100].
- [R] Batch 4 (FINDINGS B4):
  - Every 3-seed cell next to the boundary is on the predicted side: 16/16 cells at τ_t = .04–.07 and β = .99–.999.
  - The τ_t = .03 miss was a single-seed fluctuation (x = 3 is healthy in 2/3 seeds). The line now holds at .03–.07.
  - β = .95 deviates for real: the boundary is (1.75, 2.0] against 1.5. Discrete time explains only 1.58 (disc_check.py).
    Scope Theorem B to κ ≤ 0.03.
  - x* does not depend on K over 1k–65k (9/9).
  - Batch scaling: β → β² alone halves x and collapses the head. Scaling m → m² too keeps it healthy (5/5).
  - Sinkhorn is healthy at τ_t = .02–.03, so the lower edge is gone (4/4).
  - The centre-kick relaxation test at the TRAINED state FAILS quantitatively: rates are flat in x, undershoots are
    about 1/3 of the predicted depth, and kicks leave persistent offsets. The theory's regime is the near-uniform
    onset, not the clustered state (see "not done" item 1). Do not claim local relaxation rates.
- [R] Batch 5 (FINDINGS B5):
  - Standard DINO recipe (multi-crop, β cosine .996 → 1, τ_t warm-up .04 → .07, 100 ep):
    - m = .9 and .99 are healthy and identical (81% kNN).
    - m = .996 and .999 collapse at onset (dominant), then RECOVER. Usage grows from the predicted stability
      crossover x(t) = x*(t): ep 9.5 (observed ~10–13) and ep 44.7 (observed ~44–48).
    - No hysteresis: the condition acts instantaneously along schedules. The lost epochs cost −3 / −11 kNN at ep 100.
  - Tiny-ImageNet with ViT-Tiny: the phase diagram and the τ_t shift hold (9/9), and the uniform threshold falls in
    the predicted interval.
  - Remark 4 update: partial collapse persists WHILE x < x* (B3 L1), not after the condition is restored.
- [R] Batch 6 (FINDINGS B6):
  - Recovery-timing law, pre-registered: 3/4 onsets inside [t_c − 2, t_c + 6]; the m = .998 miss was +7.5.
  - Over 6 runs, onset lags the predicted crossover by −0.5 to +7.5 epochs, with t_c from 9.5 to 44.7.
  - Leaving DOMINANT collapse precedes t_c, probably because of the τ_t warm-up. Usage growth follows t_c.
  - 32× batch scale-up at default m: the existing EMA rule gives permanent dominant collapse (kNN .30). With m scaled
    too it is healthy (kNN .83).
  - The onset of collapse was predicted; the permanence was not (κ0 = .12 is out of scope and the features
    collapsed, ρ_end_z .37).
  - [O] When does collapse become irreversible? Conjecture: once the feature-level ρ falls below the
    uniform-escape threshold, i.e. Theorem A for the stuck state.
- [R] Batch 7 (FINDINGS B7), κ-sweep of the existing EMA scaling rule at default m = .9:
  - 8× is healthy. 16× is partial for 12 epochs, then recovers. 24× and 32× are catastrophic in 3/3 runs (stuck
    dominant, or NaN).
  - Our m → m^κ rule at 32× is healthy in 2/2 seeds (kNN .83–.84).
  - The break lies in (8, 16]. The in-scope formula said ~17; the fast-teacher shift (κ0 > .03) makes it stricter.
  - [O] A κ-corrected boundary for κ0 > .03 would make the practical rule sharp.
- [R] Batch 8 (FINDINGS B8): on ImageNet-100 with ViT-S/12 at 96 px, the m–β boundary holds at τ_t = .04 and .06 (8/8 runs).
  - The healthy-vs-partial nproto gap is 5–7×.
  - Coverage now spans 4 datasets (CIFAR-10/100, Tiny-ImageNet, ImageNet-100) and 3 architectures (ResNet-18,
    ViT-Tiny, ViT-S).
  - The zero-training formula scores 0.98 in scope over 138 runs.
- [R] Baselines (FINDINGS BASELINES, post hoc):
  - Theorem A as a point rule (ρ_end·τ_s) scores 40/48, the same as the naive ratio rule τ_t < τ_s. The DINO
    heuristic τ_t ≤ 0.06 scores 35/48.
  - Theorem A's practical content is the ratio law plus the direction of the ρ effect, and an interval prediction
    (28/29 outside the interval). Point accuracy is not better than τ_t < τ_s. ρ is state-dependent: runs stuck at
    uniform keep a low ρ.
  - The m–β formula with zero training (0.98 in scope) beats the best single early diagnostic through epoch 10
    (≤ 0.93 LOO), and by more near the boundary (0.95 vs ≤ 0.80 through epoch 3).

---

## Theorem B-NL (global stability of the nonlinear centring loop) [P for the reduced system]

**Setup.** Take the slow-teacher, fast-student reduction, with the sample-specific logits frozen at any state (uniform
or clustered).
- The quasi-steady student bias is b = G(z), where z = b̄ − c is the teacher's centred input and
  G = F_s^{-1} ∘ F_t, with F the batch-mean softmax maps.
- The reduced system (time scaled by κ, with q = ε_m/κ) is
  $$\dot z = G(z)-(1+q)z-c,\qquad \dot c = q z .$$
- At equilibrium z* = 0. This is where centring puts it: the centred teacher logits have mean zero. Also c* = G(0).
  Write c̃ = c − c* and G̃(z) = G(z) − G(0).

**Assumption (incremental sector).** ⟨z, G̃(z)⟩ ≤ γ̄‖z‖² for all z (or on a region). It holds if
sym(DG) ⪯ γ̄ everywhere.
- Linearised at the uniform state, γ̄ = τ_s/τ_t.
- At a trained state, γ̄ = λ_max(J_s^{-1}J_t), the ratio of the batch-averaged softmax Jacobians.

**Theorem.** If 1 − m > (1 − β)(γ̄ − 1), the reduced centring loop is **globally asymptotically stable**. If the
sector bound holds only on a region, the largest sublevel set of V inside that region is a region of attraction.

**Proof.** Let V = ½q‖z‖² + ½‖c̃‖². Then
$$\dot V = q\langle z,\tilde G(z)-(1+q)z-\tilde c\rangle+q\langle\tilde c,z\rangle = q\big(\langle z,\tilde G(z)\rangle-(1+q)\|z\|^2\big)\le -q(1+q-\bar\gamma)\|z\|^2 .$$
On the set where V̇ = 0 we have z ≡ 0, so ż = −c̃ = 0. LaSalle finishes the argument, and V is radially unbounded. ∎

**Notes.**
- The sector bound is in a fixed inner product, but the proof works unchanged with any fixed weight W ≻ 0 (‖·‖_W),
  because the linear part of the system is scalar. A natural choice is W = J_s(z*).
- [N] cqlf.py: a common quadratic Lyapunov function exists essentially exactly up to q = γ̄ − 1. So the bound is tight
  even among constant-metric certificates.
- **Relation to prior work.** Lyapunov functions for linear stop-gradient/EMA SSL exist: Tian 2021 (V = ½‖w‖²) and
  PEIRA 2026 (explicit Lyapunov for the stop-gradient flow, EMA left open). Ponce 2026 gives Jacobian stability that
  holds even at α = 1, so it has no condition on the EMA rate.
  - What differs here: the nonlinearity is the **softmax** (handled through an incremental sector bound on
    G = F_s⁻¹∘F_t). The state includes the **centre**. The certificate is explicit in the ratio q = ε_m/κ of the two
    EMA rates.
**Theorem B-NL′ (strict Lyapunov function, explicit exponential rate) [P].**

*Additional assumption.* G̃ is also globally L-Lipschitz, so ‖G̃(z)‖ ≤ L‖z‖ with L ≥ γ̄. Write
δ := 1 + q − γ̄ > 0, which is the margin of B-NL in κ-time units.

*Construction.* Let W = V + ε⟨z, c̃⟩.
1. Differentiate the cross term:
   d/dt⟨z, c̃⟩ = ⟨G̃(z), c̃⟩ − (1+q)⟨z, c̃⟩ − ‖c̃‖² + q‖z‖².
2. Apply Young's inequality to the mixed terms:
   (L+1+q)‖z‖‖c̃‖ ≤ ½‖c̃‖² + ½(L+1+q)²‖z‖².
3. This gives
   $$\dot W\le-\Big[q\delta-\varepsilon q-\tfrac{\varepsilon}{2}(L+1+q)^2\Big]\|z\|^2-\tfrac{\varepsilon}{2}\|\tilde c\|^2 .$$
4. Choose ε = qδ / (2q + (L+1+q)²), and keep ε ≤ √q/2 so that W is equivalent to V. Then
   Ẇ ≤ −(qδ/2)‖z‖² − (ε/2)‖c̃‖².

*Conclusion.* The loop is globally exponentially stable. In optimiser steps, the rate is
$$\lambda\;\gtrsim\;(1-\beta)\cdot\frac{\min(q\delta,\ \varepsilon)}{\max(q,1)+\varepsilon}=\Theta\Big((1-\beta)\frac{q\,\delta}{(L+1+q)^2}\Big).$$

*Consequence (testable).* The recovery rate vanishes linearly in the margin δ. This is a "critical slowing down"
prediction near the boundary 1 − m* = (1−β)(γ̄−1).
- [E, qualitative] E9: 1 − m = 0.002, just above the critical 0.00164, recovers only slowly over 60k steps.
- [O] A quantitative test: the recovery time versus the margin.

- **[O]**
  1. ~~Strict Lyapunov function~~ Done above. Still open: a tight rate. The linearised rate is
     Re s = −(δ/2)κ when δ² < 4q, i.e. linear in δ as well, so the bound has the right order.
  2. A composite Lyapunov function for the full fast-student/slow-teacher system (Khalil Ch. 11 interconnection
     conditions), for semiglobal or global results beyond the reduction.
  3. Coupling to the sample block, since the frozen-h assumption does not hold during training.

---

## Corollary C (the stability window)

Healthy onset needs the sample block **unstable** (escape the uniform state) and the common block **stable**:
$$\tau_s\,\frac{1-\beta}{(1-\beta)+(1-m)}\;\lesssim\;\tau_t\;<\;\rho_{\max}\,\tau_s .$$
- The lower bound comes from B2, rearranged.
- The window is empty iff 1 − m < (1−β)(1/ρ_max − 1). Slow centring combined with strong augmentation therefore collapses
  for **every** temperature.
- Both bounds are parameter-free given ρ_max, which can be estimated online from cross-view logit statistics.
- **Theory-derived controller [O to design]:** set τ_t ← κ_safety·ρ̂_t·τ_s with ρ̂_t estimated online, and keep
  1 − m ≥ (1−β)(τ_s/τ_t − 1). This would replace the hand-tuned 0.04 → 0.07 warm-up.

## Remark 4 (what happens past the centring boundary: usage-level partial collapse) [E], [R]

- Just past m*, the nonlinear loop does not go fully one-hot. It settles where only a few prototypes receive
  assignments: about 12 of 64 in toy E9, and 18–21 of 4096 at real scale for β = 0.99, m = 0.99 (kNN 0.42–0.44 versus
  0.52–0.54 healthy). Further past m*, the collapse is dominant (one-hot).
- **This is not the documented partial prototype collapse.** Govindarajan et al. (BMVC 2024, 2410.14060) and Arteaga
  et al. (ICLR 2026, 2510.20108) define collapse at the **weight level**: prototypes with cosine distance below 0.025
  count as duplicates. It occurs at DINO's *stable* defaults (m = 0.9). Proposed causes are a shortcut that duplicates
  prototypes, and joint encoder/prototype optimization.
- Frame ours as **a second, instability-induced route to usage-level partial collapse**.
- [O] Report both metrics, usage-level (number of prototypes used, H_mean) and weight-level (unique prototypes at
  0.025), on both sides of m*. Check whether the instability also produces weight-level duplicates.
- [O] A theory of the partial-collapse equilibrium. Local analysis around full collapse does not reach it.

## Remark 3 (non-centred features)

If E φ = μ ≠ 0, the common logit u = Wμ + b couples the two blocks through Sμ and Cμ. Because centring acts on u, the
coupling only feeds the common block. [O] Extend Theorem A by projecting μ out.

---


## Extension G: Gram anchoring (DINOv3) as sampled-data feedback [P for the linear model; toy-validated] (2026-12-08)
DINOv3 details below are partly from a summary of the paper and must be VERIFIED against the paper text:
- L_Gram = ||X_S X_S^T - X_G X_G^T||_F^2 on L2-normalised patch features of global crops, weight 2.
- The Gram teacher is a snapshot of the EMA teacher, refreshed every 10k iterations (at most 3 times?), from ~1M
  iterations on.
- Purpose: stop the slow degradation of dense features (patch similarity rising) in long runs.

Model. Let s be the dense-degradation coordinate (mean off-diagonal patch cosine), v the EMA teacher's value of it,
and r the frozen reference.
  s' = f(s) - lam (s - r),   v' = kap (s - v),   r' = 0;   every T steps: r <- v.
f is the degradation drift under the main loss. lam is the anchoring gain (w_Gram x curvature x lr). kap = 1 - beta.

Results.
- G1 (threshold). With a frozen reference the anchor holds s at an offset f(s*)/lam above r. In the
  exponential-mode version (f = a s) this requires lam > a; otherwise anchoring fails even without refresh.
- G2 (ratchet). With refresh, degradation is slowed, not stopped. Each refresh lets the reference absorb part of
  the offset. In the linear limit (lam >> a, lam >> kap) the residual drift rate is
  ~ offset x (1 - exp(-kap T)) / T; the continuous-refresh limit is kap d / (lam + kap).
  - The ratchet per refresh is at most the full offset when kap T >> 1.
  - So the number of refreshes bounds the total degradation. This is a rationale for DINOv3's cap on refreshes and
    its early-checkpoint teacher.
- G3 (the reference must lag). A reference that tracks the student (T small, kap large) gives no restoring force on
  the common mode: the continuous-refresh Jacobian has det = -kap a < 0.
Toy validation (gram_toy.py, gram_traj.py, gram_lamS.py): N = 64 unit patch features, a pull-to-mean degradation force,
the exact Gram loss, an EMA teacher and snapshot refresh.
- With a CONSTANT gain, the reduced model gets the qualitative behaviour right but overpredicts the ratchet up to 3x.
- The gain is state-dependent: lam(s_ref) rises up to 8x with the reference level.
- With lam(r) measured only from frozen-reference runs (no refresh runs used), the reduced model reproduces the
  toy's s(t) to within ~1-6%, for T = 100 / 1000 / 5000 and w = .002 / .02, out to 40k steps.
- Weak anchoring below the drift fails, as G1 says.
Status: theory and toy are solid. Real-network test B11 (2026-12-09) was INCONCLUSIVE: the induced
degradation created an equilibrium rather than a drift. Natural training decorrelates patches (s fell .75 -> .56
without degradation), so there was nothing to ratchet. Only the calibration probes are informative: a frozen
Gram reference is a proportional pull with gain lambda ~ w^.64. Keep Extension G as toy-validated theory, not
a validated claim. Earlier status:
NOT yet tested in a real network. DINOv3's natural degradation needs models larger
than ViT-L and about 1M iterations, which we cannot reproduce. A feasible test induces degradation (a patch-to-CLS
pull) in a small ViT.

## What is NOT yet done (the Lyapunov paper proper)

**Scope decision (2026-12-05, user): a Lyapunov result is NOT required for the paper.** The paper is framed as a
feedback-loop / linear-stability analysis: Theorems A and B (Routh-Hurwitz), Corollary C, plus the reduced-system global
result (B-NL, B-NL') kept as a supporting section or appendix. Item 1 below (circle/Popov absolute stability) and the
basin part of item 2 are off the critical path and optional. Experimental validation of the dynamics uses measured
relaxation rates against the linearized eigenvalues, not V(t).

1. **Nonlinear common loop (the main Lyapunov contribution).** Outside the linear regime, the centring loop is a Lur'e
   system: linear dynamics with the softmax in feedback. Softmax is the gradient of log-sum-exp, so it is monotone and
   1-cocoercive (sector-bounded).
   - Target: **absolute stability via a circle or Popov criterion**, giving a global version of B2.
   - It should also cover the clustered state, where the softmax Jacobian is no longer (1/K)P.
2. **Hysteresis.**
   - Reduce to one cluster mode with feature learning, so ρ depends on the state. Decide whether the bifurcation is
     subcritical.
   - A Lyapunov function on the clustered branch would give the size of its basin.
3. **Non-centred features, Adam preconditioning, multi-crop** (asymmetric views: C is no longer symmetric). Also the
   K-dependence and Sinkhorn-Knopp versus EMA centring. Sinkhorn is an "infinitely fast", per-batch centring (ε_m → 1),
   which should remove the lower bound in Corollary C.
4. **Real scale.** ResNet-18 on CIFAR-10 is done for A, A3, A4 and B [R] (FINDINGS R and R2). Still to test: the
   window as a whole (Corollary C) and the controller.
5. **Reframing follow-ups from the literature sweep.**
   - Re-derive Theorem A with a Sinkhorn–Knopp teacher, for the DINOv3 warm-up prediction.
   - Batch-size scaling: if the Busbridge et al. (NeurIPS 2023) EMA rule ρ → ρ^κ is applied to both m and β, the coupled
     condition is unchanged to first order. This is a testable prediction.
   - State the relation to Tian's Σ_dΣ_s⁻¹ as a formal remark: our pencil reduces to theirs when softmax and centring
     are removed.
   - Before submission: a citation sweep on DINO, Tian 2021 and Govindarajan 2024; OpenReview 2026; control venues.

## Scope decision (2026-12-09, user): DINOv2/v3 coverage rests on Sinkhorn-Knopp, not Gram anchoring
After B11 (inconclusive), the user chose: "we'll settle for sinkhorn". The paper's DINOv2/v3 section is the
Sinkhorn-Knopp analysis (SK = instantaneous centring, so the m-beta loop is removed; the temperature condition
remains), backed by B9 and B10.
- Gram anchoring (Extension G) is at most an appendix remark: toy-validated theory, plus the B11 calibration
  observation lambda ~ w^.64. It is not a claimed result.

## Scope decision (2026-12-09, user): no concurrent-work sweep
ICLR 2027 OpenReview submissions need not be considered: work that recent is concurrent and will not count against
novelty. The related-work section still covers the published literature, which was already checked: Busbridge et al.
2023 (App. H.11, centre momentum fixed at 0.9), Jha et al. 2024, Scardecchia 2025, Tian 2021, Govindarajan 2024.
That check gets a final pass while writing.
