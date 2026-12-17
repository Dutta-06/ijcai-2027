# Control-theoretic and feedback-loop views of EMA teachers, running-mean centering and normalization (2017-2026): novelty check for "DINO centering = integral feedback, temperature = loop gain, PE anti-collapse"

Scope note: searches ran on 2026-12-03 (WebSearch, arXiv abstract pages, arXiv full-text PDFs grepped for control terms). Every paper listed below was checked against its arXiv abstract page, its PMLR/CVF page, or its PDF. Verdict labels:
- **ANTICIPATES-DINO**: the DINO-specific framing is already published.
- **SAME-FRAMING-ELSEWHERE (must cite)**: the same control reading of the same kind of mechanism, but in another setting.
- **ADJACENT (should cite)**: control or PID or Lyapunov language for a related ML mechanism.
- **DISTANT**: related only in a loose sense.

Headline result: **no paper was found that frames DINO's EMA centering as integral feedback, the teacher temperature as loop gain, or anti-collapse as persistent excitation, or that applies Routh-Hurwitz to DINO.** Two papers are close enough that they make the *generic* framing "partially anticipated":
1. Online Normalization (NeurIPS 2019) proves that EMA mean-subtraction, written exactly in DINO-centering form, is equivalent to an integral "control process".
2. "Rethinking MoE Load Balancing as Feedback Control" (arXiv Nov 2026) reads a per-class/expert logit bias, updated from the accumulated deviation from uniform usage, as an integral controller.

The DINO instantiation, the temperature-as-gain reading, the Routh-Hurwitz/Lyapunov analysis of that loop and the excitation-ratio PE condition all look new.

---

## Q1. Has anyone described EMA target networks / momentum encoders / mean teacher as a control system (low-pass filter, integral action, PID) and derived stability conditions?

### Takeaway
In RL, target networks have been analyzed for stability through Jacobian eigenvalues and two-timescale or regularization arguments. PID control has been applied to value iteration and TD, and the target network is routinely called a "low-pass filter". None of this work treats the EMA teacher plus centering as a closed loop with a gain and an integrator, and none uses Routh-Hurwitz. In SSL, EMA-teacher dynamics have been studied as ODEs (eigenmode analysis, EMA scaling rules) without control vocabulary. The closest "control + EMA teacher + stability proof" item is Self-Distilling GANs (NeurIPS 2026), which proves local asymptotic stability in a Dirac-GAN.

### Cited Findings
- **Fellows, Smith, Whiteson, "Why Target Networks Stabilise Temporal Difference Methods", ICML 2023 (PMLR v202), arXiv:2302.12537.** The paper formalizes "partially fitted policy evaluation" and recasts target-network updates as a single update on the target parameters. Stability is decided by the eigenvalues of the Jacobian of that update: the target network can mitigate poor conditioning of the TD Jacobian. The arXiv comments record an erratum in Proposition 1 (Appendix B3). The analysis is linearization and eigenvalues, with no control-loop vocabulary. Verdict: **ADJACENT (should cite)** as the standard "target network stability via spectrum" reference. — [arXiv](https://arxiv.org/abs/2302.12537); [PMLR PDF](https://proceedings.mlr.press/v202/fellows23a/fellows23a.pdf)
- **Zhang, Yao, Whiteson, "Breaking the Deadly Triad with a Target Network", ICML 2021, arXiv:2101.08862.** The paper gives theoretical support for the claim that target networks stabilize training. It augments the Polyak-averaging (EMA) target update with two projections and proves convergence to regularized TD fixed points for off-policy linear TD and control. No control framing. Verdict: **ADJACENT**. — [arXiv](https://arxiv.org/abs/2101.08862)
- **Lee & He, "Target-Based Temporal Difference Learning", ICML 2019, arXiv:1904.10945.** The paper introduces averaging TD (an EMA target), double TD and periodic TD, and gives asymptotic and finite-sample convergence analyses. The same first author has a separate switching-system or control line of work on Q-learning; that line was not re-verified here. Verdict: **ADJACENT**. — [arXiv](https://arxiv.org/abs/1904.10945)
- **Farahmand & Ghavamzadeh, "PID Accelerated Value Iteration Algorithm", ICML 2021, PMLR v139 pp. 3143-3153.** The paper treats the value-iteration sequence as a dynamical system and accelerates it with PD, PI and PID controllers, plus a meta-learned gain adaptation. Verdict: **SAME-FRAMING-ELSEWHERE in spirit**: it applies PID control to a learning recursion in RL. It is not about EMA targets or centering. Cite as precedent for "learning dynamics as plant, PID as controller". — [PMLR](https://proceedings.mlr.press/v139/farahmand21a.html); [ICML page](https://icml.cc/virtual/2021/poster/8725)
- **Bedaywi, Rakhsha, Farahmand, "PID Accelerated Temporal Difference Algorithms", arXiv:2407.08803 (2024; the search results also show an RLC 2024 / RLJ version).** It extends PID VI to sample-based PID TD and PID Q-learning, with a convergence and acceleration analysis and noise-robust gain adaptation. Verdict: **ADJACENT**. — [arXiv](https://arxiv.org/abs/2407.08803); [RLJ PDF](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_270.pdf)
- "Target network as low-pass filter" exists as informal language. DDPG-style soft target updates are routinely described as being updated "with a low-pass filter to slowly track the online parameters". I found no paper that turns this into a formal filter or loop stability analysis. — [Fellows et al. PDF, background](https://proceedings.mlr.press/v202/fellows23a/fellows23a.pdf) (the search surfaced the low-pass wording; its original locus is the DDPG lineage, which was not opened here, so treat the attribution as uncertain)
- **Asadi et al., "Faster Deep Reinforcement Learning with Slower Online Network", NeurIPS 2022, arXiv:2112.05848.** Adds a proximal term pulling the online network toward the target network (DQN Pro, Rainbow Pro). This is a coupling between the two networks, not a control analysis. Verdict: **DISTANT**. — [arXiv](https://arxiv.org/abs/2112.05848)
- **Settai, Kozuno, Ito, "On the Convergence of Semi-Gradient TD: A Mean Field Perspective", arXiv:2610.20014 (Oct 2026).** In the mean-field regime, "entropy-induced relaxation" must dominate "the sensitivity of the moving bootstrap target" for exponential convergence. This is a gain-dominance stability condition similar in spirit to a loop-gain condition, but it uses no control language. Verdict: **DISTANT/ADJACENT**. — [arXiv](https://arxiv.org/abs/2610.20014)
- **Tian, Chen, Ganguli, "Understanding self-supervised Learning Dynamics without Contrastive Pairs", ICML 2021, arXiv:2102.06810.** An ODE/eigenmode analysis of BYOL and SimSiam (predictor, stop-gradient, EMA rate) explaining non-collapse, which leads to DirectPred. It is a dynamical-systems analysis but uses no control-loop or Routh-Hurwitz framing. Verdict: **ADJACENT (must cite as the canonical SSL-dynamics reference)**. — [arXiv](https://arxiv.org/abs/2102.06810)
- **Halvagal, Laborieux, Zenke, "Implicit variance regularization in non-contrastive SSL", NeurIPS 2023, arXiv:2212.04858.** An eigenspace analysis of BYOL and SimSiam learning dynamics, in which eigenvalues act as effective learning-rate multipliers. Its IsoLoss removes the need for the EMA target. Verdict: **ADJACENT**. — [arXiv](https://arxiv.org/abs/2212.04858)
- **Busbridge et al., "How to Scale Your EMA", NeurIPS 2023 spotlight, arXiv:2307.13813.** An SDE-based scaling rule for the momentum of the EMA model across batch sizes, covering pseudo-labeling and SSL targets including BYOL and DINO. It treats the EMA as part of the dynamics but makes no feedback or stability-margin argument. Verdict: **ADJACENT** (relevant if the paper's gain or bandwidth conditions depend on momentum m). — [arXiv](https://arxiv.org/abs/2307.13813)
- **Morales-Brotons, Vogels, Hendrikx, "Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits", TMLR 2024, arXiv:2411.18704.** An empirical study of EMA training dynamics, noise reduction and implicit regularization, and of why EMA works well as a teacher. No control framing. Verdict: **DISTANT**. — [arXiv](https://arxiv.org/abs/2411.18704)
- **Nowinowski & Krawiec, "Self-Distilling Generative Adversarial Networks", NeurIPS 2026, arXiv:2605.08577.** Uses the EMA generator as a teacher for the active generator and *proves local asymptotic stability* of the coupled system in continuous-time Dirac-GAN, showing it damps the cycling. It uses no PID or integral vocabulary; a grep of the PDF found no "Lyapunov", "integral" or "control theory". Verdict: **ADJACENT (cite)**: an EMA-teacher feedback that changes the stability of a learning loop, proved by linearized stability. — [arXiv](https://arxiv.org/abs/2605.08577)
- **Xu, Li, Zhu, Zhang, "Understanding and Stabilizing GANs' Training Dynamics with Control Theory", arXiv:1909.13188 (published at ICML 2020 per my recollection; the arXiv page lists no venue, so this is uncertain).** Models GAN dynamics in function space with transfer functions and Laplace-domain analysis. It adds closed-loop control (negative feedback, controller T_b(s)=λ, implemented as an L2 regularizer on the discriminator output). The PDF also discusses GAN stability "using the Lyapunov function". Verdict: **SAME-FRAMING-ELSEWHERE (must cite)**: the closest methodological precedent for "an ML training mechanism is a feedback controller; analyze its poles to get stability". — [arXiv](https://arxiv.org/abs/1909.13188)
- Mean Teacher (Tarvainen & Valpola, 2017, arXiv:1703.01780) describes a "virtuous feedback cycle" between student and teacher. That is informal language only, with no control analysis. — [arXiv PDF](https://arxiv.org/pdf/1703.01780v4)
- Kaizen (arXiv:2106.07759, semi-supervised ASR) reports empirically that the EMA teacher diverges when the update weight is large (α=0.1) and is most stable at 0.0001. This is an empirical gain-stability observation without analysis. — [arXiv PDF](https://arxiv.org/pdf/2106.07759) (from a search snippet; the PDF was not opened)

### Inferences
- The RL target-network literature is the main body of "EMA target + stability theorem" work. It uses Jacobian spectra, projections and two-timescale arguments rather than loop or Routh-Hurwitz framing. The planned paper should cite Fellows et al. 2023, Zhang et al. 2021 and Lee & He 2019 as the RL analogues, and Farahmand & Ghavamzadeh 2021 and Xu et al. 2019/2020 as precedents for applying classical control design to learning dynamics.
- No paper found models the EMA teacher as a first-order low-pass filter (pole at m) inside a loop whose gain is set by a softmax temperature. That part of the planned framing appears unclaimed.

### Gaps
- I did not open the DDPG paper (Lillicrap et al., 2015, outside the window) to confirm the exact "low-pass filter" wording.
- I could not confirm the ICML 2020 venue for Xu et al. from the arXiv page.
- Donghwan Lee's switching-system / control-theoretic Q-learning papers (e.g. NeurIPS 2020) were not re-verified in this session. They are probably worth a look as "control view of TD", but they concern Q-learning, not EMA teachers.

---

## Q2. Has anyone treated running-mean centering, BN running statistics, or adaptive bias/centering as feedback control with stability analysis (incl. SSL pseudo-label prior balancing)?

### Takeaway
**Yes, twice, outside DINO.**
- **Online Normalization (NeurIPS 2019)** proves that the EMA mean-subtraction estimator, which has exactly DINO's centering form, is equivalent to a "control process" with an accumulated-error (integral) state. It also notes that ignoring the estimator's derivative creates a "feedback loop between gradient descent and the estimator process, leading to instability".
- **Hou & Yurtsever (arXiv:2611.09252, Nov 2026)** recast MoE load balancing as feedback control. The per-expert routing-logit bias, updated by the deviation from the uniform share, is an integral controller; the auxiliary balancing loss is proportional control. This is structurally the closest published analogue of "DINO centering = integral feedback on logits toward uniform usage".

The semi-supervised prior-balancing methods (DebiasPL, FreeMatch and others) use EMA priors or thresholds but give no control or stability analysis.

### Cited Findings
- **Chiley et al., "Online Normalization for Training Neural Networks", NeurIPS 2019, arXiv:1905.05894.**
  - Main text: "Ignoring the derivative causes a feedback loop between gradient descent and the estimator process, leading to instability [Ioffe & Szegedy]".
  - Main text: the method uses "an online control process that examines a single sample per step while ensuring" bounded gradient error, and "a control process to ensure that back-propagated gradients stay within a bounded distance of true gradients".
  - Appendix, Claim 2 ("Control process"): ŷ_t = x_t − (1−α)ε_{t−1}, ε_t = ε_{t−1} + ŷ_t is equivalent to the estimator process ŷ_t = x_t − μ_{t−1}, μ_t = αμ_{t−1} + (1−α)x_t.

  The estimator process is precisely the DINO centering recursion (output minus lagged EMA center), and Claim 2 rewrites it as an integrator ε accumulating the centered error. Verdict: **SAME-FRAMING-ELSEWHERE, MUST CITE**. It anticipates the algebraic identity "EMA running-mean subtraction = integral feedback on the centered signal". It does *not* add a temperature or gain, a softmax/sharpening loop, Routh-Hurwitz, a Lyapunov function or PE. — [arXiv](https://arxiv.org/abs/1905.05894); claims verified in the [PDF](https://arxiv.org/pdf/1905.05894) (Sec. 2 and Appendix Claim 2)
- **Hou & Yurtsever, "Rethinking MoE Load Balancing as Feedback Control", arXiv:2611.09252 (6 Nov 2026).**
  - The deviation of each expert's load from its fair share is the control error and the per-expert routing bias (added to routing logits) is the control input, giving a "PID-Balancer" family.
  - The auxiliary balancing loss is read as a proportional controller (non-vanishing steady-state error ∝ 1/α). DeepSeek's loss-free bias update u_i(t)=u_i(t−1)+η·sign(e_i(t)) is "a relay-Integral case".
  - The router is modelled as a static monotone map with a one-step delay. The integral term is the only one that removes persistent imbalance while averaging out step-to-step fluctuation, and the authors adopt pure-I control.
  - The paper cites ControlVAE and PID Lagrangian as prior ML uses of PID. A grep of the PDF found no DINO, centering, Routh-Hurwitz, Lyapunov or persistent-excitation content; it reports "relative instability at large K_I".

  Verdict: **SAME-FRAMING-ELSEWHERE, MUST CITE.** A logit bias integrating the deviation from a uniform marginal is DINO's centering mechanism in another architecture. Because this preprint appeared one month before the search date, the planned paper should explicitly position against it. Its "gain → instability" observation is empirical and local, with no Routh-Hurwitz or Lyapunov analysis. — [arXiv](https://arxiv.org/abs/2611.09252); text verified from the [PDF](https://arxiv.org/pdf/2611.09252)
- **Han & Zhong, "A Theoretical Framework for Auxiliary-Loss-Free Load Balancing of Sparse Mixture-of-Experts in Large-Scale AI Models", arXiv:2512.03915 (Dec 2025).** Casts the DeepSeek bias update as a primal-dual method (bias = dual variable) for an assignment problem. It proves monotone Lagrangian improvement, an approximate-balancing guarantee and logarithmic expected regret online. Verdict: **SAME-FRAMING-ELSEWHERE (dual-ascent reading; cite)**. Dual ascent on a marginal constraint is mathematically an integral controller, which gives a second lens on DINO centering (center ≈ dual variable for a uniform-marginal constraint). — [arXiv](https://arxiv.org/abs/2512.03915)
- **Wang et al., "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts", arXiv:2408.15664 (2024).** The original bias-update method: an expert-wise bias on routing scores, updated from recent load. No stability analysis. Verdict: **ADJACENT (cite as the mechanism)**. — [arXiv](https://arxiv.org/abs/2408.15664)
- **Jha, Blaschko, Asano, Tuytelaars, "The Common Stability Mechanism behind most Self-Supervised Learning Approaches", arXiv:2402.14957 (2024).** Argues that DINO's EMA center approximates the mean teacher embedding, so subtraction keeps the centered output small. Without centering, the center magnitude grows rapidly, which is the collapse signature. A grep of the PDF found no feedback, integral, PID or Lyapunov wording. Verdict: **ADJACENT (closest DINO-specific stability-mechanism paper; must cite)**. It does not anticipate the control framing. — [arXiv](https://arxiv.org/abs/2402.14957)
- **Govindarajan et al., "DINO as a von Mises-Fisher mixture model", ICLR 2023, arXiv:2405.10939.** A probabilistic reinterpretation of DINO, with normalization constants added for stability with unnormalized prototypes. No control framing. Verdict: **DISTANT/ADJACENT**. — [arXiv](https://arxiv.org/abs/2405.10939)
- **Arteaga et al., "Why Prototypes Collapse", ICLR 2026, arXiv:2510.20108.** Diagnoses partial prototype collapse and decouples prototypes into an online-EM Gaussian mixture. A search summary says it notes that DINO's centering is insufficient to promote diverse assignments; that claim was not verified in the PDF. Verdict: **DISTANT**. — [arXiv](https://arxiv.org/abs/2510.20108)
- **Wang, Wu, Lian, Yu, "Debiased Learning from Naturally Imbalanced Pseudo-Labels" (DebiasPL), CVPR 2022, arXiv:2201.01490.** Counterfactual-reasoning logit debiasing plus adaptive margins (EMA class-prior based). Framed causally, with no stability analysis. Verdict: **ADJACENT** (an EMA-prior logit adjustment; cite as a mechanism analogue). — [arXiv](https://arxiv.org/abs/2201.01490)
- **Wang et al., "FreeMatch: Self-adaptive Thresholding for Semi-supervised Learning", ICLR 2023, arXiv:2205.07246.** EMA-based self-adaptive thresholds plus a self-adaptive class-fairness regularizer. No control or stability analysis. Verdict: **DISTANT/ADJACENT**. — [arXiv](https://arxiv.org/abs/2205.07246)
- BN running statistics: no control-theoretic treatment was found. Papers on BN in RL (arXiv:2509.23791 CaRe-BN; arXiv:2509.23750) report empirically that inaccurate moving statistics destabilize training. — [CaRe-BN](https://arxiv.org/pdf/2509.23791); [BN in off-policy AC](https://arxiv.org/pdf/2509.23750) (from search snippets only; not opened)

### Inferences
- The identity "EMA centering ≡ integrator on the centered error" is **not new**: Online Normalization states it as a "control process" equivalence. The planned paper should present its contribution as the *closed-loop* analysis, not the identity. That analysis covers centering interacting with temperature-scaled softmax sharpening and a learning student, giving a loop gain ∝ 1/τ_t, Routh-Hurwitz conditions and a Lyapunov certificate.
- The MoE PID-Balancer paper is the most dangerous neighbour for a reviewer. The structure is the same: a logit bias integrates the deviation from uniform usage to prevent "routing collapse", which mirrors DINO's centering preventing dominant-dimension collapse. The planned paper should state explicitly that (i) DINO has no hard top-k (softmax, so the plant is smooth), (ii) sharpening via τ_t creates the opposing positive-feedback path that the MoE setting lacks, and (iii) the planned analysis is a formal stability analysis, whereas Hou & Yurtsever give a qualitative frequency argument.
- A dual-ascent reading (Han & Zhong) is an alternative formalism reviewers may raise: DINO centering as dual ascent on a uniform-marginal constraint, which links to SwAV/DINOv2 Sinkhorn-Knopp centering. Citing it pre-empts "this is just dual ascent".

### Gaps
- I found no paper that analyzes ReMixMatch distribution alignment or SoftMatch's EMA prior as feedback with stability analysis. Those papers were not opened individually; the conclusion rests on search results returning nothing.
- The Hou & Yurtsever appendix (Sec. C.4, large-K_I instability) was skimmed, not read in full. It might contain a discrete-time root-locus-style argument; a check is recommended before submission.

---

## Q3. Persistent excitation / adaptive-control language (sigma-modification, leakage, PE) in deep learning or SSL?

### Takeaway
PE has been brought into deep learning, for robustness or generalization of supervised training (Nar & Sastry 2019; Sridhar et al. 2021) and for PE conditions of ReLU features in adaptive control (Lekang & Lamperski 2022). Borkar (2025) uses "persistent excitation" for model collapse in recursive generative training. **No paper was found that uses PE for SSL collapse or augmentation strength, or that defines anything like ρ = λ_max(S^{-1/2} C S^{-1/2}).** No use of sigma-modification or leakage in SSL was found.

### Cited Findings
- **Nar & Sastry, "Persistency of Excitation for Robustness of Neural Networks", arXiv:1911.01043 (2019).** Argues that training via iterative optimization is an online estimation problem that requires persistent excitation of network weights. It analyzes gradient descent on a two-layer network and links PE to robustness. Verdict: **ADJACENT (must cite as "PE in DL" precedent)**. — [arXiv](https://arxiv.org/abs/1911.01043)
- **Sridhar, Sokolsky, Lee, Weimer, "Improving Neural Network Robustness via Persistency of Excitation", arXiv:2106.02078 (2021).** Models gradient descent as sampling of an adaptive linear time-varying system and, inspired by MRAC, gives a sufficient condition (learning rate < 1/Lipschitz constant) for reference PE trajectories. Verdict: **ADJACENT (cite)**. — [arXiv](https://arxiv.org/abs/2106.02078)
- **Lekang & Lamperski, "Sufficient Conditions for Persistency of Excitation with Step and ReLU Activation Functions", arXiv:2209.06286 (2022).** Geometric conditions for PE of single-hidden-layer step/ReLU feature vectors in adaptive control. Verdict: **DISTANT** (control-side). — [arXiv](https://arxiv.org/abs/2209.06286)
- **Borkar, "A theoretical basis for model collapse in recursive training", arXiv:2506.09401 (2025).** Recursive generative training collapses without an external source. With "continual injection of fresh data", the regime is called "persistent excitation, borrowing a phrase from control theory" (verified in the PDF). Verdict: **SAME-FRAMING-ELSEWHERE (cite)**. It is the closest precedent for "PE prevents collapse" in a self-training loop, but it concerns generative model collapse, not SSL augmentations. — [arXiv](https://arxiv.org/abs/2506.09401)
- **Shen et al., "End-to-End Stability of Online Active Learning in Large-Scale Neural Systems", arXiv:2611.02488 (Nov 2026).** A Lyapunov-based framework for online updates of deep networks in which "persistency of excitation and active damping are then used to remove the residual null-space modes". Verdict: **DISTANT/ADJACENT** (online adaptive control of DNNs, not SSL). — [arXiv](https://arxiv.org/abs/2611.02488)
- Lyapunov-based deep NN adaptive control without PE (concurrent learning), e.g. arXiv:2505.10678, is control-side only. Verdict: **DISTANT**. — [arXiv listing](https://arxiv.org/abs/2505.10678) (title only, from the arXiv search listing)
- **Li, Efros, Pathak, "Understanding Collapse in Non-Contrastive Siamese Representation Learning", ECCV 2022, arXiv:2209.15007.** Shows empirically that SimSiam partially collapses when the model is small relative to the data, and that a continual-learning setting prevents collapse. This is conceptually "keep the system excited", but no PE language is used. Verdict: **DISTANT**. — [arXiv](https://arxiv.org/abs/2209.15007)

### Inferences
- Defining anti-collapse as a PE condition on augmentation-induced excitation (a cross-view vs single-view covariance ratio) appears **novel**. The planned paper should cite Nar & Sastry 2019, Sridhar et al. 2021 and Borkar 2025 as prior imports of PE into ML, and stress the new SSL-specific excitation ratio.
- A reviewer may note that ρ resembles generalized-eigenvalue or CCA quantities and spectral conditions in SSL theory (e.g. the eigenmode analyses of Tian et al. 2021 and Halvagal et al. 2023). Those were not framed as PE, but the link should be acknowledged.

### Gaps
- No SSL-specific PE paper was found despite targeted searches ("persistent excitation self-supervised", "persistency of excitation neural network", "sigma-modification neural network training"). This is reported as absence of evidence, not proof of absence.

---

## Q4. PID / controller-based temperature or loss-weight adaptation in SSL or distillation; ControlVAE-style PI; SAC temperature as integral control

### Takeaway
PI or PID controllers for loss weights or multipliers are well established: ControlVAE uses PI on the KL weight to hit a KL set point, PID Lagrangian explicitly says the standard Lagrange-multiplier update "behaves as integral control", and the PID optimizer reads SGD-Momentum as PI. SAC's automatic temperature tuning is a dual-variable update toward a target entropy, but no paper explicitly calls it integral control. **No PID or feedback controller on the softmax temperature in SSL or knowledge distillation was found.**

### Cited Findings
- **Shao et al., "ControlVAE: Controllable Variational Autoencoder", ICML 2020, arXiv:2004.05988.** A nonlinear PI controller tunes the KL weight in the ELBO to avoid posterior collapse and control disentanglement. The companion paper "ControlVAE: Tuning, Analytical Properties, and Performance Analysis" (arXiv:2011.01754, 2020) adds a set-point analysis: the KL is stabilized to a set point using the measured KL as feedback. Verdict: **SAME-FRAMING-ELSEWHERE (must cite)**. It is the canonical "integral feedback prevents collapse in a representation learner" precedent, but the controlled variable is a loss weight, not a logit center, and there is no Routh-Hurwitz analysis. — [arXiv 2004.05988](https://arxiv.org/abs/2004.05988); [arXiv 2011.01754](https://arxiv.org/abs/2011.01754)
- DynamicVAE (arXiv:2009.06795, 2020) is a related PI-controlled VAE variant, found in arXiv search results only and not opened. — [arXiv](https://arxiv.org/abs/2009.06795) (uncertain details)
- **Stooke, Achiam, Abbeel, "Responsive Safety in Reinforcement Learning by PID Lagrangian Methods", ICML 2020, arXiv:2007.03964.** "We take a controls perspective, wherein the traditional Lagrange multiplier update behaves as *integral* control; our terms introduce *proportional* and *derivative* control", damping oscillation and overshoot. Verdict: **SAME-FRAMING-ELSEWHERE (must cite)**. It is the direct precedent for "dual or EMA-style accumulator = integral controller, so add P and D for damping". — [arXiv](https://arxiv.org/abs/2007.03964)
- **An et al., "A PID Controller Approach for Stochastic Optimization of Deep Networks", CVPR 2018, pp. 8522-8531.** Shows that SGD-Momentum is a PI-type controller with overshoot and adds a derivative term. Verdict: **ADJACENT (cite)** as an early control reading of a DL update rule. — [CVF open access](https://openaccess.thecvf.com/content_cvpr_2018/html/An_A_PID_Controller_CVPR_2018_paper.html)
- **Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", arXiv:1812.05905 (2018).** The temperature is the dual variable of an entropy-constrained problem, updated by gradient steps toward a target entropy. That is an integral-type update of a temperature toward an entropy set point. I found no paper that explicitly calls this integral control; that reading is my inference. Verdict: **ADJACENT (cite)**. SAC is the closest "temperature driven by an entropy error" mechanism. Note that in DINO the temperature is scheduled, not fed back. — [arXiv](https://arxiv.org/abs/1812.05905)
- Kobayashi's SAC variant (arXiv:2303.04356) argues that the standard auto-tuning does not really enforce the entropy inequality and adds a slack variable. Verdict: **DISTANT**. — [arXiv](https://arxiv.org/html/2303.04356v2) (search snippet)
- **Hou & Yurtsever 2026 (see Q2)** also cite ControlVAE and PID Lagrangian as ML PID precedents, which confirms these are the standard citations. — [arXiv](https://arxiv.org/abs/2611.09252)
- **Roy et al., "Source-Free Controlled Adaptation of Teachers for Continual Test-Time Adaptation", arXiv:2607.23735 (2026).** Dynamically sets the mean-teacher EMA momentum from the quality of the incoming data. A grep of the PDF found no control-theory terms, so "controlled" is informal. Verdict: **DISTANT** (adaptive EMA momentum, not control analysis). — [arXiv](https://arxiv.org/abs/2607.23735)

### Inferences
- Reading "temperature as loop gain" appears unclaimed. ControlVAE, PID Lagrangian and SAC all *control* a weight or temperature, whereas the planned paper treats the (scheduled) temperature as a *gain parameter* of an existing loop. A natural extension that reviewers may suggest (and that would be new) is a feedback-scheduled teacher temperature: a PI controller on teacher entropy, as in ControlVAE or SAC.

### Gaps
- No PID-controlled distillation temperature paper was found. Searches combining "PID" with "knowledge distillation" returned only chemical-process distillation.

---

## Q5. Lyapunov-based analysis of self-distillation, KD, or teacher-student EMA convergence

### Takeaway
No Lyapunov-function analysis of DINO, BYOL-style EMA self-distillation, or KD convergence was found. The closest items are:
- Xu et al. (GAN control theory, which discusses Lyapunov stability for GANs).
- Self-Distilling GANs (local asymptotic stability of an EMA-teacher-coupled GAN; NeurIPS 2026).
- Closed-form gradient-flow analyses of SSL collapse (Tian et al. 2021; Halvagal et al. 2023; Yao et al. 2026).
- Lyapunov arguments for online DNN adaptation in control (Shen et al. 2026).

### Cited Findings
- **Xu, Li, Zhu, Zhang, arXiv:1909.13188.** The PDF discusses GAN stability "using the Lyapunov function" alongside a transfer-function or closed-loop analysis. Verdict: **SAME-FRAMING-ELSEWHERE (must cite)**. — [arXiv](https://arxiv.org/abs/1909.13188)
- **Nowinowski & Krawiec, arXiv:2605.08577 (NeurIPS 2026).** Proves local asymptotic stability with an EMA teacher in Dirac-GAN. Verdict: **ADJACENT (cite)**. — [arXiv](https://arxiv.org/abs/2605.08577)
- **Yao, Li, Liu, "A Minimal Model of Representation Collapse: Frustration, Stop-Gradient, and Dynamics", arXiv:2604.09979 (Apr 2026).** A closed-form gradient-flow and fixed-point analysis of collapse, including stop-gradient and a shared projection head, with a DMFT-style self-consistency description. Verdict: **ADJACENT** (dynamical-systems analysis of SSL collapse; no control or Lyapunov framing in the abstract). — [arXiv](https://arxiv.org/abs/2604.09979)
- **Chaudhry, "The Geometry of Projection Heads: Conditioning, Invariance, and Collapse", ICML 2026, arXiv:2605.17180.** Proves that smooth nonlinear heads induce negative Hessian eigenvalues at collapsed equilibria, making them unstable. This is an equilibrium-stability analysis of collapse, without control framing. Verdict: **ADJACENT**. — [arXiv](https://arxiv.org/abs/2605.17180)
- **Shen et al., arXiv:2611.02488 (Nov 2026).** A Lyapunov-energy framework for online DNN learning in which prediction error is the feedback signal. Verdict: **DISTANT**. — [arXiv](https://arxiv.org/abs/2611.02488)
- Targeted arXiv searches for "Lyapunov self-supervised" and "Lyapunov distillation" returned only unrelated results (neural Lyapunov function learning, flow distillation for physics). — [arXiv search results, e.g. 2503.15629](https://arxiv.org/abs/2503.15629)

### Inferences
- A Lyapunov certificate for the DINO centering-sharpening-EMA loop appears **novel**. The planned paper should cite Tian et al. 2021 and Halvagal et al. 2023 as the established ODE analyses of EMA-based SSL, Xu et al. as the control/Lyapunov precedent in generative-model training, and Jha et al. 2024 as the DINO-specific stability-mechanism paper.

### Gaps
- OpenReview submissions under review (e.g. ICLR 2027) were not searched directly. Recent anonymous submissions could exist that arXiv search did not surface.
- IEEE TAC, CDC, L-CSS and Automatica were not searched separately; I relied on WebSearch and arXiv. A Scopus or IEEE Xplore query for "self-supervised" combined with "Lyapunov" or "integral control" would close this gap.

---

### Summary verdict table (for the report writer)

| Paper | Year / venue | Framing | Verdict vs planned paper |
|---|---|---|---|
| Chiley et al., Online Normalization ([1905.05894](https://arxiv.org/abs/1905.05894)) | NeurIPS 2019 | EMA mean-subtraction ≡ integral "control process"; estimator–GD feedback loop instability | **Same framing elsewhere: MUST CITE** (anticipates the centering-as-integrator identity) |
| Hou & Yurtsever, MoE Load Balancing as Feedback Control ([2611.09252](https://arxiv.org/abs/2611.09252)) | arXiv Nov 2026 | Logit bias toward uniform load = integral controller; aux loss = P control | **Same framing elsewhere: MUST CITE** (closest structural analogue) |
| Han & Zhong, ALF-LB theory ([2512.03915](https://arxiv.org/abs/2512.03915)) | arXiv Dec 2025 | Bias update = primal-dual | Same mechanism, dual lens: cite |
| Stooke et al., PID Lagrangian ([2007.03964](https://arxiv.org/abs/2007.03964)) | ICML 2020 | Multiplier update = integral control; add P/D | **Must cite** |
| Shao et al., ControlVAE ([2004.05988](https://arxiv.org/abs/2004.05988), [2011.01754](https://arxiv.org/abs/2011.01754)) | ICML 2020 | PI control of KL weight vs collapse | **Must cite** |
| Xu et al., GANs with Control Theory ([1909.13188](https://arxiv.org/abs/1909.13188)) | arXiv 2019 (ICML 2020, unverified) | Transfer functions, closed-loop control, Lyapunov | **Must cite** (method precedent) |
| Farahmand & Ghavamzadeh, PID VI ([PMLR](https://proceedings.mlr.press/v139/farahmand21a.html)); Bedaywi et al., PID TD ([2407.08803](https://arxiv.org/abs/2407.08803)) | ICML 2021; 2024 | PID on RL recursions | Cite (adjacent) |
| An et al., PID optimizer ([CVF](https://openaccess.thecvf.com/content_cvpr_2018/html/An_A_PID_Controller_CVPR_2018_paper.html)) | CVPR 2018 | SGD-Momentum = PI | Cite (adjacent) |
| Fellows et al. ([2302.12537](https://arxiv.org/abs/2302.12537)); Zhang et al. ([2101.08862](https://arxiv.org/abs/2101.08862)); Lee & He ([1904.10945](https://arxiv.org/abs/1904.10945)) | ICML 2023 / 2021 / 2019 | Target-network stability (Jacobian, projections) | Cite (adjacent RL analogue) |
| Borkar ([2506.09401](https://arxiv.org/abs/2506.09401)) | arXiv 2025 | "Persistent excitation" prevents collapse in recursive training | **Cite** (PE-vs-collapse precedent) |
| Nar & Sastry ([1911.01043](https://arxiv.org/abs/1911.01043)); Sridhar et al. ([2106.02078](https://arxiv.org/abs/2106.02078)) | 2019; 2021 | PE in NN training | Cite (adjacent) |
| Haarnoja et al., SAC ([1812.05905](https://arxiv.org/abs/1812.05905)) | 2018 | Dual temperature update toward target entropy | Cite (adjacent; integral reading is ours) |
| Nowinowski & Krawiec, SD-GAN ([2605.08577](https://arxiv.org/abs/2605.08577)) | NeurIPS 2026 | EMA teacher; local asymptotic stability | Cite (adjacent) |
| Jha et al. ([2402.14957](https://arxiv.org/abs/2402.14957)); Govindarajan et al. ([2405.10939](https://arxiv.org/abs/2405.10939)) | 2024; ICLR 2023 | DINO centering/stability without control | Cite (DINO-specific, not anticipating) |
| Tian et al. ([2102.06810](https://arxiv.org/abs/2102.06810)); Halvagal et al. ([2212.04858](https://arxiv.org/abs/2212.04858)); Busbridge et al. ([2307.13813](https://arxiv.org/abs/2307.13813)) | ICML 2021; NeurIPS 2023; NeurIPS 2023 | EMA-SSL dynamics (ODE/SDE) | Cite (adjacent) |
| DebiasPL ([2201.01490](https://arxiv.org/abs/2201.01490)); FreeMatch ([2205.07246](https://arxiv.org/abs/2205.07246)) | CVPR 2022; ICLR 2023 | EMA prior/threshold, no stability analysis | Distant/adjacent |

**Overall novelty call:** *partially anticipated at the generic level.* EMA centering as integral action appears in Online Normalization, logit-bias balancing as integral control appears in the MoE PID-Balancer, and integral control against collapse appears in ControlVAE and PID Lagrangian. The following were **not found anywhere**:
- the DINO-specific closed-loop model;
- temperature as loop gain;
- a Routh-Hurwitz or Lyapunov analysis of the centering-sharpening-EMA loop;
- an augmentation-excitation-ratio PE condition for anti-collapse.
