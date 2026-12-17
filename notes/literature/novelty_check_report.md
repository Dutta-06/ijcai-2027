# DINO stability paper clears novelty, with conditions

No paper from 2019 to December 2026 models DINO's centering, sharpening and EMA teacher as one closed loop. None treats the teacher temperature as a loop gain, applies Routh–Hurwitz or a Lyapunov function to that loop, or couples the centering momentum m to the teacher EMA rate β. The DINO-specific core of the planned IJCAI 2027 paper therefore stands as new. Almost every ingredient underneath it, however, has a published ancestor, and three of the paper's natural headline phrasings are already taken:

- **The cross-view/single-view eigenvalue criterion is Tian, Chen & Ganguli's 2021 Σ_dΣ_s⁻¹ result**, which predicts collapse in linear BYOL.
- **"EMA mean-subtraction is an integrator" is Online Normalization's 2019 Claim 2.**
- **"First Lyapunov/linearization analysis of EMA self-distillation" is pre-empted** by Tian 2021, Ponce et al. (ICLR 2026) and PEIRA (NeurIPS 2026).

Claim (3), the m–β coupling, is the cleanest novelty, and DINO's own centering-momentum ablation offers a free external check that the paper passes. Claims (1), (2), (4) and (5) are partially anticipated. Claim (5) carries the largest reviewer risk, because the planned paper and the literature mean different things by "partial prototype collapse". The newest dangerous neighbour is a November 2026 preprint that already reads a logit bias pushing toward uniform usage as an integral controller in mixture-of-experts routing. All "not found" verdicts rest on keyword searches, not on citation-graph sweeps, so the paper should say "to our knowledge" and close the gaps listed at the end before submission.

Verification codes used throughout keep each paper's status as stated in the research notes:
- **F**: the full text was downloaded or grepped.
- **A**: the arXiv abstract, HTML or proceedings page was opened.
- **S**: the paper was seen only in search results or snippets.
- **U**: from background knowledge, not re-checked.

Where notes disagree, both codes are given.

## Per-claim verdicts

| # | Planned claim | Verdict | Closest prior work (verification) | What prior work shows | What stays new |
|---|---|---|---|---|---|
| 1 | Control-theoretic analysis of DINO centering + sharpening: centering as integral feedback, τ_t as loop gain, Routh–Hurwitz, global Lyapunov function, rate that vanishes linearly in the margin | **Partially anticipated (generic framing); novel for DINO** | Chiley et al., "Online Normalization for Training Neural Networks", NeurIPS 2019, [arXiv 1905.05894](https://arxiv.org/abs/1905.05894) (F). Hou & Yurtsever, "Rethinking MoE Load Balancing as Feedback Control", [arXiv 2611.09252](https://arxiv.org/abs/2611.09252), Nov 2026 (F). Shao et al., "ControlVAE", ICML 2020, [arXiv 2004.05988](https://arxiv.org/abs/2004.05988) (A/S). Stooke, Achiam & Abbeel, "Responsive Safety in RL by PID Lagrangian Methods", ICML 2020, [arXiv 2007.03964](https://arxiv.org/abs/2007.03964) (A). Xu, Li, Zhu & Zhang, "Understanding and Stabilizing GANs' Training Dynamics with Control Theory", [arXiv 1909.13188](https://arxiv.org/abs/1909.13188) (F; ICML 2020 venue unverified). Tian, Chen & Ganguli, ICML 2021, [arXiv 2102.06810](https://arxiv.org/abs/2102.06810) (F). Ponce, Terver, Hebert & Arbel, "Dual Perspectives on Non-Contrastive SSL", ICLR 2026, [arXiv 2507.01028](https://arxiv.org/abs/2507.01028) (F). Arbel, Terver & Ponce, "PEIRA", NeurIPS 2026, [arXiv 2605.17671](https://arxiv.org/abs/2605.17671) (F) | Online Normalization: EMA mean-subtraction is an integral "control process". Hou & Yurtsever: a logit bias that integrates the deviation from uniform load is an integral controller. ControlVAE and PID Lagrangian: PI/integral control against collapse. Xu et al.: transfer functions plus Lyapunov for GANs. Tian, Ponce and PEIRA: Lyapunov and Jacobian-eigenvalue stability for linear SG/EMA SSL | The closed DINO loop (EMA center, softmax, τ_s and τ_t, EMA teacher). τ_t as a gain. Routh–Hurwitz conditions in both EMA rates. A Lyapunov certificate for the centering recursion |
| 2 | Uniform collapse stable iff τ_t > ρ_max·τ_s, with ρ_max = λ_max(S^{-1/2}CS^{-1/2}); explains τ_t warm-up | **Partially anticipated (quantity and form); novel as a DINO threshold** | Tian et al. 2021, App. D (F). Ziyin, Lubana, Ueda & Tanaka, "What shapes the loss landscape of self-supervised learning?", ICLR 2023, [arXiv 2210.00638](https://arxiv.org/abs/2210.00638) (F). PEIRA 2026 (F). Ponce et al. 2026, Prop. 4.11 (F). Rose, Gurewitz & Fox, deterministic annealing, PRL 65, 945 (1990), [APS](https://link.aps.org/doi/10.1103/PhysRevLett.65.945) (S; pre-2019). Caron et al., DINO, ICCV 2021, [arXiv 2104.14294](https://arxiv.org/abs/2104.14294) (F) | Top eigenmodes of Σ_dΣ_s⁻¹ decide non-collapse. With no predictor, collapse is stable when all of its eigenvalues are below 1. Ziyin et al.: collapse is decided by stability of the origin under a Σ^{-1/2}BΣ^{-1/2} criterion. PEIRA: canonical-correlation threshold c² ≥ 4λ. Deterministic annealing: the critical temperature is 2λ_max of a covariance. DINO: τ_t > 0.06 collapses to loss ln K | The τ_t/τ_s threshold in a softmax–centering–EMA loop. The mechanistic reading of warm-up |
| 3 | Centering momentum m coupled to teacher EMA rate β: 1−m > (1−β)(τ_s/τ_t − 1), boundary m* = 1−(1−β)(γ−1); 16/16 pre-registered runs | **Novel** (empirical precedent only) | DINO App. D centering ablation (F). Busbridge et al., "How to Scale Your EMA", NeurIPS 2023, [arXiv 2307.13813](https://arxiv.org/abs/2307.13813) (S/A) | DINO: m ∈ {0, 0.9, 0.99} trains, m = 0.999 "collapses", with no mechanism given. Busbridge et al.: a scaling rule for the teacher EMA versus batch size only | The coupling condition, the boundary and its validation. No paper analyses m theoretically |
| 4 | Critical slowing down: escape time from the uniform state diverges as τ_t approaches the threshold (3, 6, 20, 31, >40 epochs) | **Partially anticipated (phenomenon); new DINO measurement** | Simon et al., "On the Stepwise Nature of Self-Supervised Learning", ICML 2023, [arXiv 2303.15438](https://arxiv.org/abs/2303.15438) (F). Ziyin et al. 2023 (F). Saad & Solla 1995 (U) | Escape time τ_j ≈ −log(ε/\|s_j(0)\|)/4γ_j, so it diverges as the unstable rate goes to 0. "The learning time scale for the collapsing dimension is divergent at the critical point" | Escape times measured against a τ_t-dependent margin in DINO. Warm-up read as fast escape at low τ_t |
| 5 | Past the centering boundary, training settles in partial prototype collapse, linked to the documented failure mode | **Partially anticipated, with a definition mismatch** | Govindarajan, Sidén, Roll & Lindsten, "On Partial Prototype Collapse in the DINO Family", BMVC 2024, [arXiv 2410.14060](https://arxiv.org/abs/2410.14060) (A/HTML). Arteaga et al., "Why Prototypes Collapse", ICLR 2026, [arXiv 2510.20108](https://arxiv.org/abs/2510.20108) (A/HTML, appendix unread) | Partial collapse means near-duplicate prototype *weights* (cosine distance < 0.025). It arises at default, stable settings and is blamed on a regularizer "shortcut" or on joint encoder–prototype optimization. Neither paper links it to m, β or τ | A dynamically induced, usage-level partial collapse past a stability boundary, and the progression from partial to dominant collapse |
| 6 | Positioning against closest methodological neighbours | — | Tian 2021; Ponce 2026; PEIRA 2026; Online Normalization 2019; Hou & Yurtsever 2026; Jha et al. 2024; Kittler et al. 2026; Govindarajan et al. 2023/2024; Zhuo et al. 2023 | See the must-cite table below | A unifying statement: DINO's threshold reduces to the Tian/Ziyin/PEIRA quantity |

## Centering as integral feedback is published; DINO's closed loop is not

The DINO paper explains centering and sharpening only qualitatively. Its Section 5.3 says centering "encourages collapse to the uniform distribution, while the sharpening has the opposite effect", and that balancing the two "is sufficient to avoid collapse in presence of a momentum teacher". The supporting evidence is entropy and KL curves, not equilibrium analysis ([DINO](https://arxiv.org/abs/2104.14294)).

Every later DINO-specific theory paper reads centering **statically**:
- **Kittler, Atito & Awais (May 2026)** derive batch centering as a Jensen-bound approximation to inverse-prior normalization and mention the momentum teacher only "for the sake of stability" ([arXiv 2605.11870](https://arxiv.org/abs/2605.11870), F).
- **Govindarajan et al. (BMVC 2024)** show that probability centering equals one Sinkhorn–Knopp iteration with a moving-average estimate ([arXiv 2410.14060](https://arxiv.org/abs/2410.14060), A).
- **The vMF paper** treats exp(c/τ_t) as a prior estimate ([arXiv 2405.10939](https://arxiv.org/abs/2405.10939), A).
- **Zhuo et al. (ICLR 2023)** fold DINO's centering into a rank-differential asymmetry argument ([arXiv 2303.02387](https://arxiv.org/abs/2303.02387), A).
- **Jha, Blaschko, Asano & Tuytelaars (2024)** come closest mechanistically. In a low-temperature limit they argue that the gradient approximately equals the residual after subtracting the EMA center, so features "do not move towards any certain direction". They use "stability" loosely: there is no linearization, threshold or Lyapunov function ([arXiv 2402.14957](https://arxiv.org/abs/2402.14957), F).

SimDINO (ICML 2025) states the open problem the planned paper answers. In its words, the mechanism "is not clear and involves a careful interaction between the centering vector and temperature scaling" ([arXiv 2502.10385](https://arxiv.org/abs/2502.10385), F; one note lists ICML 2025/PMLR v267, another says the venue is unverified on arXiv).

The generic control reading is not new.
- **Online Normalization's appendix Claim 2** proves that the estimator ŷ_t = x_t − μ_{t−1}, μ_t = αμ_{t−1} + (1−α)x_t, is equivalent to a "control process" with an accumulated-error state ε_t = ε_{t−1} + ŷ_t. That estimator is exactly DINO's centering recursion. The main text also warns that ignoring the estimator's derivative creates "a feedback loop between gradient descent and the estimator process, leading to instability" ([arXiv 1905.05894](https://arxiv.org/abs/1905.05894), F).
- **Hou & Yurtsever (6 Nov 2026)** read a per-expert routing-logit bias, updated from the deviation from fair share, as integral control. They read the auxiliary balancing loss as proportional control, report "relative instability at large K_I", and adopt pure-I control. A grep of their PDF found no DINO, centering, Routh–Hurwitz, Lyapunov or persistent-excitation content ([arXiv 2611.09252](https://arxiv.org/abs/2611.09252), F; appendix C.4 only skimmed).
- **ControlVAE** uses PI control of a loss weight against posterior collapse ([arXiv 2004.05988](https://arxiv.org/abs/2004.05988)).
- **PID Lagrangian** states that the Lagrange-multiplier update "behaves as integral control" ([arXiv 2007.03964](https://arxiv.org/abs/2007.03964)).
- **Han & Zhong** give the dual-ascent reading of the same bias update ([arXiv 2512.03915](https://arxiv.org/abs/2512.03915), A). Reviewers may raise this as "it's just dual ascent on a uniform-marginal constraint".

Lyapunov and Jacobian tools for EMA self-distillation are also taken, in linear settings.
- **Tian et al. 2021** prove collapse without stop-gradient using V(w) = ½‖w‖² ([arXiv 2102.06810](https://arxiv.org/abs/2102.06810), F).
- **Ponce et al.** prove that SG/EMA equilibria are "in general, asymptotically stable" by Jacobian eigenvalues, a result that holds "even in the case where α = 1", so it carries no EMA-rate threshold ([arXiv 2507.01028](https://arxiv.org/abs/2507.01028), F).
- **PEIRA** gives an explicit Lyapunov function for the stop-gradient flow. It states, "We leave a convergence and stability analysis of EMA dynamics to future work" ([arXiv 2605.17671](https://arxiv.org/abs/2605.17671), F).

PEIRA's sentence is the planned paper's opening: the EMA *center* and the EMA-rate-dependent Routh–Hurwitz window are exactly what these papers leave out.

The "exponential rate vanishing linearly in the stability margin" sub-claim is standard behaviour for a Lyapunov bound near a simple bifurcation, and no source claims it for DINO. Present it as a consequence of the analysis, not as a separate contribution.

## ρ_max is Tian's Σ_dΣ_s⁻¹ in softmax clothing

The quantity in claim (2) is already in the literature.

Tian et al.'s Appendix D defines single-view Σ_s = E[x₁x₁ᵀ] and cross-view Σ_d = E[x₁x₂ᵀ]. It states that "the top eigenmodes of Σ_d[Σ_s]⁻¹ control the non-collapsed solutions", and that with no predictor, "the collapsed solution W = W_a = 0 is stable" when all those eigenvalues are below 1 ([arXiv 2102.06810](https://arxiv.org/abs/2102.06810), F). Σ_dΣ_s⁻¹ and Σ_s^{-1/2}Σ_dΣ_s^{-1/2} are related by a similarity transform, so **ρ_max has the same eigenvalues as Tian's matrix, under another name**. Tian's no-predictor result is a ρ < 1 ⇒ collapse-stable theorem for linear SimSiam/BYOL.

Three later papers make the same structure explicit:
- **Ziyin et al. (ICLR 2023)** frame collapse as "the local stability at the origin". Their criterion uses the eigendecomposition of Σ^{-1/2}BΣ^{-1/2}, and their augmentation-versus-data-variance condition makes subspace i collapse when ((1−α)/N)c_i ≥ a_i ([arXiv 2210.00638](https://arxiv.org/abs/2210.00638), F).
- **Ponce et al.** show that non-zero equilibria exist iff τ² − 4ρλ ≥ 0, with ρ the single-view moment and τ the cross-view moment ([arXiv 2507.01028](https://arxiv.org/abs/2507.01028), F).
- **PEIRA** admits canonical direction i only when c_i² ≥ 4λ ([arXiv 2605.17671](https://arxiv.org/abs/2605.17671), F).

**Jing et al. (ICLR 2022)** already established that strong augmentation drives collapse through an indefinite data-minus-augmentation matrix ([arXiv 2110.09348](https://arxiv.org/abs/2110.09348), F). That qualitative message is not new either.

Outside SSL, **deterministic annealing** has a critical temperature equal to **2λ_max** of the conditional covariance. Below it, the merged (uniform) cluster solution loses stability and splits ([Rose, Gurewitz & Fox, PRL 1990](https://link.aps.org/doi/10.1103/PhysRevLett.65.945), S; [Rose, Proc. IEEE 1998](https://www.ece.ucsb.edu/publications/rose/pubs/pub42-Proc11-98.pdf), S). This is structurally the closest analogue of "a critical temperature equal to the top eigenvalue destabilizes the uniform state". It predates the 2019 window but is still in active use in 2026 ([arXiv 2611.22000](https://arxiv.org/abs/2611.22000), A). Any reviewer who knows clustering will raise it.

What remains new is the threshold itself, **τ_t* = ρ_max·τ_s**. Here the student temperature, not weight decay or a predictor, sets the scale, and the result gives DINO's warm-up recipe a mechanism.

DINO only reports the phenomenon empirically. "A temperature lower than 0.06 is required to avoid collapse"; above it "the training loss consistently converges to ln(K)", which is the uniform-collapse signature; and higher temperatures do not collapse "if we start the training from a smaller value" ([arXiv 2104.14294](https://arxiv.org/abs/2104.14294), F). DINOv3 still needs a teacher-temperature warm-up "for the training to start properly", even after replacing centering with Sinkhorn–Knopp ([arXiv 2508.10104](https://arxiv.org/abs/2508.10104), F). The paper must therefore say whether its explanation extends to a Sinkhorn–Knopp teacher, which has no integral state.

The DINO numbers also imply a cheap test. With τ_s = 0.1 and a threshold near 0.06, the formula requires ρ_max ≈ 0.6 at initialization for ViT/ImageNet (this arithmetic is mine, not published). The warm-up explanation further requires ρ_max to rise during training. Measuring ρ_max at initialization and during training in a DINO run would turn the warm-up story from plausible into demonstrated.

If the paper calls ρ an "excitation ratio" or uses persistent-excitation language, cite the earlier imports of that term into machine learning. Nar & Sastry link persistent excitation to robustness ([arXiv 1911.01043](https://arxiv.org/abs/1911.01043), A). Borkar explicitly calls fresh-data injection that prevents model collapse "persistent excitation, borrowing a phrase from control theory" ([arXiv 2506.09401](https://arxiv.org/abs/2506.09401), F). No source uses persistent excitation for SSL collapse or augmentation.

## DINO's own m ablation lands on the predicted side

The only published centering-momentum ablation is DINO's Appendix D. Training "only collapses when the update is too slow, i.e., m = 0.999". The extracted k-NN top-1 values are 69.1, 69.7 and 69.4 for m = 0, 0.9 and 0.99, and about 0.1 (collapsed) for m = 0.999 ([arXiv 2104.14294](https://arxiv.org/abs/2104.14294), F; the table is garbled in text extraction).

DINO's defaults are teacher momentum β starting at 0.996 (cosine schedule to 1) and τ_s = 0.1, so 1−β = 0.004 early in training. The planned condition 1−m > (1−β)(τ_s/τ_t − 1) then gives:

| Active τ_t | γ = τ_s/τ_t | Boundary m* | m ≤ 0.99 | m = 0.999 |
|---|---|---|---|---|
| 0.04 (warm-up start) | 2.5 | **0.994** | stable | unstable |
| 0.07 (warm-up end) | 1.43 | **0.9983** | stable | unstable |

All four of DINO's outcomes fall on the predicted side for either τ_t. Because β follows a cosine schedule toward 1, the constraint is tightest early in training, the same regime where τ_t warm-up matters.

The research note that derived this check flags it as the note's own arithmetic. It should be checked against which τ_t was active in DINO's ablation runs. Two further cautions apply:
- **The check is weak.** The predicted boundary lies inside the untested interval (0.99, 0.999), so any boundary in that interval would pass. It is consistent evidence, not a sharp confirmation, and the pre-registered CIFAR-10 runs remain the paper's real test.
- **The collapse at m = 0.999 looks total.** DINO's m = 0.999 run sits near chance k-NN accuracy, which suggests total rather than partial collapse (my inference from the extracted ≈0.1 value). The paper should not cite that run as an instance of claim (5).

One more corollary is worth stating (also my inference). Busbridge et al.'s EMA scaling rule sets momentum ρ → ρ^κ when batch size grows by κ ([arXiv 2307.13813](https://arxiv.org/abs/2307.13813)). Applied to both m and β, it scales 1−m and 1−β by κ to first order, which leaves the coupled condition batch-size-invariant. That is a testable prediction connecting to the large-batch DINO collapse that Busbridge et al. reportedly call an open problem (snippet only).

## Slowing down and partial collapse are known; their DINO mechanism is not

Claim (4) is a quantitative instance of textbook critical slowing down, not a new phenomenon. Simon et al. derive, for linearized Barlow Twins, that a mode takes "τ_j ≈ −log(ε/|s_j(0)|)/4γ_j to escape a ball of small constant radius ε". That is the same escape-time-proportional-to-inverse-rate law the planned paper uses, with a kernel eigenvalue in place of a temperature margin ([arXiv 2303.15438](https://arxiv.org/abs/2303.15438), F). Ziyin et al. state that "the learning time scale for the collapsing dimension is divergent at the critical point". They also name the role of dynamics in collapse "a crucial future problem" ([arXiv 2210.00638](https://arxiv.org/abs/2210.00638), F). The classic plateau literature (Saad & Solla 1995; Fukumizu & Amari 2000) is the expected background citation, but its details were not re-verified (U).

No source sweeps DINO's τ_t finely or reports escape or onset times. The measured sequence of 3, 6, 20, 31 and >40 epochs is new data. The paper should fit it to log(1/δ₀)/margin, and show that the >40-epoch case is slow escape rather than a separate uniform attractor reached within the finite training budget.

Claim (5) needs the most care. Partial prototype collapse is well documented, but under a different definition.

Govindarajan et al. count a prototype as "unique" only if its cosine distance to every other prototype is at least ε = 0.025. On that measure, ViT-S/16 DINO keeps 1078 of 65,536 prototypes. They attribute the redundancy to a shortcut: a method "can achieve MLCD matching a prior distribution simply by manipulating the prototypes" ([arXiv 2410.14060](https://arxiv.org/abs/2410.14060), A/HTML). Arteaga et al. report DINO at 908 of 60,000 unique prototypes (1.5%), with about two-thirds collapsed after roughly 10 epochs. They trace this to "joint optimization of encoders and prototypes under a shared loss" ([arXiv 2510.20108](https://arxiv.org/abs/2510.20108), A/HTML; appendix unread). Neither paper sweeps m or β, or links the effect to temperature or feedback.

Three tensions follow:
- **Different measurement.** The literature measures *weight-level* redundancy. The planned paper's "10–20 of 4096 prototypes used" is *usage-level* concentration of assignments.
- **Different regime.** The documented collapse occurs **inside the stable region at DINO's default m = 0.9**. A boundary-crossing instability therefore cannot be "the" explanation of the documented failure mode.
- **Different scope.** A local analysis around the fully collapsed equilibria cannot capture weight redundancy at all.

The defensible framing is "a second, dynamically induced route to (usage-level) partial collapse". Report both metrics (unique prototypes at ε = 0.025 and the number of prototypes in use) on both sides of the boundary. The progression from partial to dominant collapse as m moves further past the boundary appears nowhere in the literature and is a genuine finding.

## Claims to avoid and reframings forced by the evidence

| Avoid | Why | Reframe as |
|---|---|---|
| "We identify the cross-view/single-view eigenvalue ratio that governs collapse" | Tian 2021 App. D (Σ_dΣ_s⁻¹); Ziyin 2023 (Σ^{-1/2}BΣ^{-1/2}); PEIRA 2026 (canonical correlations) | "DINO's uniform-collapse threshold reduces to the Tian/Ziyin quantity, now scaled by τ_s and acting through temperature, centering and EMA instead of a predictor" |
| "First Lyapunov / linearization analysis of EMA self-distillation" | Tian 2021 (V = ½‖w‖²); Ponce ICLR 2026 (Jacobian stability); PEIRA NeurIPS 2026 (explicit Lyapunov) | "First stability analysis of DINO's softmax–temperature–EMA-center loop; the EMA-rate dependence PEIRA leaves open" |
| "We show that EMA centering is integral feedback" | Online Normalization 2019, Claim 2; Hou & Yurtsever 2026 for logit biases | "Building on the known integrator identity, we analyse the *closed* loop it forms with temperature-scaled sharpening" |
| "Augmentation strength determines collapse" as a new insight | Jing 2022; Ziyin 2023; Tian 2021 | "A quantitative, temperature-calibrated threshold for DINO" |
| "Critical temperature equal to a top eigenvalue" as unprecedented | Deterministic annealing, T_c = 2λ_max (Rose 1990, 1998) | Acknowledge it as the classical analogue; stress the teacher–student and cross-view structure |
| "Critical slowing down discovered in SSL" | Simon 2023; Ziyin 2023; plateau theory | "Quantitative confirmation in DINO with τ_t as control parameter" |
| "Explains *the* documented partial prototype collapse" | The definitions differ, and the documented collapse occurs at stable defaults (Govindarajan 2024; Arteaga 2026) | "A second, instability-induced route to usage-level partial collapse" |
| "τ_t > ~0.07 is unstable early" (as in the brief) | DINO says >0.06 collapses from the start; 0.07 is fine after warm-up | Quote DINO's 0.06 threshold exactly |
| "Centering rules out collapse" | Local analysis covers full uniform/one-hot collapse only | State the scope: full collapse, not prototype redundancy |

## Must-cite papers

| Paper | Role in positioning | Verification |
|---|---|---|
| Caron et al., "Emerging Properties in Self-Supervised Vision Transformers", ICCV 2021, [arXiv 2104.14294](https://arxiv.org/abs/2104.14294) | Qualitative balance argument; τ_t = 0.06 threshold; m ablation | F |
| Tian, Chen & Ganguli, "Understanding Self-Supervised Learning Dynamics without Contrastive Pairs", ICML 2021, [arXiv 2102.06810](https://arxiv.org/abs/2102.06810) | Methodological ancestor; App. D Σ_dΣ_s⁻¹ criterion; Lyapunov in Thm 2 | F |
| Ponce, Terver, Hebert & Arbel, "Dual Perspectives on Non-Contrastive SSL", ICLR 2026, [arXiv 2507.01028](https://arxiv.org/abs/2507.01028) | Jacobian stability of SG/EMA equilibria; moment condition | F |
| Arbel, Terver & Ponce, "PEIRA", NeurIPS 2026 (camera-ready per arXiv), [arXiv 2605.17671](https://arxiv.org/abs/2605.17671) | Explicit Lyapunov; leaves EMA stability open | F |
| Ziyin, Lubana, Ueda & Tanaka, "What Shapes the Loss Landscape of SSL?", ICLR 2023, [arXiv 2210.00638](https://arxiv.org/abs/2210.00638) | Stability of the origin; whitened eigen-criterion; divergent timescale | F |
| Chiley et al., "Online Normalization for Training Neural Networks", NeurIPS 2019, [arXiv 1905.05894](https://arxiv.org/abs/1905.05894) | EMA mean-subtraction is an integrator | F |
| Hou & Yurtsever, "Rethinking MoE Load Balancing as Feedback Control", Nov 2026, [arXiv 2611.09252](https://arxiv.org/abs/2611.09252) | Closest structural analogue (integral logit bias toward uniform) | F (appendix C.4 skimmed) |
| Shao et al., "ControlVAE", ICML 2020, [arXiv 2004.05988](https://arxiv.org/abs/2004.05988) | PI control against collapse | A/S |
| Stooke, Achiam & Abbeel, "PID Lagrangian Methods", ICML 2020, [arXiv 2007.03964](https://arxiv.org/abs/2007.03964) | Multiplier update is integral control | A |
| Xu, Li, Zhu & Zhang, "Stabilizing GANs' Training Dynamics with Control Theory", [arXiv 1909.13188](https://arxiv.org/abs/1909.13188) | Closed-loop and Lyapunov analysis of a training mechanism | F (venue unverified) |
| Jha, Blaschko, Asano & Tuytelaars, "The Common Stability Mechanism behind most SSL Approaches", 2024, [arXiv 2402.14957](https://arxiv.org/abs/2402.14957) | Closest DINO-specific mechanism (center vector) | F |
| Kittler, Atito & Awais, "Information Theoretic Underpinning of SSL by Clustering", 2026, [arXiv 2605.11870](https://arxiv.org/abs/2605.11870) | Static Jensen reading of centering | F |
| Govindarajan et al., "DINO as a von Mises-Fisher Mixture Model", ICLR 2023, [arXiv 2405.10939](https://arxiv.org/abs/2405.10939) | Static prior reading of the center | A |
| Govindarajan et al., "On Partial Prototype Collapse in the DINO Family", BMVC 2024, [arXiv 2410.14060](https://arxiv.org/abs/2410.14060) | Centering is one Sinkhorn–Knopp step; partial collapse definition | A/HTML |
| Arteaga et al., "Why Prototypes Collapse", ICLR 2026, [arXiv 2510.20108](https://arxiv.org/abs/2510.20108) | Partial collapse via joint optimization | A/HTML |
| Zhuo, Wang, Ma & Wang, "Rank Differential Mechanism", ICLR 2023, [arXiv 2303.02387](https://arxiv.org/abs/2303.02387) | Only unified theory that includes DINO centering | A |
| Simon et al., "On the Stepwise Nature of SSL", ICML 2023, [arXiv 2303.15438](https://arxiv.org/abs/2303.15438) | Escape-time law | F |
| Rose, Gurewitz & Fox, PRL 1990, [APS](https://link.aps.org/doi/10.1103/PhysRevLett.65.945) | Deterministic annealing T_c = 2λ_max | S (pre-window) |
| Wu et al., "Simplifying DINO via Coding Rate Regularization", [arXiv 2502.10385](https://arxiv.org/abs/2502.10385) | States the open problem | F (venue conflicting in notes) |
| Busbridge et al., "How to Scale Your EMA", NeurIPS 2023, [arXiv 2307.13813](https://arxiv.org/abs/2307.13813) | EMA momentum theory; batch scaling of m and β | S/A |

Several papers are worth citing for completeness:
- Jing et al. 2022 ([2110.09348](https://arxiv.org/abs/2110.09348)) and Halvagal et al., NeurIPS 2023 ([2212.04858](https://arxiv.org/abs/2212.04858)).
- The RL target-network stability line: Fellows et al., ICML 2023 ([2302.12537](https://arxiv.org/abs/2302.12537)); Lee & He, ICML 2019 ([1904.10945](https://arxiv.org/abs/1904.10945)); Zhang et al., ICML 2021 ([2101.08862](https://arxiv.org/abs/2101.08862)).
- Han & Zhong 2025 ([2512.03915](https://arxiv.org/abs/2512.03915)).
- Self-Distilling GANs, NeurIPS 2026 ([2605.08577](https://arxiv.org/abs/2605.08577)), an EMA teacher with local asymptotic stability.
- DINOv2 ([2304.07193](https://arxiv.org/abs/2304.07193)) and DINOv3 ([2508.10104](https://arxiv.org/abs/2508.10104)), which replace centering with Sinkhorn–Knopp but keep τ_t warm-up.
- Persistent-excitation precedents, if that language is used: Nar & Sastry 2019 ([1911.01043](https://arxiv.org/abs/1911.01043)) and Borkar 2025 ([2506.09401](https://arxiv.org/abs/2506.09401)).

## Recommended positioning paragraph

> DINO prevents collapse by balancing two opposing operations, centering and sharpening, but this balance has so far been described only qualitatively (Caron et al., 2021) or reinterpreted statically: as prior normalization via a Jensen bound (Kittler et al., 2026), as one moving-average Sinkhorn–Knopp step (Govindarajan et al., 2024), as a von Mises–Fisher mixture prior (Govindarajan et al., 2023), as a rank-differential asymmetry (Zhuo et al., 2023), or as center-vector minimization (Jha et al., 2024). Recent work notes that the mechanism "is not clear and involves a careful interaction between the centering vector and temperature scaling" (Wu et al., 2025). Dynamical analyses of non-contrastive learning exist, but they treat linear predictor-based BYOL/SimSiam: Tian et al. (2021) show that the eigenmodes of the cross-view/single-view matrix Σ_dΣ_s⁻¹ decide whether collapse is stable, and Ponce et al. (2026) and Arbel et al. (2026) establish Jacobian and Lyapunov stability of stop-gradient/EMA equilibria, explicitly leaving EMA-rate-dependent stability open. Separately, the identity between EMA mean-subtraction and integral action is known (Chiley et al., 2019), and integral control of logit biases toward uniform usage has been proposed for mixture-of-experts routing (Hou & Yurtsever, 2026). To our knowledge, we give the first closed-loop stability analysis of DINO's softmax–centering–EMA system. In it, the EMA center acts as integral feedback, the teacher temperature sets the loop gain, and Routh–Hurwitz conditions and a global Lyapunov function make stability depend explicitly on both EMA rates and both temperatures. The uniform-collapse threshold reduces to the Tian et al. eigenvalue, scaled by the student temperature, which links DINO to the linear BYOL theory and to the classical critical temperature of deterministic annealing (Rose et al., 1990). The analysis yields a previously unreported coupling between centering momentum and teacher EMA rate, which we validate in pre-registered experiments and which agrees with DINO's own centering-momentum ablation.

## Remaining search gaps to close before submission

| Gap | Why it matters | How to close |
|---|---|---|
| OpenReview (ICLR 2027 and other current submissions) and October–December 2026 arXiv postings were weakly covered | A concurrent DINO stability paper is the main residual risk | arXiv full-text search ("centering" AND "Lyapunov" AND "DINO"; "teacher temperature" AND "stability"); OpenReview keyword search |
| No citation-graph sweep of DINO, Tian 2021 or Govindarajan 2024 | All "not found" verdicts come from keyword searches only | Semantic Scholar: papers citing both DINO and Tian 2021, 2025–2026 |
| Control venues (IEEE TAC, CDC, L-CSS, Automatica) not searched | A control-community treatment of self-distillation would be missed | IEEE Xplore/Scopus query: "self-supervised" with "Lyapunov" or "integral control" |
| Hou & Yurtsever appendix C.4 only skimmed | It might contain a root-locus-style gain-stability argument | Read the full appendix |
| Arteaga et al. appendix (including C.3) unread | It could mention centering or temperature as causes | Read the remaining third of the HTML or PDF |
| DINO tables garbled: per-τ_t k-NN values, the m = 0.999 entry, which τ_t was active in the m ablation, and the collapse type at m = 0.999 | Settles the strength of the claim (3) external check | Read the ICCV PDF tables directly; check the DINO repository configs |
| DINO GitHub issues (e.g. #43, large-batch collapse; center_momentum) not opened | Practitioner evidence on m, β and batch size | Read the issues |
| iBOT, EsViT and MSN appendices not read in full | Possible further centering-momentum ablations | Grep the full texts for center momentum |
| Tian 2021 Sec. 4 not fully checked for an explicit β-dependent stability condition | Would weaken the Routh–Hurwitz-in-EMA-rate novelty | Read Sec. 4 and the EMA table |
| Saad & Solla, Fukumizu & Amari (U) and Rose deterministic annealing (S) not re-verified | Citations must be exact | Open the publisher pages |
| Venues unverified or conflicting: Xu et al. (ICML 2020?), SimDINO (ICML 2025 per one note, unverified per another), Assran et al. hidden-prior paper (ICLR 2023 per one note, not shown on arXiv per another), Richemond, Littwin, Wen & Li, Bao | Bibliography accuracy | Check the proceedings sites |
| Not identified, possibly nonexistent as named: "WeMix", "On the stability-plasticity of EMA", "Unlocking DINO prototype utilization", "DINO without centering", "Understanding DINO" | The brief referenced them | Confirm with whoever supplied the names, or drop them |
| ReMixMatch distribution alignment and SoftMatch EMA prior not opened | Other EMA-prior logit adjustments that might have a stability analysis | Quick full-text check |

## Conclusion

The evidence moves the paper's centre of gravity. Its defensible novelty is not the eigenvalue criterion, the integrator identity or Lyapunov analysis of self-distillation as such. It is the **coupling**: how the EMA center, two temperatures and two EMA rates interact in one loop. That coupling is what produces the m–β boundary, which no one has written down, and the τ_s-scaled threshold that turns DINO's empirical 0.06 cut-off and warm-up recipe into consequences of a known eigenvalue. Framed as the DINO member of the Tian/Ziyin/PEIRA family rather than as a rival to it, the paper gains a unifying result instead of facing a priority dispute.

Two steps would most strengthen the submission. The first is to measure ρ_max during a real DINO run and show that it starts near 0.6 and rises; this tests the warm-up mechanism directly against DINO's published numbers. The second is to report both weight-level and usage-level prototype metrics, so that the partial-collapse finding becomes a clearly separate second route to a known failure mode rather than an overclaimed explanation of it.
