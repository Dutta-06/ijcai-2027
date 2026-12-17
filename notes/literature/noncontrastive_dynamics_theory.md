# Theory of learning dynamics and collapse in non-contrastive / EMA-teacher SSL (2019–2026): closest prior work for a Lyapunov/eigenvalue analysis of DINO centering + sharpening

Scope note: "Verified" means I opened the arXiv abstract page (or the proceedings page / full PDF) in this session and checked title, authors, date, and the venue string on the page. Closeness ratings are against the planned paper's tools: (a) linearization around collapsed equilibria, (b) eigenvalue / Routh–Hurwitz conditions involving the EMA rate, (c) Lyapunov function V = ½q‖z‖² + ½‖c‖² for the centering loop, (d) a cross-view vs single-view covariance ratio ρ = λ_max(S^{-1/2} C S^{-1/2}) that governs collapse. Rating scale: **anticipates** (already contains a result the paper might present as new), **overlaps in method** (same tools or same kind of conclusion, but a different architecture or collapse mode), **distant**.

Headline finding: **no paper I found gives a stability analysis of DINO's softmax + temperature + EMA-center loop.** The DINO-specific literature is empirical or interpretive (DINO paper ablations, vMF reinterpretation, partial prototype collapse, the low-temperature "center vector" argument of Jha et al.). However, **the ρ-type criterion is clearly anticipated in the linear BYOL/SimSiam setting**. Tian, Chen & Ganguli 2021, Appendix D, show that eigenmodes of Σ_d Σ_s^{-1} control non-collapse, and that without a predictor the collapsed solution is stable when all its eigenvalues are below 1. Ziyin et al. 2023 make collapse a question of whether the origin is stable, using the eigen-decomposition of Σ^{-1/2} B Σ^{-1/2}. PEIRA (NeurIPS 2026) states thresholds on canonical correlations. The paper must cite these and present ρ as a softmax/centering analogue of them, not as a new quantity. Lyapunov and Jacobian-eigenvalue tools have also been used before for linear SG/EMA dynamics: Tian et al. 2021 (V = ½‖w‖²), Ponce et al. (ICLR 2026, asymptotic stability of SG/EMA equilibria), PEIRA (an explicit Lyapunov function for the stop-gradient flow), and target-network TD analyses (Hurwitz/Jacobian).

---

## Q1. Tian, Chen & Ganguli 2021 (DirectPred) and the BYOL/SimSiam linear-dynamics line (DirectCopy, Tian 2022, Ponce 2026, PEIRA 2026, etc.)

### Takeaway
Tian et al. 2021 is the closest ancestor. It gives a linear ODE model with an explicit EMA rate β. It finds a collapsed fixed point with a basin of attraction, a weight-decay threshold η > τ²/(4(1+σ²)) above which collapse is the only stable point, and an appendix result: the eigenmodes of the cross-view/single-view matrix Σ_d Σ_s^{-1} decide whether non-collapsed solutions exist, and without a predictor the collapsed solution is stable when all those eigenvalues are below 1. That is essentially the ρ < 1 ⇒ collapse statement, for linear BYOL/SimSiam with no softmax and no centering. Ponce et al. (ICLR 2026) and PEIRA (NeurIPS 2026) bring Jacobian-eigenvalue and Lyapunov-function machinery to the same linear SG/EMA dynamics, so "Lyapunov + eigenvalue analysis of EMA self-distillation" cannot be claimed as new in general. Only the DINO-specific (softmax / temperature / centering) instantiation appears to be open.

### Cited Findings

**Tian, Chen, Ganguli — "Understanding self-supervised Learning Dynamics without Contrastive Pairs." ICML 2021 (PMLR 139; the PDF header says "Proceedings of the 38th International Conference on Machine Learning"), arXiv:2102.06810. Verified.** Closeness: **anticipates (for ρ) / overlaps in method (eigenvalue dynamics, EMA rate, Lyapunov)**.
- Setup (Lemma 1): a linear online net W, predictor W_p, and EMA target W_a, with gradient flow Ẇ_p = α_p(−W_p W (X+X′) + W_a X)Wᵀ − ηW_p, Ẇ = W_pᵀ(−W_p W(X+X′) + W_a X) − ηW, Ẇ_a = β(−W_a + W). X is the correlation of augmentation-averaged data and X′ is the augmentation covariance. In discrete time the EMA rate is αβ = 1 − γ_a (BYOL uses γ_a = 0.996) — [arXiv PDF](https://arxiv.org/pdf/2102.06810v4)
- Theorem 2: removing the stop-gradient (SimSiam case) gives collapse. The appendix proof explicitly "Construct[s] the following Lyapunov function V(w) := ½‖w‖²₂" and shows dV/dt = −wᵀH(t)w ≤ 0, so w → 0 — [arXiv PDF](https://arxiv.org/pdf/2102.06810v4)
- Theorem 3 (eigenspace alignment): d/dt[F, W_p] = −[F, W_p]K − K[F, W_p]. If λ_min(K(t)) ≥ λ_0 > 0, then ‖[F, W_p]‖_F ≤ e^{−2λ_0 t}‖[F(0), W_p(0)]‖_F, so the predictor aligns with F = W X Wᵀ — [arXiv PDF](https://arxiv.org/pdf/2102.06810v4)
- Decoupled per-eigenmode dynamics: ṗ_j = p_j²τ − (1+σ²)p_j − ηp_j. Here σ² is the isotropic augmentation strength and τ is the online/target ratio, which encodes the EMA. For 0 < η ≤ τ²/(4(1+σ²)) there are three fixed points: p*_{j0} = 0 (collapsed, stable), p*_{j−} (unstable), and p*_{j+} (stable, non-collapsed). The collapsed basin is p_j < p*_{j−}. For η > τ²/(4(1+σ²)) the only stable fixed point is the collapsed one ("collapse is unavoidable"). They also derive the exact integral s_j(t) = α_p^{-1}p_j²(t) + e^{−2ηt}c_j — [arXiv PDF](https://arxiv.org/pdf/2102.06810v4)
- EMA: a slower target (smaller β) has positive and negative effects. They describe τ(t) as a moving curriculum that raises the fixed point p*_{j+} ~ τ/(1+σ²) until τ = 1 — [arXiv PDF](https://arxiv.org/pdf/2102.06810v4)
- **Appendix D (key for the ρ claim):** Σ_s = E[x₁x₁ᵀ] (single view) and Σ_d = E[x₁x₂ᵀ] (cross view). Fixed points satisfy W_p W = W Σ_d Σ_s^{-1}, and "the top eigenmodes of Σ_d[Σ_s]^{-1} control the non-collapsed solutions." For additive noise, Σ_dΣ_s^{-1} = Σ_x(Σ_x+Σ_n)^{-1}. Without a predictor (W_p = I), non-collapsed solutions exist only if Σ_dΣ_s^{-1} has eigenvalue 1, and when all eigenvalues are below 1, "the collapsed solution W = W_a = 0 is stable." In the reduced 3-D BYOL model, the origin is unstable and a stable non-collapsed point sits at w = w_a = λ_dλ_s^{-1}, and "the larger the ratio λ_dλ_s^{-1} … the larger the final values" — [arXiv PDF](https://arxiv.org/pdf/2102.06810v4)

**Wang, Chen, Du, Tian — "Towards Demystifying Representation Learning with Non-contrastive Self-supervision." arXiv:2110.04947 (v1 Oct 2021, v2 Sep 2022). Verified; the arXiv page lists no venue.** Closeness: **distant to overlaps**.
- They prove that linear non-contrastive SSL learns a useful projection and improves downstream sample complexity. Weight decay acts as an implicit filter that keeps features with low variance under augmentation and discards those with high variance. They propose DirectCopy, which drops DirectPred's eigen-decomposition — [arXiv](https://arxiv.org/abs/2110.04947)

**Tian — "Understanding Deep Contrastive Learning via Coordinate-wise Optimization" (v1 title: "Deep contrastive learning is provably (almost) principal component analysis"). arXiv:2201.12680. Verified on arXiv; NeurIPS 2022 venue not confirmed on the page.** Closeness: **distant**. It is about contrastive learning: α-CL is a min-max formulation, and the max player equals PCA for deep linear nets. No EMA and no collapse stability — [arXiv](https://arxiv.org/abs/2201.12680)

**Ponce, Terver, Hebert, Arbel — "Dual Perspectives on Non-Contrastive Self-Supervised Learning." arXiv:2507.01028; the PDF says "Published as a conference paper at ICLR 2026." Verified.** Closeness: **overlaps in method (strongly)**.
- Prop. 3.1/3.2: in general, SG and EMA do not minimize the original objective or any other smooth function, because their vector fields are not gradients. This proves a conjecture of Grill et al. — [arXiv PDF](https://arxiv.org/pdf/2507.01028)
- Linear continuous-time model: Ȧ = −(BᵀR + λA), Ḃ = −(RAᵀ + λB), Ċ = (1−α)(A − C), with R = BA[xxᵀ] − C[yxᵀ], so the EMA rate appears as (1−α). Lemma 4.3 says gradient flow without SG/EMA always drives A → 0 (this re-proves Tian's Theorem 2 without Tian's assumptions) — [arXiv PDF](https://arxiv.org/pdf/2507.01028)
- Prop. 4.5 and Cor. 4.6 give the equilibria as algebraic varieties. Prop. 4.10 says the SG/EMA equilibria are "in general, asymptotically stable." The proof uses Arnol'd's linearization criterion (all eigenvalues of the Jacobian have negative real part), and the result holds "even in the case where α = 1." Prop. 4.11 (scalar case): non-zero equilibria exist iff Δ = τ² − 4ρλ ≥ 0, where ρ = [xxᵀ] and τ = [yxᵀ]. That is a single-view / cross-view moment condition against weight decay. The outer sphere is asymptotically stable and the inner sphere consists of saddles — [arXiv PDF](https://arxiv.org/pdf/2507.01028)
- Caveat stated by the authors: Prop. 4.10 "does not imply that a nontrivial equilibrium exists or that the dynamics converge to such an equilibrium" — [arXiv PDF](https://arxiv.org/pdf/2507.01028)

**Arbel, Terver, Ponce — "PEIRA: Learning Predictive Encoders through Inter-View Regressor Alignment." arXiv:2605.17671 (May 2026); comments say "NeurIPS 2026 camera-ready." Verified on arXiv.** Closeness: **overlaps in method (strongly) and partly anticipates the ρ framing via canonical correlations**.
- For stop-gradient self-distillation with a regularized linear regressor (non-parametric encoders), Prop. 4.1 exhibits an explicit **Lyapunov function** L(U,V) = ⅓Tr(N+λI)³ − ½Tr Σ² and proves convergence to equilibria built from nonlinear canonical directions. The spectral filter f_ε(c,λ) is non-zero only when c² ≥ 4λ, i.e. "only directions with sufficiently large canonical correlation can appear at an equilibrium" — [arXiv PDF](https://arxiv.org/pdf/2605.17671)
- Prop. 4.2 classifies stability via Jacobian eigenvalues: "the totally collapsed equilibrium U* = 0, V* = 0 is stable", and partially collapsed low-rank equilibria are stable too — [arXiv PDF](https://arxiv.org/pdf/2605.17671)
- They explicitly do **not** analyze EMA stability: "We leave a convergence and stability analysis of EMA dynamics to future work." They also say SG and EMA share the same equilibria (citing Ponce et al.) — [arXiv PDF](https://arxiv.org/pdf/2605.17671)
- Their related-work summary: theory for self-distillation "remains confined to highly simplified regimes, typically linear models with isotropic data or orthogonal initialization [Tian 2021, Tang 2023, Littwin 2024]" — [arXiv PDF](https://arxiv.org/pdf/2605.17671)

**Bao — "Feature Normalization Prevents Collapse of Non-contrastive Learning Dynamics." arXiv:2309.16109 (Sep 2023). Verified on arXiv; venue not shown on the page.** Closeness: **overlaps in method**.
- Extends Tian et al. from L2 to cosine loss. Tian et al. showed that collapse is avoided "if data augmentation is sufficiently stronger than regularization." With normalization, the dynamics become sixth-order instead of third-order, and "a stable equilibrium dynamically emerges even if there are only collapsed solutions with given initial parameters" — [arXiv](https://arxiv.org/abs/2309.16109)

**Halvagal, Laborieux, Zenke — "Implicit variance regularization in non-contrastive SSL." NeurIPS 2023, arXiv:2212.04858. Verified.** Closeness: **overlaps in method (eigenmode dynamics), distant in collapse mode**.
- Eigenspace analysis of closed-form linear predictors under Euclidean and cosine losses. Both avoid collapse through implicit variance regularization, by different mechanisms, and predictor eigenvalues act as per-mode effective learning-rate multipliers. IsoLoss equalizes convergence rates across eigenmodes and removes the need for an EMA target — [arXiv](https://arxiv.org/abs/2212.04858). Full text: eigenmodes decouple for Euclidean loss but stay coupled for cosine loss, and IsoLoss works without EMA "possibly because it boosts small eigenvalues, the purported role of the EMA in DirectPred" — [arXiv PDF](https://arxiv.org/pdf/2212.04858)

**Richemond, Tam, Tang, Strub, Piot, Hill — "The Edge of Orthogonality: A Simple View of What Makes BYOL Tick." arXiv:2302.04817. Verified; the arXiv page lists no venue (I believe it is ICML 2023, but did not confirm).** Closeness: **distant**.
- The optimal linear predictor approximates an orthogonal projection, and EMA plus stop-gradient act as an efficient orthonormalization mechanism. They derive closed-form predictor variants. No stability or eigenvalue analysis in the abstract — [arXiv](https://arxiv.org/abs/2302.04817)

**Wen & Li — "The Mechanism of Prediction Head in Non-contrastive Self-supervised Learning." arXiv:2205.06226. Verified (comment: "88 pages"; NeurIPS 2022 venue not shown on the page).** Closeness: **distant**. An end-to-end optimization guarantee for a nonlinear net with a trainable, identity-initialized predictor and normalization. It describes "substitution" and "acceleration" effects that prevent dimensional collapse — [arXiv](https://arxiv.org/abs/2205.06226)

**Liu, Suganuma, Okatani — "Bridging the Gap from Asymmetry Tricks to Decorrelation Principles in Non-contrastive Self-supervised Learning." NeurIPS 2022. Verified via the NeurIPS proceedings page.** Closeness: **distant**. Stop-gradient plus predictor implicitly impose a decorrelation constraint similar to Barlow Twins/VICReg, and replacing stop-gradient with that constraint works — [NeurIPS 2022 proceedings](https://papers.neurips.cc/paper_files/paper/2022/hash/7d535a224c8ae54ba75bac0457b6b279-Abstract-Conference.html)

**Zhuo, Wang, Ma, Wang — "Towards a Unified Theoretical Understanding of Non-contrastive Learning via Rank Differential Mechanism." ICLR 2023, arXiv:2303.02387. Verified.** Closeness: **overlaps in conclusion, not in method; the only prior unified theory that explicitly includes DINO**.
- Asymmetric designs (predictor, stop-gradient, and **DINO's centering**, since DINO has no predictor) create a consistent rank difference between the two branches. This raises effective dimensionality and alleviates complete and dimensional collapse. The theory covers designs with and without a predictor — [arXiv](https://arxiv.org/abs/2303.02387)

**Pokle, Tian, Li, Risteski — "Contrasting the landscape of contrastive and non-contrastive learning." AISTATS 2022, arXiv:2203.15702. Verified.** Closeness: **distant**. Even in simple data models, non-contrastive losses have many non-collapsed bad minima, and training does not avoid them. This argues against the folk view that avoiding collapse is enough — [arXiv](https://arxiv.org/abs/2203.15702)

**Simon, Knutins, Ziyin, Geisz, Fetterman, Albrecht — "On the Stepwise Nature of Self-Supervised Learning." ICML 2023, arXiv:2303.15438. Verified.** Closeness: **distant**. A linearized (infinite-width) Barlow Twins model learns the top eigenmodes of a contrastive kernel one at a time from small initialization, with a closed-form solution. No EMA and no softmax — [arXiv](https://arxiv.org/abs/2303.15438)

**Littwin, Saremi, Advani, Thilak, Nakkiran, Huang, Susskind — "How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks." arXiv:2407.03475 ("Technical report"). Verified on arXiv; I believe it appeared at NeurIPS 2024, but the page does not say so.** Closeness: **distant to overlaps**. Deep linear self-distillation (JEPA) dynamics favor high-influence features (large regression coefficients), unlike MAE — [arXiv](https://arxiv.org/abs/2407.03475)

**Wang, Fan, Tian, Kihara, Chen — "On the Importance of Asymmetry for Siamese Representation Learning." CVPR 2022, arXiv:2204.00613. Verified.** Possibly the "Wang et al. on BYOL stability" the brief refers to (unconfirmed). Closeness: **distant**. Keeping lower variance in the target than in the source generally helps. Mostly empirical, with a "preliminary theoretical analysis" — [arXiv](https://arxiv.org/abs/2204.00613)

### Inferences
- Tian et al. 2021 Appendix D is the paper most likely to be raised by a reviewer against the ρ criterion. In their notation, with additive or general augmentation, the eigenvalues of Σ_dΣ_s^{-1} are those of Σ_s^{-1/2}Σ_dΣ_s^{-1/2} (a similarity transform), so ρ = λ_max(S^{-1/2}CS^{-1/2}) is their quantity under another name. Their no-predictor result ("collapsed solution is stable when all eigenvalues < 1") is a ρ < 1 ⇒ collapse-stable theorem for linear SimSiam/BYOL. The planned paper should say plainly that ρ generalizes this to the softmax/centering setting, where the predictor is absent and centering, temperature, and EMA take its place.
- With Ponce et al. (ICLR 2026) and PEIRA (NeurIPS 2026) published, "first Lyapunov / linearization stability analysis of EMA self-distillation" is not a defensible claim. A defensible claim is the first such analysis for **DINO's softmax-temperature-centering loop**, including the EMA **center** c, which neither paper models. PEIRA explicitly leaves EMA stability to future work.
- Tian's weight-decay threshold η > τ²/(4(1+σ²)), Ponce's Δ = τ² − 4ρλ ≥ 0, and PEIRA's c² ≥ 4λ are all discriminant-type existence conditions comparing cross-view signal with regularization. If the planned paper's Routh–Hurwitz conditions have the same shape, it should cite them as structural analogues.

### Gaps
- I could not open Tian et al. 2021's Section 4 EMA-specific stability statements in full (for example, whether a Jacobian eigenvalue condition in β is given explicitly). The text extract shows β enters through τ(t) and "Table 4: positive/negative effects of EMA β", but no Routh–Hurwitz-type condition on β turned up in grep.
- Not verified: the venues of Richemond 2023 (ICML?), Wang 2021 (DirectCopy), Wen & Li (NeurIPS 2022?), Littwin (NeurIPS 2024?), and Bao 2023.

---

## Q2. Rank differential, dimensional collapse, implicit variance, landscape, stepwise, JEPA/I-JEPA collapse analyses

### Takeaway
The dimensional-collapse literature already ties collapse to the **competition between data variance and augmentation variance**, through matrices like Σ̂₀ − Σ̂₁ (Jing et al.) or Σ^{-1/2}BΣ^{-1/2} (Ziyin et al.). Ziyin et al. also frame collapse as the origin becoming a **stable fixed point**, which is the same local-stability framing the planned paper uses. All of these are linear and mostly contrastive: none involves softmax, temperature, or centering.

### Cited Findings

**Jing, Vincent, LeCun, Tian — "Understanding Dimensional Collapse in Contrastive Self-supervised Learning." ICLR 2022, arXiv:2110.09348. Verified.** Closeness: **overlaps in conclusion (augmentation-strength-driven collapse), distant in architecture (contrastive InfoNCE, linear)**.
- Two mechanisms: "(1) strong augmentation along feature dimensions (2) implicit regularization driving models toward low-rank solutions." Lemma 2: X = Σ̂₀ − Σ̂₁, where Σ̂₀ is a weighted data covariance and Σ̂₁ a weighted augmentation covariance. Theorem 1: if X has negative eigenvalues (strong augmentation), W has vanishing singular values. Corollary 2 covers collapse from implicit regularization between adjacent layers even with small augmentation — [arXiv PDF](https://arxiv.org/pdf/2110.09348)

**Ziyin, Lubana, Ueda, Tanaka — "What shapes the loss landscape of self-supervised learning?" ICLR 2023, arXiv:2210.00638. Verified.** Closeness: **overlaps in method (local stability of the origin; a whitened-matrix eigen-criterion; augmentation vs data variance), distant in architecture (contrastive/linear; no EMA, softmax-over-prototypes or centering)**.
- "the local stability at the origin decides the collapse, and larger data variation prevents collapse, while strong data augmentation can promote collapse"; "Complete collapse: the origin becomes the isolated local minimum" — [arXiv PDF](https://arxiv.org/pdf/2210.00638)
- Theorem 1: all stationary points satisfy WᵀW = ½Σ^{-1/2}UMΛUᵀΣ^{-1/2}, where UΛUᵀ is the eigendecomposition of **Σ^{-1/2}BΣ^{-1/2}**, and modes with negative eigenvalues are masked out. For weighted InfoNCE, subspace i collapses when ((1−α)/N)c_i ≥ a_i (augmentation variance dominates data variance). With weight decay γ the condition becomes ((1−α)/N)c_i + γ ≥ a_i. They draw an analogy to Landau second-order phase transitions — [arXiv PDF](https://arxiv.org/pdf/2210.00638)
- They say Jing et al.'s feature-augmentation competition "on its own is insufficient to cause a dimensional collapse" in the setting Jing studied (a conflict between the two papers worth noting) — [arXiv PDF](https://arxiv.org/pdf/2210.00638)

**Zhuo et al. ICLR 2023 (RDM)** — see Q1. It is the only "unified" theory that explicitly includes DINO, via a rank difference between branches — [arXiv](https://arxiv.org/abs/2303.02387)

**Li, Efros, Pathak — "Understanding Collapse in Non-Contrastive Siamese Representation Learning." ECCV 2022, arXiv:2209.15007. Verified.** Closeness: **distant (empirical)**. SimSiam undergoes partial dimensional collapse when the model is small relative to the dataset. They propose a collapse metric, and continual-learning training acts as a regularizer — [arXiv](https://arxiv.org/abs/2209.15007)

**Mo & Tong — "Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning" (C-JEPA). NeurIPS 2024, arXiv:2410.19560. Verified (arXiv page plus NeurIPS proceedings listing).** Closeness: **distant**. Argues "the inefficacy of Exponential Moving Average (EMA) from I-JEPA in preventing entire collapse" and adds VICReg terms — [arXiv](https://arxiv.org/abs/2410.19560); [NeurIPS](https://papers.neurips.cc/paper_files/paper/2024/hash/04a80267ad46fc730011f8760f265054-Abstract-Conference.html)

**Balestriero & LeCun — "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics." arXiv:2511.08544 (Nov 2025). Verified on arXiv.** Closeness: **distant (it removes EMA/stop-gradient rather than analyzing them)**. The isotropic Gaussian is the optimal embedding distribution, enforced by SIGReg, which eliminates stop-gradient, teacher-student, and schedulers — [arXiv](https://arxiv.org/abs/2511.08544)

**Littwin et al. 2024 (JEPA implicit bias)** and **Simon et al. 2023 (stepwise)** — see Q1 — [arXiv](https://arxiv.org/abs/2407.03475); [arXiv](https://arxiv.org/abs/2303.15438)

### Inferences
- Ziyin et al.'s Σ^{-1/2}BΣ^{-1/2} eigen-criterion plus "stability of the origin" is the closest *methodological* match to the planned ρ criterion after Tian et al. App. D. The difference is that the planned paper's ρ arises from linearizing a softmax/centering/EMA *dynamical system* rather than from a static loss landscape, and it concerns DINO's uniform/one-hot collapse modes rather than rank collapse in a linear contrastive model.
- Strong augmentation driving collapse is well established (Jing 2022, Ziyin 2023, Tian 2021 App. D additive noise). The planned paper should not present "augmentation strength sets a collapse threshold" as a new qualitative finding, only as a new quantitative threshold for DINO.

### Gaps
- I did not locate a dedicated theoretical collapse analysis of **data2vec**. The I-JEPA collapse discussion I found is C-JEPA (empirical plus light theory).

---

## Q3. Clustering / prototype-based SSL (SwAV, DeepCluster, SeLa, MSN, DINO): collapse theory, Sinkhorn vs centering, KoLeo, me-max

### Takeaway
There is **no dynamical-systems theory of DINO's uniform vs one-hot collapse** in the literature I found. What exists: (i) the DINO paper's empirical description of the two collapse modes and their entropy signatures; (ii) a probabilistic (vMF mixture) reinterpretation; (iii) Govindarajan et al.'s result that centering is equivalent to one Sinkhorn-Knopp iteration with a moving-average logit adjustment, plus evidence of **partial prototype collapse** that full-collapse prevention does not stop; (iv) a "hidden uniform cluster prior" analysis of SwAV/MSN (not DINO); (v) a low-temperature-limit argument that DINO's centering minimizes a "center vector"; (vi) SimDINO, which replaces the mechanism instead of analyzing it. This is the clearest open space for the planned paper.

### Cited Findings

**Caron et al. — "Emerging Properties in Self-Supervised Vision Transformers" (DINO). ICCV 2021, arXiv:2104.14294. Verified that the arXiv PDF exists (search result); the collapse claims are via secondary summaries and should be checked against the paper.** Closeness: baseline.
- The paper's collapse study tracks teacher entropy and the teacher–student KL. Without centering, entropy goes to 0 (one-hot/dominant-dimension collapse). Without sharpening, entropy goes to −log(1/K) (uniform collapse). In both cases the KL goes to 0 — summarized from [DINO arXiv](https://arxiv.org/pdf/2104.14294) via secondary sources ([intuitivepapers.ai](https://intuitivepapers.ai/emerging-properties-in-self-supervised-vision/)). A blog analysis notes the paper's claim that centering plus sharpening suffice is empirical (entropy/KL curves) with no proof — [intuitivepapers.ai](https://intuitivepapers.ai/emerging-properties-in-self-supervised-vision/)
- The DINO ablations reportedly state that teacher temperature must be below 0.06 to avoid collapse unless warmed up — secondary summary of [DINO arXiv](https://arxiv.org/pdf/2104.14294) (not independently verified in this session)

**Govindarajan, Sidén, Roll, Lindsten — "DINO as a von Mises-Fisher mixture model." ICLR 2023 (oral), arXiv:2405.10939. Verified.** Closeness: **distant (probabilistic, not dynamical)**. With L2-normalized representations, DINO and iBOT are vMF mixtures that implicitly assume equal precision. DINO-vMF adds normalization constants and is "stable also for the larger ViT-Base model with unnormalized prototypes" — [arXiv](https://arxiv.org/abs/2405.10939); [ICLR](https://iclr.cc/virtual/2023/oral/12762)

**Govindarajan, Sidén, Roll, Lindsten — "On Partial Prototype Collapse in the DINO Family of Self-Supervised Methods." BMVC 2024, arXiv:2410.14060 (first on OpenReview, 22 Sep 2023). Verified.** Closeness: **overlaps in collapse taxonomy, distant in method**.
- Regularizing the cluster marginal prevents full collapse, but **partial prototype collapse** persists. Redundant prototypes are a shortcut to matching the prescribed marginal. They propose a KoLeo-proto regularizer — [arXiv](https://arxiv.org/abs/2410.14060)
- They show "probability centering is equivalent to one iteration of Sinkhorn-Knopp" with the key distinction that the logit adjustment is a moving average rather than a batch estimate — per search excerpts of [arXiv 2410.14060](https://arxiv.org/html/2410.14060v1) (seen in snippet, not opened in full)

**Arteaga, Aasan, Chakraborty, Hjelkrem-Tan, Silva, Kampffmeyer, Rivera — "Why Prototypes Collapse: Diagnosing and Preventing Partial Collapse in Prototypical Self-Supervised Learning." ICLR 2026, arXiv:2510.20108. Verified.** Closeness: **distant (empirical)**. Partial prototype collapse is traced empirically to joint encoder-prototype optimization. Decoupling, with prototypes as a Gaussian mixture updated by online EM, removes it — [arXiv](https://arxiv.org/abs/2510.20108)

**Assran, Balestriero, Duval, Bordes, Misra, Bojanowski, Vincent, Rabbat, Ballas — "The Hidden Uniform Cluster Prior in Self-Supervised Learning." arXiv:2210.07277 (I believe ICLR 2023; the arXiv page shows no venue). Verified on arXiv.** Closeness: **distant to overlaps (equipartition prior; static)**.
- SimCLR, VICReg, SwAV, and MSN all contain a hidden prior toward uniform clustering, which hurts on class-imbalanced data. Prop. 4: "SwAV recovers the constrained K-means loss … with constraint enforcement through Sinkhorn-Knopp normalization." The full text does not mention DINO or centering: a grep for "dino" returned no hits — [arXiv](https://arxiv.org/abs/2210.07277); [arXiv PDF](https://arxiv.org/pdf/2210.07277)

**Assran et al. — "Masked Siamese Networks for Label-Efficient Learning" (MSN). arXiv:2204.07141. Verified (abstract only).** The abstract does not describe the me-max theory. I found no theoretical analysis proving that mean-entropy maximization prevents collapse — [arXiv](https://arxiv.org/abs/2204.07141)

**Jha, Blaschko, Asano, Tuytelaars — "The Common Stability Mechanism behind most Self-Supervised Learning Approaches." arXiv:2402.14957 (Feb 2024; no venue on the page). Verified.** Closeness: **overlaps in conclusion for DINO centering (heuristic), distant in method**.
- Claims SimCLR, BYOL, SwAV, SimSiam, Barlow Twins, and DINO all implicitly minimize the "center vector" magnitude E_x[μ_z] while maximizing per-sample augmentation-expected magnitude. For DINO they write L_DINO with the EMA center C and take a low-temperature limit (softmax → max), concluding that because "C is the exponential moving average of the batch centers … ∂L_DINO/∂z_a ≈ r_bema" (the residual after subtracting the center). This is an asymptotic gradient argument, not a stability proof — [arXiv PDF](https://arxiv.org/pdf/2402.14957)

**Wu, Zhang, Pai, Wang, Singh, Yang, Gao, Ma — "Simplifying DINO via Coding Rate Regularization" (SimDINO). arXiv:2502.10385 (Feb 2025; venue not shown on the page). Verified.** Closeness: **distant (but useful motivation)**. States that DINO/DINOv2 pipelines are "highly complex and unstable -- many hyperparameters need to be carefully tuned to ensure that the representations do not collapse". It replaces the mechanism with a coding-rate term — [arXiv](https://arxiv.org/abs/2502.10385)

**Masarczyk, Ostaszewski, Cheng, Trzciński, Lucchi, Pascanu — "Unpacking Softmax: How Temperature Drives Representation Collapse, Compression, and Generalization." arXiv:2506.01562 (Jun 2025). Verified.** Closeness: **distant (supervised softmax), but relevant to the temperature role**. Introduces "rank deficit bias": softmax networks find solutions of rank far below the number of classes, controlled by logit norm and temperature — [arXiv](https://arxiv.org/abs/2506.01562)

**DINOv2 — Oquab et al., arXiv:2304.07193.** Replaces DINO/iBOT's teacher softmax-centering with SwAV's Sinkhorn-Knopp batch normalization (3 iterations) — per search summary of [arXiv](https://arxiv.org/pdf/2304.07193) (not opened in full this session)

### Inferences
- The DINO loop (EMA center c, teacher temperature τ_t, student temperature τ_s, EMA teacher rate) has no published linearization or Lyapunov analysis that I could find. The closest DINO-specific *theoretical* statements are Zhuo et al. (rank difference from centering), Jha et al. (low-temperature center-vector gradient argument), and Govindarajan et al. (centering ≈ one moving-average Sinkhorn step). The planned paper's Lyapunov function for the centering loop and its uniform/one-hot equilibrium analysis appear novel relative to these. This is a gap finding, so "first" claims should be hedged as "to our knowledge".
- Partial prototype collapse (Govindarajan 2024; Arteaga ICLR 2026) is a collapse mode that a local analysis around the *fully* collapsed equilibria would not capture. The planned paper should say its result rules out (or characterizes) full uniform/one-hot collapse only, not prototype redundancy.
- The "centering = one EMA Sinkhorn step" observation suggests stating how the analysis would change under DINOv2's Sinkhorn-Knopp teacher (a batch-level projection with no integral state). This is a natural limitation or extension paragraph.

### Gaps
- I found no theoretical analysis of KoLeo beyond its use as a regularizer (KoLeo-proto in Govindarajan 2024), and none of MSN's me-max. A search for formal proofs returned only implementation documentation and empirical papers.
- I did not open the DINO PDF itself in this session. The entropy-limit statements come from secondary summaries and should be checked against Sec. 5.3 / Fig. 7 of [arXiv 2104.14294](https://arxiv.org/abs/2104.14294).
- No theory of SeLa or DeepCluster degenerate solutions surfaced beyond the original methods' equipartition motivation.

---

## Q4. Lyapunov / ODE stability / control-theoretic analyses of EMA teacher-student, self-distillation, mean teacher, and bootstrapping in RL

### Takeaway
Linearization plus Jacobian-eigenvalue (Hurwitz) analysis of *EMA/Polyak target networks* is standard in TD-learning theory: Lee & He 2019 use a Hurwitz system matrix and global asymptotic stability, Fellows et al. 2023 use Jacobian conditioning, and Zhang et al. 2021 use two-timescale analysis. Self-predictive RL (Tang et al. 2023; Khetarpal et al. 2024; Ni et al. 2024) uses ODE analysis of BYOL-style non-collapse. In SSL proper, Ponce et al. (ICLR 2026) and PEIRA (NeurIPS 2026) bring Jacobian and Lyapunov tools to SG/EMA. I found **no** control-theoretic framing (feedback or integral control) of DINO's centering, and no Routh–Hurwitz condition in the EMA rate for any SSL method.

### Cited Findings

**Tang, Guo, Richemond, Ávila Pires, Chandak, Munos, Rowland, Azar, Le Lan, Lyle, György, Thakoor, Dabney, Piot, Calandriello, Valko — "Understanding Self-Predictive Learning for Reinforcement Learning." ICML 2023 (PMLR v202, tang23d), arXiv:2212.03319. Verified.** Closeness: **overlaps in method (ODE non-collapse analysis of BYOL-style bootstrapping)**.
- "a faster paced optimization of the predictor and semi-gradient updates on the representation, are crucial to preventing the representation collapse". Self-predictive dynamics perform a spectral decomposition of the transition matrix — [arXiv](https://arxiv.org/abs/2212.03319); [PMLR PDF](https://proceedings.mlr.press/v202/tang23d/tang23d.pdf)
- Per search excerpts: under their ODE, representation columns cannot start distinct and converge to the same vector, and ΦᵀΦ = I is preserved — [arXiv PDF](https://arxiv.org/pdf/2212.03319) (excerpt-level)

**Khetarpal et al. — "A Unifying Framework for Action-Conditional Self-Predictive Reinforcement Learning." arXiv:2406.02035. Verified (venue not shown on the page).** Closeness: **distant to overlaps**. Extends the ODE framework to action-conditional BYOL-AC and BYOL-VAR, characterizing convergence and the limiting solutions — [arXiv](https://arxiv.org/abs/2406.02035)

**Ni, Eysenbach, Seyedsalehi, Ma, Gehring, Mahajan, Bacon — "Bridging State and History Representations: Understanding Self-Predictive RL." ICLR 2024, arXiv:2401.08898. Verified.** Closeness: **distant**. Theoretical insights on stop-gradient in self-predictive representation objectives — [arXiv](https://arxiv.org/abs/2401.08898)

**Lee & He — "Target-Based Temporal Difference Learning." ICML 2019 (PMLR 97), arXiv:1904.10945. Verified on arXiv; the PMLR page appeared in search results.** Closeness: **overlaps in method (EMA-averaged target as a coupled linear ODE; Hurwitz stability)**. Averaging, double, and periodic TD with separate target and online variables. Asymptotic convergence is shown via ODE analysis. Per search excerpts, the proof reduces to a linear system and uses "A is Hurwitz" for global asymptotic stability — [arXiv](https://arxiv.org/abs/1904.10945); [PMLR](https://proceedings.mlr.press/v97/lee19a.html)

**Zhang, Yao, Whiteson — "Breaking the Deadly Triad with a Target Network." ICML 2021, arXiv:2101.08862. Verified.** Closeness: **distant to overlaps**. A Polyak-averaged target network with projections, plus ridge regularization, yields convergence to regularized TD fixed points (two-timescale analysis) — [arXiv](https://arxiv.org/abs/2101.08862)

**Fellows, Smith, Whiteson — "Why Target Networks Stabilise Temporal Difference Methods." ICML 2023, arXiv:2302.12537. Verified.** Closeness: **overlaps in method (Jacobian-eigenvalue stability as a function of the target update)**. Target networks "mitigate the effects of poor conditioning in the Jacobian of the TD update". Convergence is guaranteed "under mild regularity conditions and a well tuned target network update frequency" — [arXiv](https://arxiv.org/abs/2302.12537)

**Ponce et al. ICLR 2026** and **PEIRA NeurIPS 2026** — see Q1 (Jacobian-eigenvalue asymptotic stability of SG/EMA equilibria; an explicit Lyapunov function for the SG flow) — [arXiv](https://arxiv.org/abs/2507.01028); [arXiv](https://arxiv.org/abs/2605.17671)

**EMA-rate scaling and EMA dynamics (no collapse-stability theory):**
- Busbridge et al. — "How to Scale Your EMA." NeurIPS 2023 (spotlight), arXiv:2307.13813. Verified. A scaling rule for EMA momentum with batch size, from an SDE-style analysis, valid when the EMA model feeds back into optimization (BYOL up to batch 24,576). Per search excerpts it calls preventing DINO collapse at batch sizes above 1024 an open problem — [arXiv](https://arxiv.org/abs/2307.13813)
- Morales-Brotons, Vogels, Hendrikx — "Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits." TMLR 2024, arXiv:2411.18704. Verified. Empirical and descriptive EMA dynamics. Not about self-distillation collapse — [arXiv](https://arxiv.org/abs/2411.18704)
- Pham, Zhang, Niu, Zhang, Yoo — "On the Pros and Cons of Momentum Encoder in Self-Supervised Visual Representation Learning." arXiv:2208.05744. Verified. Momentum's benefit is attributed partly to a "stability effect", mostly in the final layers, which leads to projector-only momentum. Empirical — [arXiv](https://arxiv.org/abs/2208.05744)
- Sarnthein, Bachmann, Anagnostidis, Hofmann — "Random Teachers are Good Teachers." ICML 2023 (PMLR 202), arXiv:2302.12091. Verified. Implicit regularization in teacher-student dynamics. Distant — [arXiv](https://arxiv.org/abs/2302.12091)

### Inferences
- The Routh–Hurwitz condition in the EMA rate appears new for SSL. Ponce et al.'s Prop. 4.10 holds "in general" and "even when α = 1", meaning they do **not** derive EMA-rate-dependent stability thresholds. However, the idea that an EMA/Polyak target changes the Jacobian spectrum and stabilizes a bootstrapped fixed point is standard in TD theory (Lee & He 2019; Fellows et al. 2023). The planned paper should cite this lineage and note the analogy: DINO's teacher EMA and center EMA are both first-order low-pass filters, much like a Polyak target in TD.
- Framing the EMA center as an **integral controller** (the center integrates the batch-mean logit error) has no precedent that I found in SSL. It is a plausible novelty, again stated as "to our knowledge".

### Gaps
- The brief mentions an "On the stability-plasticity of EMA" paper. I could not identify a paper with that title. The closest items are Pham et al. 2022 ("stability effect"), Busbridge et al. 2023, Morales-Brotons et al. 2024, and a continual-learning momentum-KD paper (arXiv:2309.02870, seen only in a search snippet, unverified) that treats the EMA momentum as a stability-plasticity knob. Marked **unverified / possibly nonexistent as titled**.
- I found no Lyapunov analysis of mean teacher (Tarvainen & Valpola 2017) or of BYOL-Explore/SPR specifically.
- An aggregator page (emergentmind) attributes a claim to "Ponce et al. (2025)" that "stop-gradient and EMA … induce dynamical systems whose equilibria are asymptotically stable". I traced this to the primary paper (arXiv:2507.01028) and verified it there. Note that the primary paper says "in general" and does not claim convergence.

---

## Q5. Augmentation strength / view similarity as the collapse threshold

### Takeaway
The idea that collapse is governed by cross-view correlation relative to single-view variance (equivalently augmentation vs data variance) has precedent in at least four places: Tian 2021 App. D (Σ_dΣ_s^{-1}), Jing 2022 (Σ̂₀ − Σ̂₁ indefinite ⇒ collapse), Ziyin 2023 (Σ^{-1/2}BΣ^{-1/2} with negative eigenvalues ⇒ collapse; augmentation c_i ≥ a_i), and PEIRA 2026 (canonical correlation c² ≥ 4λ). The planned ρ = λ_max(S^{-1/2}CS^{-1/2}) is the maximal canonical correlation (or its generalized-eigenvalue analogue) between views. It should be positioned as the DINO-loop analogue of these, with the new content being how ρ interacts with temperature, centering, and the EMA rate.

### Cited Findings
- Tian et al. 2021 App. D: for additive noise, Σ_dΣ_s^{-1} = Σ_x(Σ_x+Σ_n)^{-1}, whose eigenvalues are generically below 1. Without a predictor, "the collapsed solution W = W_a = 0 is stable". In the reduced BYOL model, "the larger the ratio λ_dλ_s^{-1} … the larger the final values" — [arXiv PDF](https://arxiv.org/pdf/2102.06810v4)
- Jing et al. 2022, Theorem 1: strong augmentation (X = Σ̂₀ − Σ̂₁ with negative eigenvalues) ⇒ vanishing singular values (InfoNCE, linear) — [arXiv PDF](https://arxiv.org/pdf/2110.09348)
- Ziyin et al. 2023: subspace i collapses when ((1−α)/N)c_i ≥ a_i (augmentation variance ≥ data variance), shifted by weight decay γ. "the local stability at the origin decides the collapse" — [arXiv PDF](https://arxiv.org/pdf/2210.00638)
- Ponce et al. 2026, Prop. 4.11: non-zero equilibria exist iff τ² − 4ρλ ≥ 0, with ρ = [xxᵀ] (single view) and τ = [yxᵀ] (cross view) — [arXiv PDF](https://arxiv.org/pdf/2507.01028)
- PEIRA 2026: equilibria include canonical direction i only if c_i² ≥ 4λ. Collapsed and partially collapsed equilibria can be stable — [arXiv PDF](https://arxiv.org/pdf/2605.17671)
- Bao 2023 summarizes Tian 2021 as: "representations can avoid collapse if data augmentation is sufficiently stronger than regularization". Note that the direction of the augmentation effect is framed differently across papers (augmentation as signal vs noise) — [arXiv](https://arxiv.org/abs/2309.16109)
- Wang, Zhang, Wang, Yang, Lin — "Chaos is a Ladder: A New Theoretical Understanding of Contrastive Learning via Augmentation Overlap." ICLR 2022, arXiv:2203.13457. Verified. Aggressive augmentation increases intra-class support overlap, which enables clustering by alignment. This is about downstream guarantees, not collapse thresholds. Distant — [arXiv](https://arxiv.org/abs/2203.13457)
- Wang, Chen, Du, Tian (DirectCopy): weight decay filters out features with high variance under augmentation — [arXiv](https://arxiv.org/abs/2110.04947)

### Inferences

#### Cross-cutting positioning (closeness ranking)
| Paper | Rating | What overlaps | Key difference from the planned paper |
|---|---|---|---|
| Tian, Chen, Ganguli, ICML 2021 | **Anticipates** (ρ-criterion, Lyapunov V = ½‖w‖²) | Linear ODE with EMA rate β, collapsed fixed points and basins, Σ_dΣ_s^{-1} eigenmodes decide collapse | Linear BYOL/SimSiam with a predictor; L2 loss; no softmax, temperature, or centering |
| Ponce, Terver, Hebert, Arbel, ICLR 2026 | **Overlaps in method** (strong) | Jacobian-eigenvalue asymptotic stability of SG/EMA equilibria; EMA rate (1−α) in the ODE; single- vs cross-view moment condition | Linear, predictor-based; result holds "in general", not EMA-rate dependent; no softmax or centering |
| Arbel, Terver, Ponce (PEIRA), NeurIPS 2026 | **Overlaps in method** (strong) | Explicit Lyapunov function, Jacobian stability, canonical-correlation thresholds, collapsed equilibrium stable | Stop-gradient only (EMA stability left open); regression predictor; no softmax or centering |
| Ziyin et al., ICLR 2023 | **Overlaps in method** | Stability of the origin decides collapse; Σ^{-1/2}BΣ^{-1/2} eigen-criterion; augmentation vs data variance | Static landscape, contrastive/linear; no EMA or centering |
| Jing et al., ICLR 2022 | Overlaps (conclusion) | Augmentation strength ⇒ collapse via an indefinite data-minus-augmentation matrix | Contrastive InfoNCE; dimensional collapse; no EMA |
| Zhuo et al., ICLR 2023 (RDM) | Overlaps (conclusion; includes DINO) | Explains DINO centering as asymmetry that prevents collapse | Rank-difference argument, not stability or Lyapunov |
| Jha et al., arXiv 2024 | Overlaps (DINO centering heuristic) | DINO's EMA center reduces the "center vector"; low-temperature limit | Heuristic gradient argument, no stability theorem |
| Halvagal et al., NeurIPS 2023 | Overlaps (eigenmode dynamics) | Per-eigenmode dynamics; the role of EMA in boosting small eigenvalues | Predictor-based; Euclidean/cosine losses |
| Bao, arXiv 2023 | Overlaps (method) | Stable equilibria in normalized non-contrastive dynamics | Cosine loss, BYOL-type |
| Tang et al., ICML 2023; Khetarpal 2024; Ni ICLR 2024 | Overlaps (ODE non-collapse) | ODE analysis of BYOL-style bootstrapping | RL self-prediction, linear |
| Lee & He ICML 2019; Fellows et al. ICML 2023; Zhang et al. ICML 2021 | Overlaps (method, different field) | Hurwitz/Jacobian stability with an EMA/Polyak target | TD learning, no collapse |
| Govindarajan et al. ICLR 2023 / BMVC 2024; Arteaga ICLR 2026 | Distant (DINO-specific, non-dynamical) | DINO collapse taxonomy; centering ≈ EMA Sinkhorn step; partial collapse | Probabilistic or empirical |
| Assran et al. 2022 (uniform prior) | Distant | Equipartition prior, SwAV Sinkhorn | Excludes DINO; static |
| Simon 2023; Littwin 2024; Pokle 2022; Wen & Li 2022; Richemond 2023; Liu 2022; Li 2022; Busbridge 2023; Mo & Tong 2024; LeJEPA 2025; SimDINO 2025 | Distant | Various | No stability analysis of the DINO loop |

- **Claims to avoid:** (1) "first to identify the cross-view/single-view eigenvalue ratio as governing collapse" (Tian 2021 App. D; Ziyin 2023; PEIRA 2026). (2) "first Lyapunov/linearization analysis of EMA self-distillation" (Tian 2021; Ponce 2026; PEIRA 2026). (3) "augmentation strength determines collapse" as a new qualitative insight (Jing 2022; Ziyin 2023).
- **Claims that appear defensible (to our knowledge):** (1) the first local stability analysis of DINO's *softmax + teacher/student temperature + EMA-center* loop around the **uniform and one-hot** collapsed equilibria; (2) a Lyapunov function for the **centering** recursion and a control (integral-feedback) reading of it; (3) Routh–Hurwitz conditions that make collapse explicitly depend on the **EMA rates** (teacher and center) and temperatures; (4) the reduction of DINO's collapse threshold to a ρ that matches the Tian/Ziyin/PEIRA quantity, which unifies DINO with the linear BYOL/SimSiam theory.
- **Recommended citations to engage explicitly:** Tian 2021 (App. D and Theorem 2's Lyapunov proof), Ponce 2026 (Prop. 4.10/4.11), PEIRA 2026 (Prop. 4.1/4.2), Ziyin 2023 (Theorem 1), Zhuo 2023 (DINO via RDM), Govindarajan 2024 (centering ≈ Sinkhorn; partial collapse), Jha 2024 (DINO center vector), and Lee & He 2019 / Fellows 2023 (target-network Jacobian stability).

### Gaps
- I did not verify whether any 2025–2026 workshop paper (e.g., NeurIPS SSL-theory workshops) analyzes DINO centering as a dynamical system. Several targeted searches ("DINO centering sharpening collapse theoretical analysis", "integral control feedback DINO", "self-distillation teacher temperature fixed point stability") returned only empirical or explanatory material. Absence in search is weak evidence, so a Semantic Scholar citation-list sweep of DINO (arXiv:2104.14294) and of Govindarajan 2024 is recommended before submission.
- I could not run a Semantic Scholar citation sweep of Tian et al. 2021 within this session's budget. Papers citing both Tian 2021 and DINO from 2025–2026 are the residual risk.
