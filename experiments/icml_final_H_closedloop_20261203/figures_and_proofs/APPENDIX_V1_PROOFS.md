# Pareto v1 mechanism appendix

## Shared parameters across three architecture classes

The common controller parameterization is a read vector and a write vector of width d, giving 2d trainable scalars before any bias or higher rank. The immediate ideal-RMSNorm radial cancellation follows from positive rescaling and zero epsilon. Residual routing, finite epsilon and cast precision determine whether that cancellation is observed at a specific boundary.

The same directional angle and local Fisher formulas apply wherever a hidden update has an ordinary Euclidean metric and the downstream distribution is differentiable. The value β=0.45 is a shared *experimental setting*. The strict-tangent angle reference is 24.23°, while an arbitrary relative-norm-bounded v1 write has an ideal geometric bound of 26.74°. The shared form of the leading-order KL law permits model- and direction-dependent Fisher coefficients.

Physical PPL drift maps to log1p(δ) nats. The fixed trust penalty and projected dual update use this common definition. Likewise, model-native self-labels, the MGDA formula and AdamW can be applied across classes. Teacher predictions, useful view weights and the STEP/lr/wd/N optima can depend on the model. The V1-PHI-1–7 studies give the full factor sweeps on Ouro. PHI-8 tests the specified boundary conditions and compares curvature and dose signatures on representative models; it does not repeat every training sweep in each class.

## Class-specific boundary parameters

| Architecture class | Boundary parameters | Scope of evidence |
|:---|:---|:---|
| I. Shared-layer recurrence, represented by Ouro | Iteration-relative injection and training-depth schedule | Ouro-1.4B Base tests legacy last-entry, first, middle and all-loop writes. At K=2 the middle and last indices coincide. The first boundary is the input to loop 0; later legacy writes precede the inter-loop RMS normalization. All-loops also changes the number of writes. |
| II. Latent-depth recurrence, represented by Huginn-0125 | Latent recurrent state boundary at entry to the last core iteration | The frozen 10,560-parameter controller is evaluated at K=32 at core step 31. Huginn has fixed prelude/coda layers and a repeated core. The dose sweep checks this recorded boundary, with no within-Huginn position sweep. |
| III. Standard autoregressive Transformer, represented by archived-small-qwen-probe Base | Relative layer boundary L/28; K is identically one | L=2,7,14,21,26 means that many decoder blocks have completed before intervention. L14 is prespecified for the dose sweep. The layer sweep determines the measured trade-off; Llama and other sizes need their own site measurements. |

Research references: [Huginn model card](https://huggingface.co/tomg-group-umd/huginn-0125) and [archived-small-qwen-probe Base configuration](https://huggingface.co/Qwen/archived-small-qwen-probe/blob/main/config.json).

## Ouro shared-parameter evidence

All estimates in this appendix use ARC-C, ARC-E and SciQ validation and two disjoint prose holdouts. The frozen archived controller is the diagnostic reference. The single-factor training anchor uses the requested V6 teacher and cloze path together with the historical optimizer and NLL penalty schedule.

The ten-point pooled forward-KL fit has R² **0.9718** against measured angle and **0.9992** for s≤1. Because v1 has a radial component, the separate full relative displacement fit has R² 0.9711.
At the native scale v1's QA maximum absolute radial cosine was 0.07328. The pre-clip median r values for QA, raw ARC-E and prose were 1.1724, 1.2124 and 0.1447.
The seed-26112702 A-host re-fit and seed-26112801 anchor gave K=4 Macro3 **81.82%** and **81.85%**. The B-host 840-step replay of the main seed gave **82.25%**.
The B-host 840-step trajectory point supplies the B-side control for the training-factor plots. The archived Best is an evaluated checkpoint. The λ=0 train arm shares the new run's teacher, seed and optimizer.

## K=4 measured contrasts

| Arm | Parameters | Training steps | Macro3 % | Raw ARC-E % | ΔNLL | Exact KL |
|:---|---:|---:|---:|---:|---:|---:|
| beta_0.45 | 4096 | 840 | 81.82 | 76.67 | +0.00724 | 0.01174 |
| beta_0.2 | 4096 | 840 | 79.00 | 66.49 | +0.00912 | 0.01443 |
| beta_0.3 | 4096 | 840 | 80.31 | 73.33 | +0.00618 | 0.00915 |
| beta_0.6 | 4096 | 840 | 82.80 | 82.28 | +0.00610 | 0.01172 |
| beta_0.8 | 4096 | 840 | 82.90 | 81.58 | +0.00944 | 0.02483 |
| beta_unbounded | 4096 | 840 | 82.48 | 81.05 | +0.00702 | 0.02017 |
| sealed_best_dev | 4096 | 0 | 80.73 | 79.47 | +0.43549 | 0.43694 |
| trust_lam_0 | 4096 | 840 | 82.56 | 82.28 | +0.57001 | 0.54833 |
| trust_lam_0.5 | 4096 | 840 | 81.51 | 79.30 | +0.01658 | 0.01930 |
| trust_lam_1 | 4096 | 840 | 82.18 | 78.95 | +0.01355 | 0.01731 |
| trust_lam_2 | 4096 | 840 | 82.51 | 77.19 | +0.01026 | 0.01467 |
| trust_lam_8 | 4096 | 840 | 82.06 | 77.54 | +0.00718 | 0.01195 |
| trust_lam_16 | 4096 | 840 | 82.26 | 75.79 | +0.00656 | 0.01149 |
| trust_margin_0.005 | 4096 | 840 | 81.88 | 75.96 | +0.00263 | 0.01400 |
| trust_margin_0.01 | 4096 | 840 | 81.76 | 77.02 | +0.00532 | 0.01317 |
| trust_margin_0.05 | 4096 | 840 | 82.25 | 78.42 | +0.01782 | 0.02222 |
| trust_margin_0.1 | 4096 | 840 | 81.71 | 79.30 | +0.02860 | 0.03173 |
| v1_auto_dual_m0.02 | 4096 | 840 | 81.64 | 75.96 | +0.04468 | 0.06664 |
| v1_auto_dual_m0.01 | 4096 | 840 | 81.75 | 75.96 | +0.04259 | 0.06631 |
| depth_4 | 4096 | 840 | 81.60 | 74.56 | +0.01032 | 0.02058 |
| depth_34 | 4096 | 840 | 82.76 | 80.00 | +0.00963 | 0.01520 |
| depth_2346 | 4096 | 840 | 81.96 | 78.60 | +0.01954 | 0.02642 |
| tied_w_eq_u_2048 | 2048 | 840 | 81.70 | 77.89 | +0.02427 | 0.06331 |
| v1_anchor_4096_s2 | 4096 | 840 | 81.85 | 81.23 | +0.00672 | 0.02240 |
| v1_puretan_4096 | 4096 | 840 | 81.83 | 77.89 | +0.00793 | 0.01237 |
| v1_radial_only_4096 | 4096 | 840 | 69.83 | 57.19 | -0.00044 | 0.00038 |
| v1_rank2_8192 | 8192 | 840 | 81.86 | 77.19 | +0.00878 | 0.01777 |
| v1_rank4_16384 | 16384 | 840 | 83.55 | 82.46 | +0.01724 | 0.03158 |
| step_trajectory | 4096 | 140 | 79.15 | 74.91 | +0.02065 | 0.03139 |
| step_trajectory | 4096 | 280 | 79.79 | 76.14 | +0.02719 | 0.04590 |
| step_trajectory | 4096 | 560 | 81.44 | 78.42 | +0.01736 | 0.02686 |
| step_trajectory | 4096 | 840 | 82.25 | 77.89 | +0.00774 | 0.01368 |
| step_trajectory | 4096 | 1120 | 82.45 | 80.18 | +0.00920 | 0.01561 |
| wd_0 | 4096 | 840 | 82.23 | 77.54 | +0.00797 | 0.01152 |
| wd_0.01 | 4096 | 840 | 82.22 | 77.37 | +0.00847 | 0.01138 |
| wd_0.1 | 4096 | 840 | 81.76 | 76.32 | +0.00770 | 0.01154 |
| n_200 | 4096 | 840 | 79.57 | 68.25 | +0.01184 | 0.01213 |
| n_430 | 4096 | 840 | 81.55 | 79.47 | +0.01118 | 0.01255 |

## Distillation and integrated upgrade

At 43 counted nodes in a same-recipe v1 replay, α=0.12 was weakly feasible at 100.0% of Euclidean nodes and 100.0% of AdamW-metric nodes. The historical optimizer states were unavailable.
The integrated trials used mgda_adamw selected by min 2% dNLL violation across K=2/3/4, then max Macro3 then raw ARC-E. Each physical NLL budget was crossed with both seeds. No independent evaluation set is used here.

| Arm | Depth | Macro3 % | Raw ARC-E % | ΔNLL | Exact KL |
|:---|---:|---:|---:|---:|---:|
| v1_anchor_alpha_0 | 2 | 79.20 | 68.60 | -0.06269 | 0.04994 |
| v1_anchor_alpha_0 | 3 | 82.84 | 77.72 | -0.00824 | 0.02694 |
| v1_anchor_alpha_0 | 4 | 81.82 | 76.67 | +0.00724 | 0.01174 |
| v1_4096_alpha_0.12 | 2 | 79.98 | 78.60 | -0.06102 | 0.05213 |
| v1_4096_alpha_0.12 | 3 | 83.46 | 84.74 | -0.01356 | 0.02668 |
| v1_4096_alpha_0.12 | 4 | 82.06 | 85.26 | +0.01044 | 0.01360 |
| v1_4096_alpha_0.25 | 2 | 79.34 | 78.42 | -0.05348 | 0.06437 |
| v1_4096_alpha_0.25 | 3 | 83.32 | 85.61 | -0.00428 | 0.03524 |
| v1_4096_alpha_0.25 | 4 | 82.54 | 86.14 | +0.00884 | 0.01587 |
| v1_4096_alpha_0.5 | 2 | 78.99 | 79.30 | -0.05432 | 0.08832 |
| v1_4096_alpha_0.5 | 3 | 83.58 | 85.61 | -0.00000 | 0.04724 |
| v1_4096_alpha_0.5 | 4 | 83.13 | 86.67 | +0.01105 | 0.01888 |
| v1_4096_mgda_euclid | 2 | 78.96 | 78.07 | -0.07323 | 0.08557 |
| v1_4096_mgda_euclid | 3 | 83.41 | 84.91 | -0.00970 | 0.05010 |
| v1_4096_mgda_euclid | 4 | 81.98 | 84.91 | +0.01101 | 0.01753 |
| v1_4096_mgda_adamw | 2 | 79.61 | 78.07 | -0.07021 | 0.07929 |
| v1_4096_mgda_adamw | 3 | 83.44 | 85.26 | -0.00888 | 0.04370 |
| v1_4096_mgda_adamw | 4 | 82.11 | 85.44 | +0.00967 | 0.01432 |
| ParetoV1_Principled_4096_ppl1_s26112702 | 2 | 81.00 | 79.82 | -0.38942 | 0.45917 |
| ParetoV1_Principled_4096_ppl1_s26112702 | 3 | 82.93 | 83.68 | -0.03272 | 0.15610 |
| ParetoV1_Principled_4096_ppl1_s26112702 | 4 | 82.15 | 83.16 | +0.03898 | 0.06286 |
| ParetoV1_Principled_4096_ppl1_s26112801 | 2 | 80.17 | 80.35 | -0.28015 | 0.34036 |
| ParetoV1_Principled_4096_ppl1_s26112801 | 3 | 82.56 | 85.44 | +0.00388 | 0.17084 |
| ParetoV1_Principled_4096_ppl1_s26112801 | 4 | 81.77 | 82.63 | +0.06121 | 0.08017 |
| ParetoV1_Principled_4096_ppl2_s26112702 | 2 | 81.30 | 79.65 | -0.37646 | 0.45807 |
| ParetoV1_Principled_4096_ppl2_s26112702 | 3 | 82.94 | 83.68 | -0.02269 | 0.16499 |
| ParetoV1_Principled_4096_ppl2_s26112702 | 4 | 82.29 | 83.16 | +0.04519 | 0.06785 |
| ParetoV1_Principled_4096_ppl2_s26112801 | 2 | 79.83 | 80.00 | -0.23947 | 0.29823 |
| ParetoV1_Principled_4096_ppl2_s26112801 | 3 | 82.39 | 85.61 | +0.00671 | 0.16281 |
| ParetoV1_Principled_4096_ppl2_s26112801 | 4 | 80.82 | 84.56 | +0.06258 | 0.07821 |

- [Raw gradient geometry](v1_phi7_grad_geometry.csv)
- [Complete PHI-7 metrics](v1_phi7_principled_v1_upgrade.csv)
- [Optimizer trajectories](v1_phi7_trajectories.json)

## Evidence files

- [v1_phi1_sealed_angle_curve.csv](v1_phi1_sealed_angle_curve.csv)
- [v1_phi2_beta_sweep.csv](v1_phi2_beta_sweep.csv)
- [v1_phi3_fidelity_and_dual.csv](v1_phi3_fidelity_and_dual.csv)
- [v1_phi4_depth_schedule.csv](v1_phi4_depth_schedule.csv)
- [v1_phi5_structure_geometry.csv](v1_phi5_structure_geometry.csv)
- [v1_phi6_budget_sensitivity.csv](v1_phi6_budget_sensitivity.csv)

## Figures

- [fig_A1_v1_structure_rank_geometry SVG](figures/fig_A1_v1_structure_rank_geometry.svg) · [300 DPI PNG](figures/fig_A1_v1_structure_rank_geometry.png)
- [fig_A2_v1_angle_and_bound SVG](figures/fig_A2_v1_angle_and_bound.svg) · [300 DPI PNG](figures/fig_A2_v1_angle_and_bound.png)
- [fig_A3_v1_fidelity_pareto_dual SVG](figures/fig_A3_v1_fidelity_pareto_dual.svg) · [300 DPI PNG](figures/fig_A3_v1_fidelity_pareto_dual.png)
- [fig_A4_v1_depth_and_budget SVG](figures/fig_A4_v1_depth_and_budget.svg) · [300 DPI PNG](figures/fig_A4_v1_depth_and_budget.png)
- [fig_A5_v1_distill_mgda_upgrade SVG](figures/fig_A5_v1_distill_mgda_upgrade.svg) · [300 DPI PNG](figures/fig_A5_v1_distill_mgda_upgrade.png)

## Mathematical scope

### Rank and initialization

The unconstrained update before clipping is z=(w^T h)u. Its matrix is uw^T and its image is one-dimensional. Independent w and u use 2d parameters. The rescaling (c w,u/c) leaves uw^T unchanged for nonzero c, so parameter count and identifiable matrix degrees of freedom differ. A rank-r linear write uses 2rd parameters before accounting for factorization symmetries. With u=0, every update is zero and the loss gradient through w vanishes, while the u gradient can be nonzero. Tying w=u reduces the count to d and restricts the map to ww^T. A tied zero vector yields zero first derivative, so the tied arm has a random nonzero shared-vector start. Its result combines tying with that initialization change.

### Norm cap and rotation

The experiment calls the historical V6 RMS operator and verifies bitwise agreement of training-anchor forward outputs with UniversalRank1. The explicit additional 1e-6 in the dispatch message would change that archived operator. In ideal real arithmetic with positive norms, hard clipping limits ||delta||/||h|| to beta. Finite-precision RMS floors matter near zero. In general tan(theta) equals ||delta_perp||/(||h||+delta_parallel) when the denominator is positive, and atan2 gives the correct angle for all signs. For beta<1 the ball around h of radius beta||h|| bounds theta by arcsin(beta), because the perpendicular distance from h to the ray of h+delta is ||h||sin(theta). At beta=0.45 this universal bound is 26.74°. For strictly tangent delta the angle bound is arctan(beta)=24.23°. The latter is a tangent reference, while the v1 curve reports actual angles and radial cosine. A radial-only arm cancels in an immediately applied ideal RMSNorm with zero epsilon and positive scaling. Epsilon, numerical casts and residual pathways can change that result.

### Local Fisher curvature

Forward KL for distributions that agree at baseline has zero first-order term and local second-order term delta^T F delta / 2, where F is the Fisher matrix pulled back to the perturbed activations. A fixed purely tangent direction reduces the leading term to a directional coefficient times tan(theta)^2. V1 also admits radial and mixed terms. The experiment records both empirical angle and full relative displacement and compares through-origin fits. Their R² values describe the tested scales and do not determine a unique training radius.

### Optimization and deployed fidelity

The fixed fidelity penalty is lambda times ReLU(Delta NLL−margin). It adds no local gradient below the hinge, and above the hinge its derivative scales the NLL gradient by lambda. Since PPL/PPL0=exp(Delta NLL), fixed margins correspond to exp(margin)−1 fractional PPL drift. The dual arms use exact log1p(0.01) and log1p(0.02), with projected multiplier ascent (step size 5, cap 20) at the same two-document, every-second-step fidelity cadence. This gives a feasibility experiment, not a finite-sample or nonconvex convergence guarantee. Forward KL and empirical next-token NLL weight different distributions.

The depth schedule exposes each supported execution depth in turn. The same ordered mini-batch and update prefix is retained for the step snapshots, so the 840-step point is a matched prefix of the 1,120-step trajectory. With learning rate 0.001 and weight decay 0.03, the isolated AdamW shrinkage factor at each step is 0.99997. The fit also receives adaptive gradient updates, so this simple factor does not establish the optimum decay. At fixed optimizer steps, the data-size sweep changes the number of distinct source examples and reuse frequency. Step count, decay, number of examples, depth schedule and numerical constants require empirical support on the tested grid. The measurements cannot establish a universal optimum.

### Archive alignment

The original V5 optimizer source uses a historical teacher prompt and historical prose corpus. The requested V6 cache and scoring implementation are used throughout this appendix. Fit prose uses the first 128 candidate rows, truncated to 192 tokens and filtered by a 64-token minimum. Evaluation uses the last 32 rows and preceding 128 rows, checked for text and token-array overlap with fit. All training arms use one verified canonical A-host Native K=4 teacher file and no task labels. The sealed checkpoint and retrained anchor have distinct roles and recorded hashes.

### V1 distillation geometry

Let P be the identity or the positive diagonal AdamW metric computed from the bias-corrected second moment before the current update. For g(alpha)=(1−alpha)g_Q+alpha g_R, define A=g_Q^T P g_Q, B=g_R^T P g_R and C=g_Q^T P g_R. The weak common-descent interval along −P g(alpha) satisfies (1−alpha)A+alpha C≥0 and (1−alpha)C+alpha B≥0. For C<0 the endpoints are −C/(B−C) and A/(A−C). For C≥0 all of [0,1] is weakly feasible. Differentiation of g(alpha)^T P g(alpha) gives the clipped minimizer (A−C)/(A+B−2C), with the same-direction zero-denominator case set to 1/2. AdamW momentum, weight decay and the actual auxiliary gradients need not give the frozen-metric direction. The recorded trajectories test the weight mechanism without invoking a full optimizer convergence claim.

The integrated method retains the chosen 0.45 radius, physical deployment budget, projected dual learning rate and clipping cap. These remain explicit design choices. The integrated comparison changes direction, distillation and fidelity jointly. The separate controls establish what each perturbation measures and cannot assign an additive causal contribution to the integrated gain.

## PHI-8 measured cross-class evidence

Full development panels and the same 160 held-out documents. Pooled values are per model token.

| Model | 10-dose fit R² | s≤1 fit R² | QA/prose median pre-clip ratio |
|:---|---:|---:|---:|
| Ouro | 0.9718 | 0.9992 | 8.102 |
| Huginn | 0.9918 | 0.9995 | 5.549 |
| Qwen L14 | 0.9948 | 0.9948 | 6.514 |

### Class I observed boundary sweep

| Boundary | K | Macro3 % | Raw ARC-E % | ΔNLL | Writes |
|:---|---:|---:|---:|---:|---:|
| last | 2 | 78.76 | 68.95 | -0.06940 | 1 |
| last | 3 | 82.47 | 78.77 | -0.01188 | 1 |
| last | 4 | 82.25 | 77.89 | +0.00774 | 1 |
| first | 2 | 68.10 | 54.91 | -0.00271 | 1 |
| first | 3 | 77.66 | 55.79 | +0.00148 | 1 |
| first | 4 | 77.08 | 56.14 | +0.00323 | 1 |
| middle | 2 | 77.81 | 69.82 | -0.19481 | 1 |
| middle | 3 | 81.25 | 70.35 | -0.01860 | 1 |
| middle | 4 | 81.25 | 68.95 | +0.01101 | 1 |
| all | 2 | 79.21 | 72.98 | -0.12228 | 2 |
| all | 3 | 83.58 | 79.65 | -0.02829 | 3 |
| all | 4 | 82.69 | 78.25 | +0.02678 | 4 |

### Class III observed layer sweep

| Completed blocks | Macro3 % | Raw ARC-E % | ΔNLL |
|---:|---:|---:|---:|
| 2 | 73.05 | 57.89 | +0.00854 |
| 7 | 74.60 | 61.93 | +0.02257 |
| 14 | 74.85 | 70.35 | +0.01080 |
| 21 | 69.03 | 67.54 | +0.01255 |
| 26 | 66.13 | 59.12 | +0.02365 |

The maximum K=1 Macro3 in the tested Qwen grid occurred at boundary L=14. Figure A6 compares the prespecified L14 curve.
The normalized curvature panel compares shapes. Equal normalized locations are insufficient to show equal Fisher coefficients or optimize a common radius.

- [A6 SVG](figures/fig_A6_cross_class_taxonomy.svg) · [300 DPI PNG](figures/fig_A6_cross_class_taxonomy.png)

- [phi8_ouro_boundaries.csv](phi8_ouro_boundaries.csv)
- [phi8_qwen_layers.csv](phi8_qwen_layers.csv)
- [phi8_qwen_curve.csv](phi8_qwen_curve.csv)
- [phi8_huginn_curve.csv](phi8_huginn_curve.csv)

## Symmetric dual-view replication and combination

All arms use the 4,096-parameter read/write controller, equal QA and raw-view training weights, and the original NLL hinge penalty. Both validation formats and the held-out 128-document prose panel are shown. The S2 anchor uses the A host. The new arms use the B host with matched code and input checksums.

| Arm | Seed | K | Macro3 % | Raw ARC-E % | ΔNLL (128) | Forward KL (128) |
|:---|---:|---:|---:|---:|---:|---:|
| v1_4096_sym0.5_b0.45_s2 | 26112801 | 2 | 80.94 | 81.40 | -0.11021 | 0.09397 |
| v1_4096_sym0.5_b0.45_s2 | 26112801 | 3 | 82.96 | 85.96 | -0.02260 | 0.05112 |
| v1_4096_sym0.5_b0.45_s2 | 26112801 | 4 | 81.72 | 86.14 | +0.00663 | 0.01369 |
| v1_4096_sym0.5_b0.60_s1 | 26112702 | 2 | 79.04 | 78.77 | -0.04930 | 0.13454 |
| v1_4096_sym0.5_b0.60_s1 | 26112702 | 3 | 82.99 | 84.39 | +0.00511 | 0.07300 |
| v1_4096_sym0.5_b0.60_s1 | 26112702 | 4 | 83.77 | 86.49 | +0.01328 | 0.02788 |
| v1_4096_sym0.5_b0.60_s2 | 26112801 | 2 | 80.29 | 81.75 | -0.12285 | 0.12911 |
| v1_4096_sym0.5_b0.60_s2 | 26112801 | 3 | 82.13 | 87.02 | -0.02562 | 0.07361 |
| v1_4096_sym0.5_b0.60_s2 | 26112801 | 4 | 82.47 | 87.19 | +0.00638 | 0.02007 |
| v1_puretan4096_sym0.5_b0.60_s1 | 26112702 | 2 | 78.99 | 79.30 | -0.06511 | 0.14143 |
| v1_puretan4096_sym0.5_b0.60_s1 | 26112702 | 3 | 83.48 | 85.44 | +0.00172 | 0.07472 |
| v1_puretan4096_sym0.5_b0.60_s1 | 26112702 | 4 | 84.16 | 87.02 | +0.01213 | 0.02670 |

- [Complete matched-controls table](v1_phi7_sym_b060_check.csv)

