# E4 spatial rank and temporal support

## Fixed design

At K8 the design contains every pair in \(r\in\{1,2,4,8\}\) and \(q\in\{1,2,3,4\}\). The additional K4 rank-one configurations use each legal support size from one to three. All comparisons reuse the same frozen Ouro-1.4B base and historical ARC training recipe. A spatial rank \(r\) has \(2dr\) trainable components and each scheduled boundary adds one global coefficient. The installed Rank-1 candidate has no more than 4,099 parameters at K4 because only three boundaries are legal. K1 remains a separate after-layer-21 baseline under E5.

Part A keeps Best ZeroLabel's read and write directions fixed across support sizes. E3 selects the strongest single station. For larger supports the utility/Fisher fit initializes from the E1 development site order using the E3 regularized Gram and its selected fidelity ceiling. Every allocated slot starts with a small coefficient of the measured favorable sign, so the model is free to shrink or flip a site rather than permanently keeping an unused initialization. Number of allocated coefficients and realized nonzero sites should both be cited.

Part B starts from the V4 zero-output, seeded-read initialization. One frozen order of updates uses the reconstructed 860-item ARC prompt prefix. The archived V4 Cloze formatter scores \(\ell_c=16\sum_t\log p(y_t\mid y_{<t})/\mathrm{chars}(c)\). Confidence-weighted pseudo-label cross-entropy uses a 0.05 floor and the historical optimizer, batch size four and 840 updates for every cell. The K4 cells use fixed K4 training. The K8 cells use fixed K8 training. Budgets compare at equal recurrence count within each grid. Both optimization and evaluation preserve the frozen backbone.

The schedule is projected into the common L1 ball. Every pulse is capped by \(0.45\lVert h\rVert\) before its signed coefficient, giving the same nominal cap. State changes and BF16 can change measured dose. The largest common target up to 0.15 is calibrated on the registered first 16 inputs per source without using the remaining development rows. The result preserves both the original and rescaled schedule with measured dose distributions, dose-match flags and paired predictions on the remaining inputs. Zero arms remain in the grid and cannot be matched to a positive target. The reported training work includes question updates, padded token-loops and wall time.

## First-order response and identifiability

Let \(x_k\) be the pre-normalization sequence state after loop \(k\), and let \(T_k\) denote the next native computation beginning with the boundary's shared normalization. If \(Q\) reads the specified output positions, \(x_{k+1}=T_k(x_k+\alpha_kD_k(x_k))\) and \(y=Q(x_K)\). At the native trajectory and \(\alpha=0\),
\[
y(\alpha)-y(0) = \sum_k\alpha_k DQ(x_K) \underbrace{DT_{K-1}\cdots DT_k}_{P_{K,k}}D_k(x_k)+o(\|\alpha\|).
\]
The fixed mask and the clipped rank-one write compose each \(D_k(x_k)\). At zero schedule, the derivative of \(D_k\) induced by an earlier pulse carries the factor \(\alpha_k\) and enters at higher order. The coefficient derivative remains well defined for a continuous clipped field even at an active-set boundary on the native path. A uniform quadratic remainder requires locally bounded derivatives or suitable Lipschitz assumptions. BF16 roundoff and threshold crossings are measured through E2 finite-pulse deviations.

The vectors \(r_k=DQ\,P_{K,k}D_k(x_k)\) are the same-input observed response columns. Their rank is at most \(q\) for rank one and for the higher-rank cells with the same scalar schedule. Sweeping rank changes which write map can be learned. Sweeping schedule timing changes which propagation chains act on it. Two stations give an extra observed degree of freedom only if their propagated directions survive the readout and avoid collinearity. Full-vocabulary Fisher centering removes the constant-logit direction; a substantial hidden-state response can still have little observable Fisher or task gain. Cross-input stacking estimates a different quantity and does not increase this per-input bound.

For a tied linear loop matrix \(M\) without normalization, gating, clipping or recurrence-dependent state, the first-order effective operator is \(\sum_k\alpha_k M^{K-k}uv^\top M^k\) under the convention \(x_0\) is the input and the pulse occurs after \(k\) applications. Even with a single \(uv^\top\) the sum may have higher matrix rank across inputs, while each input's response columns may still be collinear. The finite treatment in E2 and E4 measures whether a rank substitution at equal dose improves task utility and preserves language behavior.
## E4 trajectory derivatives

Let $x_k$ be the native residual before RMSNorm at station $k$, with all tokens included. Let $F_k$ include that station's normalization and the next native loop. Write $D_k(x_k)$ for the shared rank-one intervention with its fixed eligibility mask and norm bound. For output readout $O$ and coefficient vector $\alpha$, the first-order response on input $x$ is

$$
\delta O(x) = C_x\alpha + o(\lVert\alpha\rVert), \qquad
C_x[:,k] = DO(x_K)\,DF_{K-1}(x_{K-1})\cdots DF_k(x_k)\,D_k(x_k).
$$

The native trajectory sets every derivative evaluation point. A preceding edit changes a later station's receiver state, so a term involving the derivative of the later write enters at second order in the two coefficients. In a linear system with shared transition $M$, a single-token write $u w^\top$, and direct state observation, the induced first-order effective map is $\sum_k \alpha_k M^{K-k} u w^\top M^k$. Scalar multiples among the observable columns of $C_x$ yield one local control direction. The readout can erase distinct state responses. A categorical Fisher readout additionally removes constant logit shifts. Nonlinearity and clipping limit the finite-dose approximation. The time index and the Jacobian are allowed to vary along an input's actual trajectory. Pooling columns across inputs can yield a larger rank while leaving each individual input's reachable dimension low.

`e4_transport.py` uses scalar perturbation controls at the registered sites of the frozen native forward. It backpropagates three predeclared readouts to the coefficients at zero edit. The result gives projected products through the actual normalization and recurrent graph with the implementation's BF16 gradient conventions. Readouts are the task utility or next-token log probability, a fixed Fisher-centered logit projection, and a fixed hidden-state projection. It records the zero-pulse gap between gradient and inference mode and compares the predicted scalar changes with actual paired pulses at coefficients of magnitude 0.0625 and 0.125. Each K checks the archived rank-one directions and one predeclared trained cell. The inputs are the first eight E1 development items in each task and four WikiText items. Raw projected derivatives and finite responses are saved before the aggregate E4 result. The E2 full-vocabulary finite-response spectra remain a separate source of evidence.

After the design completes, `e4_release.py --results results/e4 --atlas results/e1 --log after_e3.log --output releases/e4` audits the 19 cell checkpoints and 16 Jacobian shards. Its paired rank-time contrasts resample identical development questions within each task. The release retains both the calibrated nominal comparisons and the measured dose of each arm on the rest of development.

## Resume after coefficient roundoff

The first K8 Rank-1 three-site fit stopped after its 700-step checkpoint. Rounding the individual FP32 coefficients and adding them in FP32 could place the stored vector above the unit L1 budget. The repaired projector verifies the norm in FP64 and leaves one FP32 machine epsilon of room below the bound when it detects an overshoot. Schedules already inside the ball and their gradients use the original arithmetic. The intervention's 0.45 relative norm cap and the separate BF16 dose audit retain their original definitions.

The original eight completed fits were retained. The interrupted fit resumed from the saved optimizer at update 700 and finished update 840. Its reported training seconds and token-loops cover the successful checkpointed trajectory. The failed attempt may have processed up to 69 additional uncheckpointed updates, whose exact count and duration were unavailable. The original exception and restart marker remain in the run log. `rearm_queue.sh` reconnects the downstream stages after restarting the original E4 job.
