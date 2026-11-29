# When can a finite-dose probe select a better training source?

**Astra theory note, 28 November 2026.** This derives testable conditions for the already signed two-source decision in `PROSPECTIVE_SOURCE_DESIGN.md`. It introduces no new primary selector, cutoff or training run. Accuracies below are fractions. Multiply utility differences by 100 to report percentage points. The target population is the declared task-weighted evaluation distribution.

## 1. What the rank-one restriction controls

For source $s$, let $\hat u_s$ be the proposed fixed-magnitude write along its analytic initial AdamW update. Let $u_{sk}$ be the actual learned write after the registered budget and seed $k$. Both use the same frozen read $w$, model, pre-final intervention site and token mask. A receiver $h$ is common to both passes before injection, under identical exogenous model randomness. With the RMS floor inactive, the bounded write is the Euclidean projection

$$d(u,h)=\Pi_{\|d\|\le b\|h\|}((w^\top h)u),\quad b=0.45.$$

Projection onto a ball is nonexpansive. For each active token,

$$
\|d(u_{sk},h)-d(\hat u_s,h)\|
\le \min\{ |w^\top h|\,\|u_{sk}-\hat u_s\|,\;2b\|h\|\}.
$$

An exact diagnostic is available for nonzero writes. Define $r(u)=\min(\|u\|\,|w^\top h|/\|h\|,b)$, and let $\theta$ be the angle between the two oriented write vectors. The squared write discrepancy divided by $\|h\|^2$ is $(r(u_{sk})-r(\hat u_s))^2+2r(u_{sk})r(\hat u_s)(1-\cos\theta)$. The read sign cancels because $w$ and $h$ are shared. Thus norm differences can disappear under saturation while angular error can persist. For zero writes use the projection formula directly. On the deployed dtype, compare actual writes and log any departure from continuous arithmetic.

This is a bound in hidden space. To reach decisions, take the stacked discrepancies across all active tokens and option branches for item $x$. If the exact downstream map from these joint writes to candidate scores has a valid Lipschitz bound $K_x$ on the connecting segment, their maximum score difference is at most $K_x$ times the stacked discrepancy in the corresponding norm. Without a certified $K_x$, measure the two actual score vectors. Write $e_{sk}(x)$ for their maximum absolute coordinate difference and $m_s(x)$ for the proxy winner's gap over its runner-up. If $m_s(x)>2e_{sk}(x)$ the fitted and proxy winners must agree. This follows by applying the coordinate bound separately to the winning and competing scores. The downstream calculation uses the full request including token interactions; it requires no Jacobian or Fisher experiment.

## 2. Four discrepancies between a source score and a trained model's accuracy

Let $Q$ be the registered unlabeled target-probe distribution and $T$ the gold-outcome target distribution. Expectations include the fixed task weights. Write $q(x)$ for the frozen rotation-averaged teacher and $\eta(x)$ for the true class distribution, which can be the point mass at the gold answer on a fixed test. Write $p_s$ and $a_s=\arg\max p_s$ for the finite-dose proxy candidate distribution and its chosen class. All ties follow the frozen decoder rule. Write $a_{sk}^{fit}$ for the actual fitted choice and $A_s=\mathbb E_{T,k}\eta_{a_{sk}^{fit}}$ for its registered seed-averaged accuracy.

The signed source score is $F_s=\mathbb E_Q\sum_c q_c\log(p_{s,c}/p_{0,c})$. For sources $s,t$, set $D=F_s-F_t$, $C(x)=q_{a_s}(x)-q_{a_t}(x)$, and choose a fixed $\kappa>0$ in accuracy-fraction units per nat. Multiplying by $\kappa$ leaves all rankings unchanged. For an audit with no estimated conversion coefficient, use $\kappa=1$ and preserve the units. Do not fit $\kappa$ to prospective outcomes.

| Discrepancy | Quantity | Evidence available |
|---|---|---|
| Log score versus hard teacher decision | $H=|\mathbb E_Q C-\kappa D|$ | Both terms are computable from the pretraining forecast inputs. A gain in log score can leave the chosen class unchanged. |
| Probe to target transport | $J=|\mathbb E_T C-\mathbb E_Q C|$ | Exact after evaluation on the fixed target inputs under the same proxy and teacher. Independent unlabeled samples can estimate it before fitting where access is registered. An arbitrary new target may differ. |
| Teacher to gold | $B=\mathbb E_T |(\eta-q)_{a_s}-(\eta-q)_{a_t}|$ | Gold/unblinded audit. Only proxy disagreement items contribute. An upper bound is $2\mathbb E_T[\mathbf 1_{a_s\ne a_t}\operatorname{TV}(\eta,q)]$. Teacher confidence alone cannot establish it. |
| Initial probe to fitted controller | $V_s+V_t$, where $V_s=\Pr_{T,k}(a_s\ne a_{sk}^{fit})$ | Gold-free once each source is fitted. $V_s\le\Pr_{T,k}(m_s\le 2e_{sk})$. Check both actual prediction flips and this margin bound. |

**Pairwise bound.** With $E_{st}=H+J+B+V_s+V_t$,

$$|(A_s-A_t)-\kappa D|\le E_{st}.$$

To prove it, replace each trained class by its proxy class. The expected accuracy cost is bounded by $V_s+V_t$ because a class probability is in $[0,1]$. Replace gold weights by teacher weights at the two chosen classes, transfer their contrast from $T$ to $Q$, then replace that hard-decision contrast by the signed log-score contrast. The triangle inequality gives the stated four terms. The bound is a sufficient condition and may be loose. If the score gap exceeds an independently valid bound on the combined discrepancy, the predicted ordering is certified for that pair. Calculating a bound after training explains a decision retrospectively. It does not turn the retrospective calculation into a forecast. Classification calibration of a surrogate relative to its optimum does not, by itself, order arbitrary fitted checkpoints. [Bartlett, Jordan and McAuliffe](https://statistics.berkeley.edu/tech-reports/638)

For fitted fidelity, the frozen proxy cost $L_s$ controls only the policy's eligibility rule. An absolute deployment bound $|L^{fit}_{sk}-L_s|\le\epsilon_s$ gives the fitted 0.05-nat/token constraint if $L_s+\epsilon_s\le0.05$. Token NLL changes by at most twice the maximum coordinate change in vocabulary logits on the same prefix. This can supply an empirical bound on the fixed fidelity corpus. Record per-seed costs directly. A simple report of proxy and fitted feasible/infeasible transitions is often tighter.

## 3. Decision regret and the comparison that matters

Draw an unordered pair from distinct eligible source families. Let $\pi_P(s,t)$ be the probability that policy $P$ selects $s$, with 1/2 for a tie. For any two policies the exact paired gain is

$$U(P)-U(B)=\mathbb E_{s,t}[(\pi_P-\pi_B)(A_s-A_t)].$$

The oracle regret is $R(P)=\mathbb E[|A_s-A_t|\Pr_P(\text{choose the inferior source}\mid s,t)]$, so $U(P)-U(B)=R(B)-R(P)$. On strict disagreements this weighs corrected and damaged decisions by the true accuracy difference. Report their separate masses and the frequency of policy agreement. When both policies agree, their contribution is exactly zero.

For the signed comparison, the preservation policy always chooses the lower proxy NLL. If exactly one source has $L\le0.05$, both policies pick it. If neither does, both order by ascending $L$. **All incremental value over preservation must therefore arise among pairs for which both sources satisfy the proxy constraint.** On such a pair the finite-dose policy uses $D$. At a strict score ordering its oracle regret is at most $[E_{st}-\kappa|D|]_+$, since a sign reversal requires the discrepancy to overcome the predicted gap. At a score tie expected regret is at most $E_{st}/2$. With the primary unconditional accuracy estimand, feasibility choices can have oracle regret even if all scores are perfectly estimated. Do not claim global accuracy optimality from the feasible-pair bound.

**Controls.** Apply one frozen scoring rule to every source. Compare against preservation-only, confidence-only, and optimizer-aware gradient similarity with identical data access, plus the signed first-order and shuffled-dose controls. Uniform choice gives a genuinely source-blind reference. Use the same fitted checkpoints and paired targets across all policies. Log access tiers, prospective hashes and cost for each source. A new policy beating a weak negative correlation establishes little if preservation or a simple update-direction policy makes the same high-value choices. [LESS](https://proceedings.mlr.press/v235/xia24c.html)

## 4. Counterexamples and measurements that can reject the account

* **Perfect teacher and perfect proxy, reversed accuracy.** On two equally weighted binary items, let the gold/teacher class have probability $(0.99,0.49)$ under $s$ and $(0.51,0.51)$ under $t$. Both pass the fidelity constraint, and suppose each fitted model equals its proxy. Then $F_s-F_t=\tfrac12\log[(0.99\cdot0.49)/(0.51^2)]>0$, but $A_s=0.5$ and $A_t=1$. The observable $H$ term exposes the reversal. Low-dimensionality alone does not preclude such scores, since downstream responses can differ by item.
* **A mistaken teacher cannot be diagnosed from unlabeled outputs alone.** Given two proxies which choose different classes on some target inputs, one target-label assignment can favor $s$ there and another can favor $t$, while every forecast feature, teacher probability, and preservation cost stays identical. Genuine outcome labels or independently justified teacher-error bounds are essential.
* **A useful initial direction may disappear.** If a source changes its write direction during training, two fitted controllers may even exchange the proxy choices. A stable norm or cosine for the shared read axis cannot rule this out. Use signed write angle, clipped physical distance, candidate-score changes, runner-up margins and actual prediction flips at every preregistered seed.
* **A prospective accuracy claim can fail without a sign error in aggregate correlation.** On the old V4 11-source archive the registered historical-rank reconstruction yields 18 disagreements across 55 pairs and mean CFIT P4 minus preservation utility −0.006827 pp. That calculation verifies the regret bookkeeping. The archive alone does not verify $H,J,B,V_s$ for the proposed pseudo-label policy. New forecasts should retain per-item teacher probabilities, proxy probabilities and top classes, fitted scores and per-seed fidelity needed to evaluate them.

Prespecify three audit tables. First tabulate feasible-pair coverage, signed score gaps and $H$ before training. Second tabulate proxy–fitted physical differences, margin exposure and class flips after fitting but before gold joins. Third tabulate transport, teacher error on pair disagreements and realized policy gain after unblinding. Report the number of pairs whose honest error budgets can certify a sign; zero is a permissible result. Repeated pairs share families and repeated seeds share a source. Use the source-family inference specified in the signed design.
