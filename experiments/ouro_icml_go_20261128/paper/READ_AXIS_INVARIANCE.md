# Local invariance of the read axis on the Round 1 receivers

**Decision, 28 November 2026.** Holding the write vector and the 658 recorded pre-final states fixed, a whole neighborhood of read vectors gives the same mathematical write on every receiver. Under the rounding envelope below, the open Euclidean ball of radius **0.1725** about the checkpoint read suffices. If its norm is held fixed, **any rotation under 11.24°** suffices. The checkpoint read norm is approximately one. A more conservative radius of **0.15**, or a fixed-norm rotation of **10°**, also guarantees selection of the positive clipping branch on re-evaluation under that envelope. The output identity check failed in Round 1. These geometric certificates apply to the normalized scalar in the real-valued controller equation and to the stated branch decision. They supply no bitwise identity or new outcome comparison.

## Receipt

| Quantity | CPU recomputation |
|---|---:|
| Unique prompt IDs, one final prefill predictor each, Ouro-1.4B Base K4 | 658 |
| Read norm \(W=\|w\|_2\), write norm \(U=\|u\|_2\) | 0.9999999057491771, 1.1683618133617824 |
| Recorded uncapped range, bound \(b=0.45\) | 0.6625844240188599 to 0.9048184752464294 |
| Limiting record | 'mmlu/validation/high_school_microeconomics/497' |
| Smallest recorded receiver norm | 20.17224884033203 |
| Maximum extracted distance from +0.45 at the original read | \(1.073\times10^{-7}\) |
| Nominal centered radius and fixed-norm angular radius from the recorded minimum | 0.1819508491, 11.89528914° |
| Conservative per-item fixed-norm angular limits, minimum / median / maximum | 11.2413° / 20.8691° / 27.2164° |

The verifier checks the SHA-256 of the independent audit, the capture, original scoring and controller code, and checkpoint. It uses the capture features and structural fields only. It runs with CPU PyTorch and emits all bounds as JSON. Run 'python paper/verify_read_axis_invariance.py' from the project root. [Verifier](verify_read_axis_invariance.py) · [Capture](../round1_paper/evidence/CAPTURE.json) · [Independent check](../round1_paper/evidence/INDEPENDENT_CHECK.json) · [Original capture code](../causal/read_scalar.py) · [Original controller](../natural_gate_followup/reference/minimal.py)

## Exact geometry

Let \(x_i=h_i/\|h_i\|_2\), \(t_i=U w^\top x_i\), and \(v=u/U\). The rank-one relative-RMS controller, at deployment multiplier one and outside its numerical floor, writes \(\|h_i\|_2 v\,\mathrm{clip}(t_i,-b,b)\). The read vectors giving the same positive cap on all receivers form the intersection of closed half-spaces \(U {w'}^\top x_i\ge b\). The Euclidean distance from \(w\) to the nearest bounding hyperplane is

\[
 r_*=\min_i(t_i-b)/U .
\]

Cauchy–Schwarz proves sufficiency for all perturbations of norm below \(r_*\). Moving opposite the limiting \(x_i\) reaches its hyperplane at \(r_*\), so this is the sharp centered radius given exact \(t_i\). At the boundary equality still clips to \(+b\), while moving farther in that direction lets the limiting scalar fall below the cap.

At fixed read norm, put \(B=UW\). Each receiver admits a spherical cap centered at \(x_i\) with angular radius \(\arccos(b/B)\). The checkpoint read makes angle \(\arccos(t_i/B)\) with \(x_i\). Their difference is the exact geodesic distance to that item's boundary, and the minimum over items gives the sharp centered angular radius. The two formulas applied to the **rounded measurements** give the nominal values in the table. The conservative limits below propagate capture error.

For positive radial scalings \(w'=\alpha w,\ u'=\beta u\), with orientations fixed, the exact normalized proposal is \(\alpha\beta t_i\). The same capped write is guaranteed throughout the panel if \(\alpha\beta>0.691\) under the conservative real-arithmetic input bound below. This is a sufficient threshold for the ideal controller. Extreme rescalings can leave a floating-point format's range.

## Floating-point qualification and conservative calculation

The capture promoted BF16 receivers to FP32, applied the FP32 checkpoint encoder, and stored \(\hat t_i=\mathrm{fl}(\widehat U\,\widehat{w^\top h_i}/\widehat{\|h_i\|})\). The archive retains scalars rather than the original 2,048-coordinate receivers or a device math-mode trace. We therefore state an explicit arithmetic envelope. It allows a stored read operand to lose up to \(q=2^{-7}\) in relative magnitude before multiplication, preserves BF16 receiver values on conversion, and allows single-precision product/sum errors of at most \(e=2^{-23}\) with at most \(2d+4\) operations per serial path for \(d=2048\). It assumes finite values, ordinary FP32 accumulation, and FP32 norm reductions. This allowance covers truncating a normal read weight to BF16 or TF32 and is larger than ordinary FP32 round-to-nearest error. A kernel outside this envelope would require a new numerical check.

Let \(\gamma=(2d+4)e/[1-(2d+4)e]\). The absolute dot-product error divided by \(\|h_i\|\) is bounded by \(W\eta\), where \(\eta=q+(1+q)\gamma=0.0083053174\). This follows by summing absolute product errors and using \(\sum_j|w_j h_{ij}|\le W\|h_i\|\). The nonnegative sum of squares, square root and RMS division each fit within a combined relative norm allowance \(\rho=0.001\) for normal-sized outputs. For this panel subnormal terms can be absorbed in \(10^{-25}\) of normalized dose: there are 2,048 finite components, the receiver norms exceed 20, and the read/write norms are below 1.2 throughout the perturbation calculations. For example, flushing every subnormal squared term in a sum loses less than \(2048\cdot2^{-126}\) in squared norm. With \(R=(1+\rho)(1+e)^2/(1-\rho)\), the positive recorded scalars give

\[
 t_i\ \ge\ \hat t_i/R - B\eta - 10^{-25},\qquad
 \min_i t_i \ \ge\ 0.65155680 .
\]

Substitution gives \(r_*>0.1725\) and angular radius \(>11.24^\circ\). The receiver RMS exceeds 0.4453, and every ideal proposal in the certified region has RMS at least \(0.45\,\mathrm{RMS}(h_i)>0.20\). Both exceed the original 'rms' floor of \(10^{-6}\).

To test the clipping branch under another rounded evaluation, allow the new dot product its own \(U\|w'\|\eta\) error. Allow both rank-one output operands BF16 truncation, the RMS ratio its two norm errors, and eight single-precision scalar roundings. A conservative lower factor is \(K=(1-q)^2(1-e)^8(1-\rho)/(1+\rho)\). For a Euclidean perturbation of size \(r\le0.15\), the resulting proposal/recipient RMS ratio, allowing rounding in the clip comparison, is bounded below by

\[
 K[0.65155680-Ur-U(W+r)\eta-10^{-25}] >0.45698 .
\]

For a fixed-norm rotation of at most \(10^\circ\), replace the first two terms inside the brackets with \(B\cos(\arccos(0.65155680/B)+10^\circ)\) and use \(UW\eta\). The lower bound is 0.45542. Both exceed 0.45. Actual matrix products, RMS rescaling and BF16 addition may still give distinct rounded vectors or logits. The recorded self-reconstruction discrepancy was 0.001978 nats against a 0.001-nat acceptance limit.

**Implication for contextual steering.** CLAS compares adaptive and constant strengths along common directions. Here the positive clipping margin goes further for one measured operating point. A continuum of distinct sensing vectors produces exactly the same physical write in the continuous controller on all 658 receivers. Even exact observations of those ideal writes cannot distinguish the read vectors inside the certified region. Other positions, checkpoints and a controller acting on different upstream states require their own margins. [CLAS, §§3–4](https://arxiv.org/html/2604.24693)
