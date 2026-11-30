# Multi-site training with one late deployed write

The last instruction skips E7, E8, and N1. Existing E-series results remain available. The new N4 run reuses matching archived rows and records its own evaluation under the E7 scoring definitions. It does not resume the old temporal arm or the cross-model E8 roster.

## N2

All four arms start from the same archived Pareto vectors. Run `bash code/run_n2.sh ROOT V6 MODEL PYTHON` on the experiment host. The commands and ordered 860-item teacher replay are included with the results. Each optimizer batch contains eight items with a common confidence normalization across the two microbatches. Every even step adds a single trust penalty on the same single-site deployment rule using a cyclic pair from the historical Wiki training cache. The native reference for each pair is cached across repeats.

Early weight tapers from .25 at step 1 to zero at step 420. The two late-schedule arms and the stop-gradient arm share the corresponding late schedule. The stop-gradient intervention retains the early residual write and its effect on the late receiving state. The trainable parameter path through that early invocation is detached. The main comparison uses the four terminal checkpoints at step 840. The paired gradient probes use steps 1, 210, 420 and 840 and a common pre-update state. The finite-step readout uses the first eight ARC development items and first two Wiki development records.

The cap is applied to the write before addition. The code computes the actual BF16 update against the receiving state for each token. If rounding crosses the site's cap share, the pulse is retried at 99.6%, then at half that value, then at zero. This rule is shared across all new controllers, tasks and training conditions. Old checkpoint controls retain their archived arithmetic. K4 deployment has two 2,048-element vectors and a single site3 write with coefficient one.

## Confirmation and gates

Development uses the entire E1 development split. Accuracy is averaged equally across ARC, CommonsenseQA and MMLU. The single N4 arm is frozen on that split before scoring either previously registered E5 holdout. Among feasible arms, the selection maximizes accuracy and then Wiki fidelity. If all fail the development envelope, it picks the smallest Wiki excess and reports the failed development gate. The prompt refers to a stricter common retraining recipe without specifying its changed constants. No alternate recipe is introduced.

The primary mechanism A panel is the E5 novel-example cohort. The original mechanism-bank re-probe is retained as a separate corroboration panel. These cohorts were previously used for evaluation of earlier frozen checkpoints. Neither contributes to N2 selection or training. Path 1 requires the preselected early-trained candidate to beat the constant-late control on A with a positive lower paired bound and to meet the old Pareto Wiki and physical-dose gates. FixedEarly requires the direct stop-gradient minus late-only taper contrast to meet those same conditions. The two N1-dependent paths are closed because N1 was skipped. Bank B remains sealed.

## N4

Run `bash code/after_n2.sh ROOT V6 MODEL PYTHON` after registering the N2 training process in `n2_train.pid`. It scores N2, applies the conditional mechanism gates and evaluates one unchanged N4 candidate. N4 applies the full E7 panel to this candidate, Native, old Best, old Pareto, and both historical LoRA references. It reuses eligible E7 control batches and computes only the missing matched batches under N4. The formal comparison keeps historical and complete Wiki fidelity separate. The label-free QASC test split exports predictions.

Run `python publish_n234.py --transport PRIVATE_SSH_MODULE --remote-root ROOT` from the publication host to publish each sealed result separately.
