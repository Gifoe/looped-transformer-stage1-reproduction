# E6 controls at the fixed K4 pair

The estimand uses the fitted E4 K4 rank-one two-site topology. The supervision and mask runs do not sweep sites, layer components, data regimes, or direction controls jointly. This stage supplies evidence for the later freeze. It does not declare a formal winner.

| Factor | Controlled manipulation | Measurement |
| --- | --- | --- |
| Read and magnitude | Learned read; historical FixW read with the trained write vector; fixed relative magnitude with the trained write vector; shifted normalized reads from a distinct question | One global scale per arm, matched to the development physical dose; clipping rates, loss, correct counts, Wiki NLL/KL and greedy continuation diagnostics |
| Mask | All official prediction positions; first answer predictor per choice; all causal input tokens | Fit and evaluate each policy using its own matching mask. For single-letter MMLU the two predictor policies coincide. |
| Supervision | Pseudo versus gold targets for nested prefixes of 32, 128, 512, and 860 original ARC training rows | Identical order, 840 updates, batch four, confidence weights, initialization and temporal topology. Report calibration-matched task and Wiki results plus fixed CosmosQA transfer. |
| Context | Original or different-context donor with exact context and joined-prompt token lengths | Same question, option order and gold answer; per-pair changes in treatment effects. |
| Native computation | Remove final-loop attention updates or MLP updates at all physical layers, or bypass the shared pre-final-loop RMSNorm | Pair a Native lesion and a treatment lesion. The reported interaction subtracts the Native lesion's own degradation. Effects are controlled ablations of the chosen sites. |
| Direction | Trained write; fixed equal-norm random; next native boundary displacement; archived V3 Fisher-response first direction | Compare hidden-state response, task utility and language shifts at matched dose. Native future displacement is an offline comparator and does not enter the controller. |

The CosmosQA cohorts use the already-pinned validation revision. The V3 archive exposes the 500 historical E0 validation identities, all of which are excluded along with their normalized contexts. Training Objective transfer and matched-context recipients use separate groups. Donor contexts come from a third pool, with exact native and donor token lengths and no common normalized five-word phrase. The reserve includes no controller outputs and is separate from the later Bank B.

The main read shuffle reassigns signed receiver-normalized amplitudes within a task batch at each selected site. Each question receives from the next distinct question in that batch, and donor predictor positions are mapped by relative index when token counts differ. Receiver clipping occurs before the signed temporal coefficient. In generation each current predictor has a fixed other-context donor throughout the 24-token greedy diagnostic. Generation fidelity reports repetition, EOS, actual lengths and Native NLL of the generated continuation, in addition to paired teacher-forced metrics.

For direction controls the random and Fisher axes match the learned write norm. Fisher sign is oriented by its dot product with the learned direction, without reading outcomes. The future-displacement comparator uses native masked pre-normalization states at successive boundaries. Analyze amplification with the hidden-state response and task score separately, since a high-gain state response need not align with the task gradient.

`e6_release.py --results results/e6 --e4 results/e4 --reserve data/e6 --log after_e4.log --output releases/e6` verifies all ten fits and the matched cohorts before packaging the weights and predictions. The read-control and supervision summaries resample matched development questions within each task. The context and lesion summaries resample the original paired items and report the dose difference alongside the native lesion and treatment interaction.

On the same GPU job, `e5_deployment.py` replays the legal K4 E4 schedules with the deployed read/write operator on the registered E4 selection rows. The audit stores scores and the largest cumulative realized BF16 write per token for each unscaled and development-scaled candidate. The candidate freeze binds its evidence before any sealed test is read.
