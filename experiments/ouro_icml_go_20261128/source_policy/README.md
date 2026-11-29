# Prospective source-policy adapters

This package implements the CPU side of the signed two-source decision in the prospective design. It consumes model captures and future fit receipts. The roster, target protocols, prompt and token normalization, runtime adapter, compute cap and fitted outcomes come from the study's independently approved artifacts. The study retains custody of the code and manifest digests, training permissions and time attestations.

## Operator sequence

Run `python -m source_policy` from the parent directory. Each publish command prints the SHA-256 of its output and refuses to replace an existing path. Use separately published digests as CLI inputs.

1. Register the hash from `python -m source_policy implementation-digest`, the public design and the private outcome-gold commitment. Launch each role with its approved mounts. Keep original source labels and the private outcome-gold envelope outside selector, fitter and scorer mounts. Retain the outcome text and choices on a separate custodian mount for the scoring stage.
2. Capture the source and target-teacher gradients from the locked pseudo-objective. Use `source_policy.forecast.derive_source_write` before capturing natural, shuffled, zero-dose derivative and fidelity results. Publish the capture index and run `forecast`. The selector reads an outcome ID and text-hash index to check screening boundaries. It can run while the complete gold-stripped outcome prompts and the private labels are both absent.
3. Start both registered fits per family after independently publishing the forecast hash and timestamp. The fit-only workers consume the frozen sources and orders, then publish their weights, fitted writes and work receipts. Publish the roster-wide checkpoint seal once every registered family and seed has passed verification.
4. Start a fresh scoring process after the roster-wide seal. Mount the sealed fits read-only, grant this process the protected no-gold outcome prompts and write scores and fitted fidelity into a separate output root. Collect the score index and run `bind-fits` to verify both evidence roots and exact prediction coverage.
5. After independently publishing the blind gate, run `analyze` under the outcome custodian with permission to open the private gold envelope. It reconstructs the gate before opening the gold, then calculates the family average, paired family jackknife and registered paired target-ID sensitivity. The protocol-level reports allow LIAR targeted accuracy and MCTest untouched transport accuracy to be reported separately.

`python -m source_policy COMMAND --help` lists exact options. The code validates chronology against attested times supplied by the operator. Publish the forecast digest and time in the study's independent audit channel before authorizing model fits. SHA-256 verifies byte identity. Attestations and access controls depend on the project operator.

## Binding and record formats

All artifact references are `{"path":"relative/file","sha256":"64 lower-case hex characters"}` and are resolved within the supplied input, capture or fit root. Input hashes cover the entire file byte sequence. Canonical outputs and analytic write hashes use UTF-8, sorted JSON object keys, comma and colon separators without spaces and one trailing LF. Roots may reside on separate hosts with byte-identical artifacts. The Python fixture in `test_source_policy.py` builds a complete miniature run.

| Artifact | Required content |
|---|---|
| Design | `version` (1), `implementation_sha256`, `model`, `recipe`, `bindings`, `roster`, artifact refs `probe`, `fidelity`, `outcome_index`, `outcome`, and `gold_commitment_sha256`. |
| Model | Architecture, `checkpoint_sha256`, `read_axis_sha256`, `mask_sha256`, `depth`, `write_dimension`. |
| Bindings | Artifact refs for `provenance`, `eligibility`, `formatting`, `packing`, `adapter` and `queue_audit`. Live Ouro additionally requires `execution_isolation`. The upstream eligibility audit certifies lineage, stable hash sampling, group screening and decontamination. |
| Roster | One entry per independently approved family, with `family`, `source_id`, `source_panel` ref and two `jobs` with distinct `seed`, a signed `order_sha256`, `padded_token_loops` and `steps`. Add `order_mode: "opaque_alias_v1"` to a family approved for an opaque projection and add the signed `opaque_order` attestation ref to each job. |
| Source panel | `family` and 512 `rows` with `id`, `text`, screened `text_sha256`, `group`, ordered `choices` and `rotations`. Each rotation lists content indices in displayed-slot order. |
| Probe panel | `protocols` entries with `id` and exact `denominator`. Rows have `id`, `text`, `text_sha256`, `choices`, `rotations`, `protocol`, `match_stratum` and `donor`. The locked donor map is a derangement within each protocol and stratum. |
| Fidelity panel | Prospective Ouro requires `version: 1`, `mode: "stored_token_ids"`, `tokenizer_sha256` and `rows`. Each row contains the exact article `id`, screened window `text_sha256` and 129 integer `token_ids`. Text-only fixtures may use a `rows` object with `id`, `text` and `text_sha256` in every row. |
| Outcome index / outcome panel | Identical `protocols` lists. Index rows have `id`, `text_sha256`, `protocol` and `choice_count`. The full panel replaces `choice_count` with `text` and ordered `choices`. |
| Private gold | An envelope with a fresh `nonce` from `secrets.token_hex(32)` and `rows` with `id` and a zero-based content index `gold`. Custodians publish only its byte digest until analysis. |

The `recipe` fields are explicit. Supply `optimizer` with `beta1`, `beta2`, `epsilon`, `learning_rate`, `weight_decay`, and `pseudo` with `target` (`rotation_soft` or `rotation_argmax`), `tie_rule` (`first_content` or `last_content`), `floor_rule` (`drop_below` or `clip_weight`), `confidence_floor`, `confidence_power` and `normalizer` (`item_count` or `sum_weights`). Also supply `rotation_counts` by string option count, `protocol_gap_metric` (`total_variation` or `teacher_kl`), `protocol_gap_order`, `reference_norm` (1.1683619), `fidelity_limit` (0.05), `selector_cost_cap` with `mode` (`capped` or `uncapped`) and a common `padded_token_loops` limit, `work_regime`, `steps` and `bootstrap` with `draws` and `seed`. Use `fixed_updates` with 840 steps for the primary. An independently registered `equal_work_sensitivity` uses `steps: null` and locks each job's update count and the same padded token allocation for every job.

## Model capture and fit contracts

* The capture index binds `design_sha256`, a `target_teacher` artifact and exactly one artifact per family in `families`. A family capture repeats `design_sha256` and `family`, and contains `source`, `target`, `fidelity`, `costs`, `uncapped_costs` and `write_sha256`.
* Source and target-teacher observations contain `id`, `teacher_logits`, `native_logits` and `objective_gradient`. The per-rotation teacher scores are in displayed-slot order. Supply scores after the locked candidate-token normalization, before softmax. Native scores are in content order. The objective gradient is the unweighted pseudo-target cross-entropy gradient at zero write, with the frozen teacher detached. The CPU adapter computes weights and normalization, archives per-input NLL and keeps the sign of the first AdamW update. Standard AdamW decay contributes zero at the zero initialization. The target surrogate forms the same per-protocol gradient and macro-averages gradients before applying the same AdamW map. Its score is signed cosine similarity of the source and target directions, with a zero vector contributing zero similarity.
* Target observations contain `id`, `natural_logits`, `shuffled_logits`, `zero_dose_logit_derivative`, `natural_dose_sha256` and `injected_dose_sha256`. The vectors use the common content order. The derivative is with respect to the multiplier on the registered natural write at zero. The CPU adapter converts it to a derivative of teacher-weighted log-softmax. Dose hashes refer to the actual serialized exchanged operand, computed under the registered adapter's locked convention. The adapter retains the recipient, write direction, mask and every other registered model condition in both passes. It verifies the actual intervention, including placement and dtype. The CPU layer checks the donor binding and calculates natural and shuffled effects against the same native scores.
* Fidelity observations contain `id`, `tokens`, `native_nll_sum` and `controlled_nll_sum`. Stored banks also require `token_ids_sha256`, the canonical hash of the exact sequence. The score weights by token and requires the same article IDs, baseline NLL and token count in every arm. Confidence and protocol gap use each source's unweighted mean across its 512 probes. Finite, shuffled and first-order effects average within protocol then equally over probe protocols.
* Costs use `padded_token_loops`, `cpu_seconds` and `gpu_seconds` per family and selector. Report the total that selector would require including shared prerequisites. The loader checks the same declared work limit for each capped selector. If collected, use the same fields in `uncapped_costs` for the separate cost comparison. A null value records that these measurements are unavailable. Historical human-gold policies must be run under separate access contracts.
* A live fit-only receipt contains `design_sha256`, `forecast_sha256`, `family`, `seed`, starting and closure UTC times, mount attestation events, refs for `fit_lock`, `checkpoint`, `training_order` and `fitted_write`, and `work` containing `questions`, `padded_token_loops`, `updates` and `wall_seconds`. The scorer separately binds the fit receipt, checkpoint and global seal, outcome index and prompt SHA, blind score phase times, fidelity and predictions. Predictions preserve the signed ID order and contain every content score. The fitted write is a JSON vector.
* The forecast retains exact tie groups, score and cost fields, per-item teacher and proxy probabilities in log or probability form, winner margins and pairwise prefit `H` at `kappa=1`. The blind fit gate reports per-seed write direction agreement and fitted fidelity. An audit of probe-to-target transport, teacher error and proxy-to-fitted flips also needs separately registered proxy scores on the outcome inputs under the same candidate adapter. The primary estimator requires the registered fitted predictions and gold only after the gate.

## Verification

The synthetic test uses no model or GPU and exercises all three CLI stages. The family interval uses SciPy and the optional paired target resampling uses NumPy.

```text
python -m unittest -v source_policy.test_source_policy
```

## Pinned Ouro runtime

Run `python -m source_policy.ouro_runtime COMMAND --help` for the deployment CLI. This adapter accepts the byte-pinned Ouro-1.4B Base revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`, its nine model and tokenizer files, and the signed pilot checkpoint with SHA-256 `031cdc280bf88993ebd5d448ed41d3217b1aa13fe4b23844f0495407ea63d4d6`. The CLI verifies every file before the model loader can import archive code. It extracts only the pilot's mean read vector. The backbone uses BF16, four completed recurrence passes, and historical Transformers 4.55.4. The write is computed in FP32 before casting the receiving state back to the deployed dtype.

The runtime design's model lock uses architecture `ouro-1.4b-base`, the archived weight SHA `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af`, `read_axis_sha256` `19222e62ee0765d702fa523db1bbef4aa37d541545b217c8b62735f990859d78`, `mask_sha256` `ac26ce4ac06e27a8da3311b43358b70f251b64d2ea2e75a4ab85a5c179f4f592`, depth 4 and write dimension 2048.

The forward hook fires immediately before the third normalization. Letter scoring edits the last non-padding prompt position and takes the requested letter logits. A registered continuation format edits each answer-token predictor on that option's causal branch. Fidelity edits only valid next-token predictor positions and uses vocabulary NLL on those tokens. The archived 0.45 RMS cap applies before each natural or probe dose. The matched shuffle exchanges realized normalized scalar operands while retaining the recipient norm, write axis and floating-point residual. The runtime checks identical donor geometry. Multi-token candidates require an independently approved matching rule with the same active predictor count in every corresponding branch. The first-order arm archives both score vectors from the signed symmetric offsets around zero on the post-cap natural write and reports a centered finite-difference approximation.

The signed WikiText-103 release retains original text and offsets and proves that its ordinary text encoding reproduces the selected 129 IDs per article. The prospective runtime takes the separate stored-ID projection as input. It consumes the committed IDs directly. The bank must have 512 unique article IDs, the pinned tokenizer digest, and vocabulary IDs from 1 to 49,151. The formatter requires `fidelity_overflow: "error"`, a maximum input length of at least 128 and the pinned pad ID of 0. For every article it uses tokens 0–127 as inputs and tokens 1–128 as targets, with all 128 positions active. Both forecast and blind fit gate bind the bank file SHA-256 and require 65,536 targets per run.

| Execution binding | Required content |
|---|---|
| `adapter` | JSON with `version: 1`, `model_revision`, `environment` containing exactly `torch`, `transformers`, `device`, `dtype` and `attention`, and `finite_difference_epsilon` strictly between zero and one. |
| `packing` | `maximum_sequence_length`, `maximum_padded_token_loops_per_forward`, `head_chunk_size`, `pad_token_id`, `effective_batch`, `microbatch_size`, `gradient_clip` (number or null) and `snapshot_every`. |
| `formatting` | `version: 1`, named `formats`, `source` by family, `probe` by protocol, `outcome` by protocol, and `fidelity_overflow` (`error`, `head`, or `tail`). The source and probe selections name `candidate` and `teacher` formats. Outcome selections name a `candidate` format. |
| Candidate format | `mode` (`letter` or `continuation`), `prompt` (fields `text` and `options`), `option_row` (fields `label` and `choice`), `option_separator`, `continuation` (fields `label` and `choice`), ten ordered `labels`, `normalization` (`sum`, `token_mean` or `character_mean`) and `overflow` (`error` or `left`). Literal continuation boundaries must preserve the encoded prompt bytes. |

The runtime includes these entry points.

1. `archive-check` verifies the complete local checkpoint and prints the model, read and mask digests.
2. `plan-order` reads an input draft bound to the approved formatter and computes the two seed-specific 840-step orders before the final prospective design is sealed. Put each returned order digest and padded token-loop count into its signed job and retain the exact order bytes. Hash-sort stable item IDs within each epoch. Then pack each effective batch in that order, splitting microbatches at the signed padded forward limit. The fit verifies the complete order and work allocation before its first update. Within-source examples and targets come from the same 512-row panel that produced the sealed pseudo-objectives. The two starting writes are identically zero. The seeds select the order only.
3. `capture` takes the approved design and produces the `CAPTURE_INDEX.json` consumed by the existing `forecast` command. It checks common work limits before model forwards, computes the weighted source direction with the existing policy reducer, and measures work and time for the predictor components. Billed per-selector compute includes shared prerequisites and counts K4 padded forward token-loops. Backward time is measured separately within gradient component timings.
4. `fit` accepts one registered family and seed, the sealed forecast bytes, and the signed order. It locks one writer per fit directory and saves an atomic AdamW snapshot at the specified update cadence. A restart may replay updates after the last durable snapshot. Completed fits publish immutable `controller.pt`, `fitted_write.json` and `FIT_ONLY_RECEIPT.json`. The receipt records accepted training updates and preflight token work. Retain worker logs when measuring extra work lost to interruption.
5. `seal-checkpoints` checks every registered job in the manifest's family and seed order. Supply the independently attested seal time with `--at`. The seal commits the fit receipt and weight hashes, accepted work, and the outcome index digest. A missing or modified file blocks the entire seal.
6. `score` uses `--checkpoint-seal`, `--checkpoint-seal-sha256`, `--outcome-root` and `--score-root`. It verifies the complete seal and score start time before opening the protected outcome prompts. It checks this seed's read axis and fitted write against its immutable checkpoint and records fitted fidelity against the same frozen bank. A fresh score output root can hold a later, documented rerun using the sealed checkpoints.
7. `score-index` assembles complete scoring receipts in the same registered order. Provide it to `bind-fits` and `analyze` with `--score-index`, `--score-index-sha256`, `--checkpoint-seal`, `--checkpoint-seal-sha256`, `--fit-root` and `--score-root`. These commands use the public item index to check score coverage. The protected prompt mount is specific to `score`. The private gold path is specific to `analyze`. Legacy combined inputs produce gates marked `combined_fixture_only` and cannot certify the pinned prospective Ouro run.

The `execution_isolation` artifact is `{"version":1,"roles":...}`; copy the exact role-to-mount map from `source_policy.custody.ACCESS_MODES`. Model-worker commands and the live `forecast` reducer take `--access` and `--access-sha256` for the worker attestation with `version`, `role`, `contract_sha256`, `worker_id`, `job_id` and `mounts`. Each mount entry records `identity` and `mode` (`ro` or `rw`). Record the actual mount identity and access mode from the launcher, with the stage's sealed timestamps and evidence. The code validates the declared allowlist, disjoint data/output roots and receipt chain. Physical enforcement comes from separately mounted OS roots. The scorer's outcome mount carries the signed no-gold text and choices only. Keep old predictions and reconstructible input caches outside selector and fitter mounts.

### Opaque source schedules

The signed alias projection changes the visible IDs and retains every original occupied slot. In restricted custody, compile both panels using the same pinned formatter, tokenizer and packing. Use `training_order` on the native panel and call `translate_opaque_order` with that order and the verified 512-item bijection. The helper replays the native generator, checks that corresponding compiled branches are identical, translates the occupied IDs and independently inverts the slot translation. Keep the original schedule, crosswalk, source archive and private replay receipt under custodian control.

Publish the canonical translated schedule and the record produced by `opaque_order_attestation`. Put the schedule SHA-256 in the job's normal `order_sha256` and the attestation path and SHA-256 in `opaque_order` before authenticating the final design. The public attestation binds the family, seed, order algorithm and generator digest, native panel and native order digest, worker panel digest, translated schedule digest, private replay digest, formatter, packing, tokenizer, depth, steps, questions and padded token-loops. It contains no native IDs or crosswalk.

An opaque worker receives the worker panel, public attestation and translated schedule. It verifies the signed bytes, exact epoch coverage and duplicate-free final prefix, and recomputes the effective batches, greedy microbatches and token-work counts from the signed slots. Its fit lock binds both the schedule and the attestation, and the resume binds that lock. `plan-order` accepts native families, whose original deterministic generator is unchanged. The signed design and the trusted publication channel provide attestation authenticity. [Signed opaque schedule decision](../PROSPECTIVE_OPAQUE_SCHEDULE_DECISION.md)

The CPU runtime tests verify archive code/tokenizer hashes, exact FP32 arithmetic against the pinned pilot controller, label-blind capture and receipt routing, and an interrupted 840-update fit against an uninterrupted fit using a synthesized K4 model. They do not require the full model weights.

```text
python -m unittest -v source_policy.test_source_policy source_policy.test_ouro_runtime
```

The isolation CPU fixture exercises fitting and interrupted resume with prompts absent, then scores only after the complete seal. It verifies wrong chronology, missing and modified checkpoints, prompt SHA and schema failure, unchanged training artifacts and the final blind gate.

```text
python -m unittest -v source_policy.test_execution_isolation
```

The opaque schedule fixture checks authenticated same-work permutations, wrong seed or panel, altered batch boundaries, full epochs and the final prefix. The execution isolation fixture also completes a mixed native/opaque roster with the native source, crosswalk and private replays unavailable to the fitting worker.

```text
python -m unittest -v source_policy.test_opaque_order source_policy.test_execution_isolation
```

The exact-token tests include a synthetic slice from the pinned tokenizer whose decoded string produces different token IDs when re-encoded. This fixture checks the runtime splice and does not change the signed round-trip criterion for admitting WikiText articles. The tests use fixed NLL stand-ins and require no model forward.

```text
python -m unittest -v source_policy.test_stored_fidelity
```

### Common cap engineering replay

The separately signed common-cap sensitivity uses the longest complete-update prefix under one allocation. `common_cap.plan_common_cap` builds the plan from complete 1,680-step schedules, and `verify_common_cap_plan` and `verify_common_cap_order` replay the roster decision and each worker prefix. Keep native IDs and the alias crosswalk in custody for translated schedules.

`python -B -m source_policy.ouro_runtime plan-common-cap` consumes a SHA-bound index with `version`, `primary_design_sha256` and `jobs`. Each job supplies `family`, `seed` and a `full_order` artifact reference. An opaque job also supplies its 1,680-update `opaque_full_order` custodian attestation reference. Both refs are relative to the signed inputs root. The CPU command checks the existing primary design, pinned tokenizer, complete panel and worker packing. It verifies each 840-update prefix against the primary design and replays the common cap over all registered jobs. Bind the result at forecast closure with `--common-cap-binding` and `--common-cap-binding-sha256`. `bind_shared_forecast` checks that both regimes refer to the same sealed scores, with the cap fingerprint and earlier timestamp. [Signed decision](../PROSPECTIVE_COMMON_BUDGET_DECISION.md) · [Draft replay](../prospective_registry/DRAFT_COMMON_CAP_AUDIT.json)

All later stages keep the original design and forecast bytes. For a cap fit, pass `--regime common_cap`, `--cap-fit-root`, the binding arguments and the registered `--full-order-path` and `--full-order-sha256`. `--order-path` and `--order-sha256` are the exact selected prefix relative to the cap fit root. A primary fit uses its existing arguments and separate root. The cap worker validates the full work trace and its signed prefix against the compiled worker inputs before optimization. Its fit lock binds the budget, actual work, underfill and stopping point. `seal-checkpoints` uses both fit roots and the binding to publish one joint seal for a marked forecast.

The scoring role verifies that joint seal before opening prompts. Put both disjoint fit directories under the read-only `sealed_fits` mount. Run `score` and `score-index` for each regime using `--regime`, `--cap-fit-root`, the binding arguments and a separate `--score-root` for each. `bind-fits` and `analyze` use the primary score index via `--score-index`. Pass `--cap-score-root`, `--cap-score-index` and `--cap-score-index-sha256` alongside the joint seal, cap fit root and binding. Both sets of scores must close before the gold join. The report retains the fixed-update comparison as primary and labels common-cap outcomes as sensitivity. CPU end-to-end tests cover the joint route. Actual source approval, mount attestation, model capture and GPU trials still require the final signed production assets.

```text
python -B -m prospective_registry.audit_draft_workloads --common-cap --output <new-draft-receipt.json>
python -B -m unittest -v source_policy.test_common_cap source_policy.test_common_cap_binding source_policy.test_common_cap_fit
```

### Outcome diagnostics for source choice

Register the outcome teacher before forecast closure by adding an `outcome_proxy_capture` artifact reference to the adapter settings. The artifact binds the outcome index and formatter, assigns a Native letter teacher to each outcome protocol, and supplies a fixed slot-to-content rotation list for each outcome ID. The registration uses IDs and choice counts. The protected prompts stay with the scoring role.

After every declared fit and blind score closes, `python -B -m source_policy.ouro_runtime capture-outcome-proxies` verifies the seal and complete score indices. It scores the Native rotation teacher once per outcome, then evaluates each source's forecast write with the same candidate formatter used for fitted outcomes. The command publishes ordered proxy rows, a separate work ledger and `OUTCOME_PROXY_INDEX.json`. The scorer's access attestation and exact primary and, when present, common-cap score indices are recorded. A second complete capture is rejected for the same output root.

Give `bind-fits` and `analyze` the capture through `--outcome-proxy-index`, `--outcome-proxy-index-sha256` and `--outcome-proxy-root`. The blind gate binds the capture and computes the probe and transport differences and the per-seed margin and flip diagnostics. After the gold join, the report computes the four error terms and verifies that their signed sum equals the observed error. The analysis checks the registered fitted seeds, original content coordinates and reported fitted accuracy. Its strict ordering certificate is retrospective. Both regimes use the original rankings, and the additional diagnostic work is recorded separately. [Theory and definitions](../SOURCE_POLICY_THEORY.md)

```text
python -B -m unittest -v source_policy.test_error_budget source_policy.test_outcome_proxy_capture source_policy.test_common_cap_binding
```

## Huginn K32 receiver CPU proof

`HuginnFinalCore` runs one uncached batch through Raven-0125 at revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c`. It reuses the archived receiver to apply the fixed-read, clipped Rank-1 write to the input of recurrent call 31, before the linear adapter and four core layers. It returns FP32 head logits in the supplied predictor order. Optional receiver captures contain detached pre-write states. The caller supplies a frozen model, a fixed FP32 read direction and an explicit initialization seed. The core receiver and head selection are installed for a single forward. Serialize calls on the same model.

Use one row per already-compiled branch with native right padding and unique active predictors per row. Comparisons must use the same token shape, row order, packing and seed within each recipient, since Raven samples its state at the packed shape. K32 inference uses `(32, 0)`. A write or dose requiring gradients uses `(31, 1)`, with autodiff through the last core call, coda and head. A dose is a signed scalar or one FP32 value per packed predictor in `[-1, 1]`.

The donor operand stores each full-dose, post-clip signed component along the write direction, normalized by its donor receiver norm. Exchange checks per-row predictor counts and the digest of the read and write vectors. Substituting the donor operand preserves each recipient's residual orthogonal to the write direction and uses that recipient's norm before casting back to the backbone dtype. Match branches and predictor slots in order before calling the primitive. The CPU proof covers FP32 derivatives and FP32/BF16 receiver parity with miniature random weights. Source placement, a prospective read axis, donor matching, full-size numerics, KV-cache decoding and CUDA remain outside this proof.

Run with Python 3.11 or later and Transformers 4.49.0. Tests use the local pinned Raven source and synthetic token IDs.

```text
python -B -m unittest -v source_policy.test_huginn_capture
```
