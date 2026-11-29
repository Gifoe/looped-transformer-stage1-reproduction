# E8 historical reference coverage

`e8_archive.py` rebuilds `E8_HISTORICAL_CONTROLS.json` from the published V6 and transfer archives. It verifies split counts, reconstructs V6 integer correct counts, checks equal-task macro aggregation, and verifies rescue minus damage for the older paired results. The V6 table and the earlier transfer protocol remain distinct empirical records. None of the records contains an E8 temporal result.

V6 provides the Official7 aggregates for Ouro-1.4B Base from Wave 2, and Official9 aggregates for Ouro-2.6B Base, both Qwen models, and Llama from Wave 4. The V6 results cover Native, the full Rank-1 zero-label arm, Pareto, and FixW. Where published, these aggregates are reusable for the matching scoring protocol. The older transfer archive provides Native and historical T1 on 43,769 paired inputs per arm for Ouro-2.6B Base, both Thinking variants, and Huginn. Its candidate formats and generated MMLU-Pro protocol belong to that earlier study. [V6 source](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/3ec9f30e2e6ac23bf953aa4c1b53c0b68f88cd97/experiments/ouro_icml_v6_antigravity_20261128/results) · [Transfer archive](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/0a47fc64ff5926e3f9dea13e6611c828c11d5a85)

The E8 repeat uses the E7 panels, per-item outcomes and new common protocol. Ouro-1.4B Base reuses E7. Remaining work includes the missing panel and method cells, deployment of the fixed temporal recipe on the seven other backbones, and the representative mechanism tests. The earlier T1 used the same weights across Ouro backbones, whereas an E8 independently trained direction must be described as recipe transfer. Huginn's registered recurrence depths are 8, 16, and 32. The autoregressive reference uses one standard forward through the full model, with interventions mapped to physical layer depth.

## Executable frozen-recipe replay

`e8_fit.py` runs only after the actual K4 release checkpoint is frozen. It holds the signed coefficient values fixed and maps their positions between the first and last legal boundaries, using nearest placement with half-up ties. Ouro writes before the boundary RMSNorm. Huginn writes into the recurrent input before the next core step and retains its native prelude and coda. The dense models write before the designated decoder layer. The training recipe shares the E4 source stream, batch four, 840 steps and seed 42. Each independently fit temporal arm trains only the two vectors at the checkpoint's signed schedule. The same Huginn directions are evaluated at K8, K16 and K32.

Same-recipe refits of single-site Rank-1, Pareto-style and FixW serve as matched controls. Their results remain distinct from the original V6 aggregates. The refits use the last pre-recurrence boundary or the dense middle layer. Pareto adds the fixed WikiText trust loss, and FixW reads a normalized mean from training text at that boundary. The original T1 checkpoints were recovered for Ouro‑2.6B Base, both Thinking versions, and Huginn. The E8 runner adds them as explicit frozen comparison arms. Their bytes are bound in `E8_ARCHIVED_WEIGHTS.json`.

`run_e8_model.sh` scores all E7 populations and keeps one prediction shard per batch. The backend keeps a paired native initialization for the same Huginn input batch. For decoding it uses equal-length prompt groups and the release's static cache because the release bypasses external padding masks. Ouro-2.6B Base retains the archived Official9 choice batch sizes. `after_e7.sh` queues available pinned snapshots on the same GPU when E7 releases it. Additional snapshots and per-family mechanism replays are required before E8 closes.

Huginn generation forms these exact-length groups within a 128-request window. Before observing E8 results, tokenization of the pinned requests reduced the group count from 24,709 under the initial eight-request window to 17,827. Each parallel decode group still has at most eight sequences and 4,096 reserved cache tokens. The native and edited arms share group membership, decode seeds, and caps. The measured stage will report wall time. [Packing receipt](E8_HUGINN_GENERATION_PACKING.json)

Each arm uses the same E7 text requests, model-specific tokenizer, and generation cap. The Thinking checkpoints receive the same completion request as their Native replay, without a separate chat template. Choice scoring and free generation stay distinct. `prefetch_e8.py` stages the five absent snapshots at the revisions printed by the existing transfer locks and V6 prefetch logs. It updates the startable inventory only after every weight shard in that snapshot has the official byte length. The two large dense models use host shared memory for the temporary cache. The immutable revisions remain available for reproduction after an instance restart.

## Mechanism replay

`e8_mechanism.py` runs on Ouro-2.6B Base, Ouro-1.4B Thinking, Huginn, Qwen2.5-1.5B and Llama-3.1-8B. Other backbones whose main Official7 result drops below their paired Native result also receive the same diagnostic. That formal result determines only whether the diagnostic is needed. The fitted directions, coefficients and evaluation already remain frozen.

On each representative, use the same trained read/write directions and probe all three mapped K4 stations. Estimate full-vocabulary Fisher and hidden-state Gram matrices for each input at ε and ε/2, with raw and column-normalized spectra. On a fixed E1 development prefix of 24 ARC, 24 CommonsenseQA, 24 MMLU and 12 WikiText inputs, fit signed and nonnegative Fisher combinations with the development Pareto KL ceiling and choose the strongest signed single station. Use the same physical BF16 dose calibration rule from E3. Freeze coefficients and expected utility contrasts before replaying the independent E3 confirmation cohort of 96 inputs for each of the three tasks and 72 WikiText documents. For WikiText the writes are confined to next-token predictor positions, as in E7.

Ablations remove, flip, or reverse the most important fitted pulse's placement. The held-out report includes actual dose gaps, signed-vs-control paired utility intervals, rescue and damage counts, measured language disturbance and changes with half dose. If a schedule has no active pulse, its dose cannot match a nonzero control. Report this condition explicitly. The constrained diagnostic and the untouched frozen deployment schedule are evaluated separately. The E3 cohort is reserved for first-round mechanism work and does not serve as the final Goal bank B.

After the per-backbone runners finish, build the combined tables from the same inventory:

```bash
PYTHONPATH=/path/to/icml_v6 CUDA_VISIBLE_DEVICES="" python e8_report.py \
  --root results/e8 --e7 results/e7/E7_CORE_REPORT.json \
  --inventory data/e8/STARTABLE_SNAPSHOTS.tsv --output releases/e8
```

The report verifies all 24 panel counts against E7 and all model revisions against the frozen inventory. Its ten rows cover eight backbones and two additional Huginn depths. The Official7 deltas use each backbone's paired Native as the reference. The output includes SHA-256 identities for the source result files and keeps archived protocol scores with their original provenance.

After the aggregate exists, use `formal_release.py e8 --v6root /path/to/icml_v6 --inputs data/e7 --e8 results/e8 --archive data/e8 --log after_e7.log --output releases/e8`. This packages the original per-arm predictions and controller weights, verifies that alternate Huginn depths reuse the same controller, and retains the mechanism files. Ouro-1.4B Base references the audited E7 release.
