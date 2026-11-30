# Temporal–spatial rank in Ouro · fixed first round

The first round follows E1 → E2 → E3 → E4 → E6 → candidate and prediction freeze, then E5/E7 and the new-method arms of E8. All new training uses seed 42. Official comparisons use one checkpoint and the unchanged V6 Official-7 scorer. E1 is a development atlas and its arms do not select on official results. The open-ended Goal begins after all eight experiments and the first-round report are archived.

## Basis

- Ouro-1.4B Base, ByteDance/Ouro-1.4B revision 574fa66cb8bf5abdc979642d01cf2b79b16bfab1. The exact V6 snapshot correspondence is documented in the previous archive's V6 comparison audit.
- V6 scoring: ARC and CSQA use complete answer content and character normalization. MMLU uses the native V6 letter prompt and final-predictor mask. Wiki uses active-token writes with teacher-forced next-token observation, and FP32 native probabilities for E1 KL. These E1 metrics retain the cohort and protocol that generated them.
- A boundary indexed k occurs after k native loops and before the shared RMSNorm at that boundary. For K>1 E1 considers k=1,…,K−1. The historical K1 control intervenes after physical layer 21 and stays outside the recurrent-time analysis.
- Each paired fixed-origin condition starts from the same receiver state and adds the same representable BF16 tensor before the remaining native suffix. State and physical write differences are measured on the actual receiver tensors. The other two views index the same measurements by relative depth and by the final-loop-history rule. They are separate views with shared observations.
- Dynamical Transport documented rotation and a retained task-useful orthogonal component for some single-pulse controls. Minimal Functional Feedback documented prediction-token masks and the last-loop injection benefit. Neither establishes same-input full-vocabulary temporal rank, task–Fisher complementarity under matched dose, or causal cancellation with an exact cached echo. Those are measured separately here.
- Historical pseudo-label training selected the ARC `self_arc_hardpseudo.s26112681` checkpoint. The source recipe uses the first 860 accepted items of the frozen ARC teacher bank, 840 updates, a rotating MC teacher and confidence weights with floor 0.05. The V3 feature folds recover the 1,013 official-train IDs. Replaying the original formatter in upstream order produced byte-identical contents, documented in [HISTORICAL_ARC_POOL_RECOVERY.json](HISTORICAL_ARC_POOL_RECOVERY.json). Historical V4 rotates the ordered bank with mini-batches of eight, distinct from the V6 posterior cache for the first 860 unfiltered ARC rows. `prepare_teacher.py` uses the archived V4 scorer to reconstruct the exact recipe before any newly seeded training arm.

Use the bundled `run_arc_archived.py` for the `--run-arc` and `--encoder` paths in the training commands. It contains the two source functions consumed by the fitters, `encode` and `pack`, from the historical runner used in this experiment. The complete source runner on the experiment host has SHA-256 `a88756386f7664baafe6b492b179f9d1f65dc21dde88a6ab5ae1c1816a2c54ac`.

## Historical ARC training inputs

From this directory in a full checkout, set `model` to the pinned Ouro-1.4B snapshot above. The recovery command uses the four published V3 ARC folds, the published source audit, and the archived official training Parquet. It runs on CPU and verifies the exact original row order and serialized file before writing. The second command replays the historical V4 rotating teacher on GPU.

```bash
model=/path/to/574fa66cb8bf5abdc979642d01cf2b79b16bfab1
v3=../ouro_functional_controllability_v3_20261126
suite=../looped_stage1_trajectory_audit_seed2021_v1/extensions/baseline_suite_20261025_seed2021
pool=data/e4_original_arc/arc_challenge.jsonl
python recover_training_bank.py \
  --audit "$v3/stage4_d3/FOURTEEN_SOURCE_POOL_AUDIT.json" \
  --features "$v3/artifacts/d3-feature-snapshot-01.tar.gz" \
  --official "$suite/data/snapshots/allenai--ai2_arc/ARC-Challenge/train-00000-of-00001.parquet" \
  --tokenizer "$model" --output "$pool"
python prepare_teacher.py --pool "$pool" --model "$model" \
  --v4-common ../ouro_relmt_cfit_v4_20261127/code/v4_common.py \
  --output data/e4_original_arc/V4_TEACHER_REPLAY.json
```

## E1 execution

```bash
bash run_e1.sh /path/to/icml_v6 /path/to/pinned-ouro-model /path/to/csqa-train.parquet results/e1
PYTHONPATH=/path/to/icml_v6 python e1_summary.py results/e1
```

CSQA comes from the pinned `tau/commonsense_qa` training split; the V6 CSQA validation split is an Official-9 task and remains reserved for evaluation. ARC and MMLU draw labeled development records from their validation splits. E1 uses 96 items per task and 72 documents from the V6 WikiText fit pool after index 383. The mechanisms have separate reserved IDs. Goal confirmation bank B is a further independent freeze, and these E1 development and mechanism selections cannot substitute for it.

The E1 checkpoint publishes one JSON shard per physical batch. Each completed shard contains all predeclared depths and interventions. E1 runs all five coefficient values: the shared native computation supplies the exact zero coefficient at every station. E1 score ribbons include signed coefficients, fixed amplitude, and a fixed random seed-42 direction that matches the learned nominal-write norm at each receiver. The random and constant controls report actual write norms, which can differ from unrounded nominal norms under BF16.

## E2 and E3

E2 reports per-input spectra of hidden-state and Fisher-centered logit response Grams, finite two-pulse residuals, and full echo controls at legal one-, two-, and three-loop intervals. The energy-weighted effective rank uses the entropy of squared singular values and is separate from stable rank and participation ratio. The runner publishes the aggregate only after confirming all registered rows and control cells.

The E3 confirmation cohort reserves 96 examples per task and 72 Wiki documents by continuing each immutable seed-42 source order after the E1 and E2 identities. Reservation validates disjoint identities before producing any model outcomes. The analytic fit estimates benefit and language-response Gram separately on development inputs. At most four stations permit enumerating signs and active supports; ellipsoid-only, simplex-only, and jointly active solutions are considered on each face. Finite development optimization uses a fixed sign/magnitude grid. The confirm phase accepts only a prior coefficient, dose, and prediction lock. Each active comparison uses one amplitude for the entire panel. Degenerate zero schedules record the inability to match a nonzero dose. E3 confirmation cannot serve as Goal bank B.

Dose-capacity and trial-amplitude calls retain the original packs, native recurrence, intervention arithmetic and per-input BF16 dose reducer. They skip the LM head when calibration only reads the dose. E3 still scores every candidate at its chosen amplitude and validates that its physical dose reproduces the calibration measurement. Confirmation reuses the same native references and matching intervention results across q conditions at the same K. The E3 freeze includes a separate count of dose-only, native-scored and edited-scored forwards.

E3 writes each completed calibration depth and each confirmation arm atomically. These files bind the source predictions and input identities, while the global pre-outcome freeze remains a prerequisite for any held-out intervention. E4 optimizer resumes retain the lock, update count and example exposure for the original cell.

## First-round gate

`publish_releases.py` can follow the completed server manifests and push each release to this research branch. It expects an external Python SSH transport exposing `connect()` and an explicit server work directory. The transport stays outside the repository. The publisher verifies the copied bytes, the Git objects and the GitHub branch before it confirms each upload.

After publishing the complete E1–E8 result bundles, run `python first_round.py --revision HEAD --output FIRST_ROUND_REPORT_ZH.md` from the experiment directory. It reads the verified GitHub revision, checks the released experiment artifacts and verifies that the depth forecast and formal evaluation use the same frozen checkpoint. Publish the resulting synthesis before starting the open iteration. The independent Bank B inputs stay sealed for the final candidate.
