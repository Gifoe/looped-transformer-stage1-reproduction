# Huginn K32 official MMLU confirmation

This package scores the frozen V5 S0 ARC HumanGold and S1 ARC ZeroLabel controllers and a fresh Native on the same Huginn-0125 K32 scorer. The official parent protocols provide 14,042 MMLU zero-shot candidate questions and 12,032 MMLU-Pro zero-shot generation questions. Both task populations and both unchanged V5 checkpoints are included. The pretrained Huginn weights are acquired separately.

## Runtime and model staging

Use Python 3.11 or later, CUDA BF16 PyTorch, Transformers 4.49.0, NumPy, SciPy, PyArrow and Requests. The original scorer used PyTorch 2.7.1+cu128. The run freeze records the installed runtime and exact archived source artifacts.

The released model is `tomg-group-umd/huginn-0125@bb6621b65e90b6a4b9b29ef88dc83866d450470c`. Download the twelve files named in `assets/MODEL_LOCK.json` into an independent data-disk directory. Its four weight shards occupy 15,645,600,384 bytes. `vendor/fetch_huginn.py --metadata assets/HUGINN_RELEASE.json --out "$model"` can resume partial downloads and supports range workers. The fetcher writes its own lock. After matching the individual digests, copy the supplied byte-identical `assets/MODEL_LOCK.json` to the model directory. Its SHA-256 is `3e832c566852cd7bbbb4e009e21c5a0b3d074d5320dfd6e738b6ce1f7daee15c`.

```bash
python run_huginn_confirmation.py validate
python run_huginn_confirmation.py validate --model "$model" --tokenizer assets/tokenizer
python run_huginn_confirmation.py score --model "$model" --out "$results" --task mmlu
python run_huginn_confirmation.py score --model "$model" --out "$results" --task mmlu_pro
python run_huginn_confirmation.py aggregate --out "$results"
```

`validate` uses CPU only. The tokenizer check regenerates actual packing fingerprints, checks 1,014 historical MMLU forwards and 1,840,735 padded tokens, verifies exact MMLU-Pro token-length batching order, and checks checkpoint tensor format. Both `score` commands run all three arms for the selected task and can resume at verified shard boundaries. Run them sequentially when using the same GPU and output directory.

`CONFIRMATION_FREEZE.json` records the model, tokenizer-dependent packing, archived evaluator hashes, intervention identity, analysis and runtime. MMLU-Pro uses the historical Raven static-cache generator at eight tokens. The runner confirms static/dynamic decoder agreement, retains chosen token IDs and logits, and uses the historical parser. The aggregate verifies ordered per-question predictions and both parser and decision metrics, then reports paired differences, exact McNemar tests, and stopping and format outcomes.

## Recipe provenance and endpoints

The two V5 fits use one common ARC source sample of 600 items, training seed 26112701, 280 optimizer updates and the depth sequence 8, 16 and 32. The V5 code takes the first 600 parse-valid items after `Random("src/arc_challenge/26112799")` shuffling. Its primary source path points to the 1,013-row Loop-Aware ARC pool pinned in V3 with SHA-256 `a3ed38841e8af49d04be6977777b61bf91217dd37ea2c909f8bd1054b6a630da`. The V5 release retains both controller weights and arm summaries. The full source-pool bytes and ordered 600 IDs were not independently recovered. The S0/S1 treatment is a recipe contrast. S1 applies confidence-weighted pseudo-label CE, and arm-specific batch shuffles make their training orders differ.

The primary endpoint is MMLU accuracy, comparing S1 against S0 on matched questions. Superiority requires the lower end of the 95% paired bootstrap interval to exceed zero. S1 against Native is a separate noninferiority contrast with a −1 pp margin and the same interval rule. MMLU-Pro accuracy and validity are secondary. The historical Native rows support exact population and packing checks plus an after-run numerical comparison. The confirmation uses a fresh Native arm on the same runtime as S0/S1.

The prespecified primary analysis uses the separate CPU companion `prespecified_analysis.py`, with 20,000 subject-stratified joint draws across the three arms. The companion binds the official 57-subject mapping, the same scoring freeze, its code and analysis runtime before reading current arm outcomes. Its S1 against fresh Native decision depends on a positive lower bound for S1 against S0. It records MMLU-Pro parse transitions, median generated length and first-EOS positions. The original scorer's 10,000-draw pooled summary is a sensitivity analysis. [Signed analysis decision](../HUGINN_PAIRED_ANALYSIS_DECISION.md) · [Locked Weste companion](PRESPECIFIED_ANALYSIS_PLAN.WESTE.json)

## Fresh six-task Huginn LoopCD comparison

The six other candidate benchmarks use a separate runner. Each task retains its full official request population, the original tokenizer and packing, and the K32 seed schedule. All three arms share the same recurrence trajectory. The Fixed strength and Adaptive cap are both 0.5. The [original CPU replay](SIX_LOOPCD_SCORER_CPU_VERIFIED.json) covers 17,695 questions and 48 probe batches. The [frozen technical probe union](SIX_LOOPCD_TECHNICAL_PROBE_UNION.json) adds 23 original HellaSwag batches for 30 complete questions, including eight anchors across four original shards. All four choices for each anchor occupy distinct physical batches and have unequal character denominators. Each task binds its exact complete-question IDs and reports exact decision agreement for every complete probe question.

```bash
python -B -m huginn_confirmation.run_six_loopcd_candidates probe --task "$task" \
  --model "$model" --lock "$probe_lock" --lock-sha256 "$probe_sha" --allocation-clearance "$probe_clearance" --out "$probe_out"
python -B -m huginn_confirmation.run_six_loopcd_candidates score --task "$task" \
  --model "$model" --lock "$score_lock" --lock-sha256 "$score_sha" --allocation-clearance "$score_clearance" \
  --canary "$probe_out/TECHNICAL.json" --out "$score_out"
python -B -m huginn_confirmation.audit_six_loopcd_paired --bundle-root "$bundle" \
  --index "$complete_index" --index-sha256 "$complete_index_sha" --out "$bundle/PAIRED.json"
```

Run these module commands from the parent directory. Weste has a verified staging copy in `loopcd_six_prepared_1d6b7b3638`. The [read-only server preflight](SIX_LOOPCD_CPU_READY.WESTE.json) replays all 17,695 question geometries, 71 probe batches and the package hashes with CUDA hidden. The score lock follows the passing local BF16 receipt and binds its digest, per-task geometry, analysis, model, software and physical GPU UUID. Use UTC timestamps ending in `Z`. Each full shard writes all three arms, so changing the lock or an existing shard fails revalidation. The final index binds all six completed result indices, scorer locks, technical receipts and allocation records. Its paths are relative to the bundle root. The analysis reports raw and character-normalized correct counts, rescues and regressions, 20,000 paired bootstrap draws per primary contrast, and Holm-adjusted exact McNemar p-values across the 12 primary contrasts. Inference timings and memory cover the joint three-arm computation. This design compares fresh Native, Fixed and Adaptive under one runtime.


## Archive provenance

The four critical historical receiver, decoder and scoring code files are exact archived bytes. `ARTIFACTS.json` also pins vendored companion code and all included data. `recover_mmlu.py` independently regenerates the archived 36,383,234-byte MMLU request file from the pinned upstream Parquet and verifies the full SHA-256. `package_confirmation.py` creates a reproducible gzip tarball with only these inputs and code.

[Cross-model receiver and archived results](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/0a47fc64ff5926e3f9dea13e6611c828c11d5a85/experiments/cross_model_functional_controllability_20261125) · [V5 Phase 2 controllers and training recipe](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/aac82bcf3c3c1ca140a4edc457e4feddc484262e/experiments/ouro_icml_v5_phase1_phase2_20261127) · [Historical request and decoder manifests](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/c0efc9d01b7fedc3f485156228a6253eb272d2e2/experiments/ouro_minimal_functional_feedback_20261123)
