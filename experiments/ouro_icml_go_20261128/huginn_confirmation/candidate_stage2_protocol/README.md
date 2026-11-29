# Matched Huginn candidate input recovery

The seven historical Stage2 requests cover 31,737 questions. Their raw bytes and zero-shot manifests reproduce all seven archived digests. A CPU replay with the pinned Huginn tokenizer reproduces all seven Native forward counts and padded-token counts in the historical Huginn release. Replaying the 14,042-question MMLU task also reproduces the complete packing fingerprint of the fresh Weste evaluation, including 55 shards, 1,014 batches and 1,840,735 padded input tokens. [Input and packing receipt](requests/INPUTS.json) · [Historical scorer and manifests](https://github.com/Gifoe/looped-transformer-stage1-reproduction/tree/c0efc9d01b7fedc3f485156228a6253eb272d2e2/experiments/ouro_minimal_functional_feedback_20261123/stage2)

The eight MMLU Native canary batches come from that exact packing. Selection uses input dimensions, positions and a fixed hash. The batches retain all original rows, predictor positions and inference seeds. The selection has 100 distinct question IDs. The receipt binds the original MMLU plan and stored Native prediction digest. It supplies inputs for a later BF16 check. [Canary input receipt](requests/MMLU_NATIVE_CANARY_INPUTS.json) · [Signed BF16 parity criteria](../../paper/HUGINN_LOOPCD_BF16_CANARY_DECISION.md)

Rebuild the requests into a new directory from the project root. The original MMLU file stays in the locked Huginn confirmation assets.

```powershell
python -B huginn_confirmation/recover_candidate_stage2.py --output <new-requests-directory>
python -B huginn_confirmation/select_mmlu_loopcd_canary.py --output <new-canary-receipt>
```

The second command reads the verified requests and packing receipt in this directory. These commands perform CPU input recovery and packing. Matched LoopCD accuracy requires a separate run after Native numeric parity is established. The seven published LoopCD aggregates use their original evaluation context.

The MMLU candidate adapter captures the first and final states of one Raven trajectory. The first state receives a separate pass through the native coda and vocabulary head. A synthetic CPU test using miniature Raven weights verifies bitwise state and Native option-score agreement in FP32 and BF16. Guided option sums differ from the independent dense FP64 calculation by at most `4.29e-7` nats on that fixture. [Adapter](../loopcd_candidate.py) · [CPU receipt](../LOOPCD_MINIRAVEN_CPU.json) · [Fixture](../test_loopcd_candidate.py)

The final canary preflight binds the runner, input binder and archived scorer sources to the eight selected target maps. The Native archive checker also passed on Weste against all 14,042 closed Native rows and 56,168 stored option scores. Both stored argmax flags were reconstructed on every row. The archived inputs are ready for the separate hardware comparison. [Final CPU preflight](../MMLU_LOOPCD_CPU_PREFLIGHT.final.json) · [Native archive audit](../MMLU_LOOPCD_NATIVE_ARCHIVE_CPU.WESTE.json) · [Canary execution](../LOOPCD_BF16_CANARY.md)

With Python 3.12, CPU PyTorch 2.8.0, Transformers 4.49.0 and SciPy 1.16.3, run `python -B -m huginn_confirmation.test_loopcd_candidate` from the project root. The miniature weights and candidate text are synthetic. The production MMLU input receipt holds the actual packing comparison independently.

The remaining six candidate tasks contribute 17,695 questions. The full archived tensor packer reproduced all 2,550 batches, 4,110,770 padded input tokens and 11,972 Native vocabulary-head calls. A benchmark sharing each Native trajectory between both guided variants would use 131,544,640 K32 token-loop calls, 2,550 reference coda passes, 23,944 combined Native/reference head calls and 35,916 vocabulary normalizations. These are packing-derived workload counts. HellaSwag contributes 1,799 forwards and 10,223 Native head calls. PIQA reaches the widest scored predictor set at 1,469 positions. SciQ supplies the longest padded sequence at 667 tokens. [Six-task geometry](../SIX_LOOPCD_INPUT_GEOMETRY_CPU.json) · [Independent tensor packer replay](../SIX_LOOPCD_TENSOR_PACKER_CPU.json)

Eight geometry-only input probes per task have complete seed, padding and target-map bindings. All 48 target maps replay in the archived tensor packer. Their use in a technical GPU comparison is a separate decision. The existing six-task Native/T1 archives ran on RTX 4090 D with Torch 2.7.1+cu128. The closed Weste MMLU run uses RTX PRO 6000 with Torch 2.8.0+cu128. Exact logit parity across those runtimes has yet to be demonstrated. [Six-task Native/T1 archive](../SIX_CANDIDATE_PAIRED_ARCHIVE_CPU.json) · [Weste MMLU runtime](../CONFIRMATION_FREEZE.WESTE.json)
