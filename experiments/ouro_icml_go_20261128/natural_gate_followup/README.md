# Round 2 natural token assignment study

This runner uses the signed [scientific protocol](/D:/ouro-icml-go-20261128/NATURAL_GATE_FOLLOWUP.md) and the [scoped provenance amendment](/D:/ouro-icml-go-20261128/ROUND2_PROVENANCE_DECISION.md). The [historical protection notes](/D:/ouro-icml-go-20261128/natural_gate_followup/HISTORICAL_PROTECTION.md) distinguish protected WikiText article origins from partial historical lexical coverage.

## Corpus and CPU verification

The frozen WikiText source and tokenizer are recorded in `assets/UPSTREAM_JOBS.json`. `PROTECTED_SCOPE.json` specifies the external checked reference files. Rebuilding the corpus requires those local source paths or the equivalent immutable files. The model runner consumes a sealed cohort, so its bundle omits the large original Parquet files. The bundle retains the full eligible-article roster, exact exclusion and boundary ledgers, selected prefixes, separate next-token labels, and source digests.

```bash
python cpu_receiver_check.py
python cpu_receiver_check.py --pinned-source
python corpus.py --protected PROTECTED_SCOPE.json --scope-decision ../ROUND2_PROVENANCE_DECISION.md --out scoped_cpu_audit
python seal_population.py --audit scoped_cpu_audit --out cohort --round1 ROUND1_PROVENANCE.json --scope-decision ../ROUND2_PROVENANCE_DECISION.md
```

The optional pinned-source fixture uses Transformers and the exact Ouro modeling code with a one-layer, randomly initialized CPU model. It checks K4 hook behavior and self-donor identity for all three released controllers in FP32 and BF16. `CPU_RECEIVER_TEST.json` records that check. It contains no results from the study model or corpus.

The corpus check holds if fewer than 2,560 eligible articles survive. The 16-word sensitivity provides a descriptive comparison. The primary cohort always uses the eight-word rule and keeps the article title/body junction.

## Authorized model stages

The parent operator controls dispatch. Use a verified Ouro-1.4B Base snapshot in an isolated folder. The snapshot weight SHA-256 is `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af`. Production writes apply to every active position before K4's fourth loop. Only the last position is changed for the dose assignment and removal arms.

```bash
phase() { python run_natural_gate.py --cohort cohort --work "$results" --model "$model" "$1"; }
phase capture-screen
phase seal-screen
phase score-calibration
phase freeze-forecast
phase capture-confirm
phase seal-confirm
phase score-confirm
phase analyze
```

`seal-screen` closes or selects the first eligible checkpoint in the signed order. The confirmation scorer requires a frozen screening-only forecast and response manifests. It stores exact compressed full-vocabulary logits before target joins. The final analysis checks label-free original/self-donor agreement first. The released intervals use 20,000 paired article bootstrap draws conditional on the four realized maps.
