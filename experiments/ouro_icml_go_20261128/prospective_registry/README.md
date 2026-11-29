# Prospective English source registry

This directory records candidate sourcing, archive provenance and input eligibility for the [signed source design](../PROSPECTIVE_SOURCE_DESIGN.md). It contains data checks. It contains no model output, fitted controller, or signed task roster.

## Artifacts

- `SCREENING_REGISTRY.json` and `SCREENING_REPORT.md` join source construction, parent relationships, license evidence, held-out and historic comparisons, and reasons for every hold or exclusion.
- `EXPOSURE_AUDIT.json` pins the v3 frozen Stage0 and leakage records, all eleven v4 source-pool receipts, v5 sources and the exact eight v6 files that define source, cache and fit/exposure behavior. It hashes the host allocation record for the observed queue boundary.
- `SOURCE_SNAPSHOTS*.json` and `DOWNLOADS*.json` list full selected public split manifests and byte hashes by pinned data revision. The extended files also include the primary LIAR and CoLA releases. `PRIMARY_ARCHIVES.json` preserves native archive and component hashes and verifies MCTest conversion parity after decoding story formatting escapes.
- `complete_audit/POOL_AUDIT.json` holds the main counts, exclusion reasons, and file hashes. `pool_audit/POOL_AUDIT.json` records a preliminary literal-stem sensitivity with narrower reference coverage. Each completed audit has a `full_train_ids/` inventory and `exclusions/` reject ledger. `blind/` contains only retained prompt, candidate, canonical ID and document metadata. `draft_panels/` contains tentative order fixtures for exercising the group rule. Keep the separate `source_gold*/` directories out of forecast workers' mounts and user-supplied predictor arguments.

## Reproduce

Python 3.10+ with `requests` and `pyarrow` is sufficient. All public downloads use pinned Parquet bytes or author-published ZIP archives. No dataset loader code is executed. Build the V3–V6 history receipt with `trace_history.py` and explicit checkout and V6-source paths. The script reads approved wave `.py` files and never reads launchers or credentials. `fetch_inputs.py` reuses `SOURCE_SNAPSHOTS.json` when present. Each downloaded shard is checked against its recorded SHA-256 by the auditor.

```bash
python fetch_inputs.py --pin SOURCE_SNAPSHOTS.json --cache upstream --receipts DOWNLOADS.json \
  --datasets wiqa,mctest,dream,mutual,quarel,riddle_sense,mcscript,quail,codah,trec,snips,emotion,tweet_eval,contract_nli,arc,sciq,obqa,csqa,boolq,hellaswag,mmlu,mmlu_pro,squad,gsm8k,race,cosmosqa,qasc,piqa,social_iqa,winogrande,truthfulqa,math500,svamp,quartz,logiqa,reclor,medmcqa,swag,aqua_rat,anli,scitail,mnli,medqa_usmle,ag_news
python primary_archives.py --cache upstream --pin SOURCE_SNAPSHOTS.json --receipts DOWNLOADS.json --out .
cp SOURCE_SNAPSHOTS_EXTENDED.json SOURCE_SNAPSHOTS_ALL.json
cp DOWNLOADS_EXTENDED.json DOWNLOADS_ALL.json
python primary_references.py --cache upstream --pin SOURCE_SNAPSHOTS_ALL.json --receipts DOWNLOADS_ALL.json
python fetch_inputs.py --pin SOURCE_SNAPSHOTS_ALL.json --cache upstream --receipts DOWNLOADS_ALL.json --datasets abductive_nli,wikitext
python audit_registry.py --pin SOURCE_SNAPSHOTS_ALL.json --receipts DOWNLOADS_ALL.json \
  --cache upstream --lineage LINEAGE_EXTENDED.json --history EXPOSURE_AUDIT.json \
  --datasets wiqa,mctest,dream,mutual,quarel,riddle_sense,mcscript,quail,codah,trec,snips,emotion,tweet_eval,contract_nli,liar_primary,cola_primary \
  --references arc,sciq,obqa,csqa,boolq,hellaswag,mmlu,mmlu_pro,squad,gsm8k,race,cosmosqa,qasc,piqa,social_iqa,winogrande,truthfulqa,math500,svamp,quartz,logiqa,reclor,medmcqa,swag,aqua_rat,anli,scitail,mnli,medqa_usmle,ag_news,scienceqa,abductive_nli,wikitext \
  --exact-references medmcqa,anli,mnli,mmlu,ag_news,hellaswag,aqua_rat,abductive_nli \
  --protected mmlu_round1=../mmlu_val_658.jsonl --out complete_audit --gold-dir source_gold_complete
python render_registry.py --lineage LINEAGE_EXTENDED.json --historical EXPOSURE_AUDIT.json \
  --pool-audit complete_audit/POOL_AUDIT.json --out .
python validate_outputs.py --pool-dir complete_audit --gold-dir source_gold_complete
python -m unittest -v test_registry
```

## Conventions and remaining coverage

Canonical IDs encode the family, config and split along with a hash of the pinned shard path, original row offset and native ID. Split and revision changes require a new manifest. The full train ID inventory includes invalid choices and excluded rows. A row qualifies for content screening when it has a stem, 2–10 distinct options and a valid native annotation in its separate gold key. Candidate prompts use the original English wording and native options or the documented English classification ontology.

Matching normalizes Unicode, case and punctuation, preserves order within text, and sorts options for item identity. The audit counts exact items, exact stems with at least five words, exact passages with at least eight words, stem/passage equality and Jaccard of token trigram sets at least 0.80 for long-enough fields. A fixed question or a stem occurring with at least three distinct passages has its stem-only matches audited separately. For those templates, exclusion requires context, stem/passage, or full-item agreement. The same similarity threshold is used throughout. The candidate side groups passages by a known native document identifier where available, otherwise by normalized content. A flagged passage excludes its document group. Exact items repeat once within a source after cross-partition filtering. Strict parent-level exclusions apply regardless of the observed text counts.

The draft 512-item rule first orders the entire accepted train pool by SHA-256 of the public salt and canonical ID. It then draws one question per document group in that order before taking a second item from a group. This preserves the exact transcript and gives early coverage priority to different documents. The retained whole-pool and draft panel have independent hashes. A source can meet the row threshold while having fewer than 512 documents, in which case both denominators are reported.

The exposure receipt lists exact experiment archives available as digests only. Public upstream references provide meaningful text comparisons where accessible and are identified as public snapshots. MedMCQA, ANLI, MultiNLI, MMLU, AG News, HellaSwag, AQuA-RAT and abductive NLI use exact-only matching in the expanded pass. Exact retained V3/V4/V6 pools and approved protected future source, target-input, fidelity and gold-outcome manifests would extend coverage before final eligibility. Provenance checks document corpus relationships. Backbone pretraining overlap remains unknown.
