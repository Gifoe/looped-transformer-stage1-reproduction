# Bounded low-rank control manuscript

`main.pdf` is the current working draft. The methods in `theory.tex` cover the deployed dose, the same-checkpoint donor contrast, and the finite-dose source-choice criterion. `experiments.tex` reports the completed Ouro reference panel, both dose-assignment experiments, the archival source-choice comparison, and the full official Huginn K32 MMLU result. The appendix covers the earlier four-model transfer release and the archived Ouro-1.4B pseudo-label checkpoint. The [transfer reconciliation](historical_transfer/HISTORICAL_SUMMARY.json) and [V4 prediction recovery audit](../evidence/v4_official_prediction_recovery.md) record the corresponding denominators and paired transitions. Huginn MMLU-Pro and prospective source fits remain pending. [Huginn report](../huginn_confirmation/MMLU_REPORT_ZH.md) · [Astra interpretation](HUGINN_OFFICIAL_MMLU_INTERPRETATION.md)

The retrospective source-choice [replay](ARCHIVE_SOURCE_CHOICE.json) records the corrected and damaged choices, their signed contributions and the approximate family-jackknife interval. Reproduce it with `python -B paper/archive_source_choice_audit.py --output <new-receipt.json>` from the project root.

The [historical headroom replay](ARCHIVE_SOURCE_CHOICE_HEADROOM.json) verifies the realized all-pair oracle ceiling and the ceiling restricted to the observed disagreements. The appendix reports both bounds on the fixed archive. The overlapping and disjoint pair-product calculation supplies a separate family-level variance sensitivity for the actual policy contrast. Reproduce it with `python -B paper/audit_source_choice_headroom.py`.

The development scaling paragraph uses 105 seed runs from the separate V6 K4 sweep. The [audit and reproducer](../evidence/v6_sample_efficiency_reuse.md) record the sample sizes, update counts, evaluation populations and method-specific training choices. The official eight-task reference table retains its own checkpoints and protocol.

The appendix's Huginn MMLU slot diagnostic uses the [held-subject replay](../huginn_confirmation/MMLU_SLOT_SHIFT.md) and [machine-readable results](../huginn_confirmation/MMLU_SLOT_SHIFT.WESTE.json). The registered Huginn endpoint remains in the main text.

The draft uses the official ICML 2026 style as a working format. The anonymous build is eight pages including references and the arithmetic appendix, with the available evidence and comparison protocol. The target submission year, finished experimental sections, and final page budget remain open.

Build from `paper/` with the original style files in `style/` and the figures under `../round1_paper/figures/` and `../round2_paper/figures/`.

```powershell
$env:TEXINPUTS = '.\style;'
$env:BSTINPUTS = '.\style;'
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

[ICML style archive](https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip) · [Historical Ouro results](https://github.com/Gifoe/looped-transformer-stage1-reproduction/blob/aac82bcf3c3c1ca140a4edc457e4feddc484262e/experiments/ouro_icml_v5_phase1_phase2_20261127/RELEASE_STATUS.json)
