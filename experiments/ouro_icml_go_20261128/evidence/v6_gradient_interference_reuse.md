# Reusable V6 source-gradient diagnostic

The peer experiment already measures K4 write-direction gradients with the Ouro-1.4B backbone, a fixed WikiText-derived read direction, and the write vector at zero. It uses the first 256 cached training examples from each source. Gold and hard pseudo-label gradients use the same cloze loss. The pseudo-label comes from the Native rotated multiple-choice readout. The alignment reference is the learned write direction from `FixW_MeanMu_2048.pt`.

| Source | Both readouts correct | Multiple choice wrong | Only multiple choice correct | Gold mean-update cosine | Pseudo mean-update cosine | Confidence-weighted pseudo cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 136 | 22 | 98 | .2275 | .2242 | .2405 |
| MedMCQA | 62 | 124 | 70 | .1106 | .0630 | .0549 |

Confidence weighting moves alignment by +.0163 in ARC-Challenge and −.0081 in MedMCQA. Among the cases where the multiple-choice readout is wrong, the MedMCQA pseudo mean has cosine −.0036 with the learned reference, and confidence weighting moves it to −.0525. The two regime-mean updates compared by the peer have positive mutual cosine in both sources, including under pseudo labels (.4714 and .2036). This measures weak or negative alignment with a particular reference and positive mutual alignment of the reported group means. The aggregate files do not resolve individual update conflicts or provide a paired uncertainty estimate.

Use this diagnostic to motivate signed, prospective prediction of source value. Two observed sources, order-based sample prefixes, and a fitted reference direction are insufficient to estimate prediction accuracy on held-out source families or causal effects on benchmark scores. The comparison uses gold to define the regimes. The diagnostic is useful as descriptive evidence and supplies no additional held-out family for the primary study. Reuse the recorded diagnostic for this configuration.

Observed on the Weste host under `icml_v6`. SHA-256 of `results/W1_EXP4_GRADIENT_INTERFERENCE.json` is `151322107810ed11dc705deb75065cecdc80656039a2968332a8f13598e0e43d`. The inspected `v6_wave1_theory_deep.py` has SHA-256 `1faab2bc630ec05284233ba3d1fec5599de0898d3505b1de19701a79d14755c5`. The reference checkpoint SHA-256 is `031cdc280bf88993ebd5d448ed41d3217b1aa13fe4b23844f0495407ea63d4d6`.
