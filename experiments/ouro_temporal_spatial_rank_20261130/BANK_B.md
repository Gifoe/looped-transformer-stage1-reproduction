# Sealed Goal confirmation bank B

Reserved before the first-round candidate freeze. The reservation code reads source and audit inputs and produces no model responses, logits, rankings, or scores. Bank B is excluded from first-round training, development, and measurement. Open it for paired evaluation only after the final Goal candidate and its predictions have been frozen.

| Panel | Source | Reserved inputs |
| --- | --- | ---: |
| MuSR murder mysteries | Official `murder_mystery.csv` | 250 |
| MuSR object placements | Official `object_placements.csv` | 256 |
| MuSR team allocation | Official `team_allocation.csv` | 250 |
| Natural-text fidelity | One 256-word interior excerpt from each PG-19 test book | 100 |

MuSR retains the complete questions, narratives, option order and official labels. The selected text span per PG-19 test book depends only on the stable book URL. Raw payloads remain in the private sealed server directory. The release includes IDs through ordered hashes and a hash of each complete payload. Benchmark and book authors provide the underlying corpora. [MuSR release](https://huggingface.co/datasets/TAUR-Lab/MuSR/tree/7c365b439a222150f317764d4f16ae6c96d7d94a) · [PG-19 design](https://github.com/google-deepmind/pg19) · [Pinned PG-19 parquet](https://huggingface.co/datasets/emozilla/pg19/tree/d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4)

The deduplication audit inspected 470,024 text fields from 50 enumerated input files, using exact normalized matches and contiguous normalized 12-word matches. It found zero matching Bank B inputs. The receipt identifies every input file in the audit. This establishes separation under the declared matching rule for those experimental inputs. Base-model pretraining exposure is unknown.

`reserve_bank_b.py` reproduces the text-only reservation from the pinned raw files and first-round corpora. It refuses to overwrite an existing sealed payload with changed inputs. The eventual scorer must report the three MuSR domains separately and preserve the complete narratives. Natural-text comparisons use paired documents and token-weighted NLL and KL. This bank is distinct from the E3, E5, and E8 diagnostic cohorts.
