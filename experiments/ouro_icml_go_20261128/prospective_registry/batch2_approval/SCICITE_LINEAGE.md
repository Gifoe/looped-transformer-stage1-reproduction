# SciCite citing-paper lineage

The pinned Allen AI archive reproduced all 6,051 eligible prompts and the frozen order of 512 prompts from 512 distinct citing papers. The eligible pool spans 4,022 distinct citing-paper SHA identifiers. Its native held-out intersection is zero. The paper source is the citing paper, regardless of the other paper named by the citation. [Native receipt](SCICITE_PAPER_PARENT_EVIDENCE.json) · [Author paper and corpus description](https://aclanthology.org/N19-1361/)

| Reference | Identity or text compared | Eligible pool | Frozen panel |
| --- | --- | ---: | ---: |
| SciDocs | Exact Semantic Scholar SHA across all three author metadata files, 223,932 unique papers | 62 papers, 97 rows | 5 papers |
| MIR | Exact Semantic Scholar SHA in the MIR cited-paper role, 4,869 unique cited papers | 1 paper, already in SciDocs | 0 papers |
| ACL-ARC | Complete normalized excerpt across 186 ACL Anthology papers | 0 rows | 0 rows |
| MultiCite | Complete normalized excerpt across 1,193 author paper aliases | 1 row | 0 rows |
| SciFact | Complete normalized excerpt against abstract sentences of 5,183 native reference documents | 0 rows | 0 rows |

The direct identity comparison leaves 3,960 of 4,022 eligible papers and 507 of 512 frozen papers without an external identity link in the accessible, same-namespace sets. ACL Anthology IDs, MultiCite aliases and SciFact numeric IDs require separate crosswalks. Their text comparisons cover complete normalized excerpts with at least eight tokens. These comparisons leave paper-level disjointness unresolved. The Semantic Scholar public release manifest was available. The global paper ID download required authorization, and the unauthenticated batch lookup was rate-limited. [SciDocs author data](https://github.com/allenai/scidocs) · [MIR author release](https://github.com/Anikethh/Methodology-Inspiration-Retrieval) · [ACL-ARC companion](https://github.com/allenai/scicite/blob/b33a8cd0df5743c9d483b1d0fdce8ec62bc8f135/README.md) · [MultiCite author release](https://github.com/allenai/multicite) · [SciFact author release](https://github.com/allenai/scifact) · [Semantic Scholar Datasets API](https://api.semanticscholar.org/api-docs/datasets)

The author data card records the dataset license as unknown. The data archive lacks a standalone permission grant for its third-party excerpts. The repository carries Apache-2.0 for the code. The current source remains on hold for the exact excerpt terms and joint lineage check. Historical fit coverage remains bounded by the earlier available audit. The original candidate choices, exact panel bytes and membership stayed frozen. [Allen AI data card](https://huggingface.co/datasets/allenai/scicite) · [Pinned repository license](https://github.com/allenai/scicite/blob/b33a8cd0df5743c9d483b1d0fdce8ec62bc8f135/LICENSE)
