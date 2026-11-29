# Original VAST panel and NYT parent lineage

The original ARC author's XML links all 11,771 eligible VAST source rows and all 512 frozen rows to unique archived comments. The VAST dictionary describes `arc_id` as an article ID. Matching the values to original XML comment IDs recovers each comment's containing article and umbrella debate URLs. The frozen draft covers 512 comments from 270 articles across 117 debates. All frozen posts equal the archived comment after normalization, and 270 also match exact stripped text. Among eligible rows, nine records with one shared comment ID differ after normalization. The XML contains 189 debates, 994 articles and 49,934 comments, fewer than the adjacent README states. The replay uses the artifact's actual inventory. [Exact parent receipt](VAST_NYT_PARENT_EVIDENCE.json) · [VAST author field descriptions](https://raw.githubusercontent.com/emilyallaway/zero-shot-stance/e7c4775182b184730f350995f8260579c9e066fe/data/README.md) · [Original ARC author archive and README](https://github.com/habernal/argument-reasoning-comprehension-task/tree/01ac913efac42f982eb0e9123a87681ffd0ab75b/roomfordebate/raw-data-room-for-debate-2010-2016-polar-questions)

| Author validation or test overlap | Original eligible pool | Original frozen panel |
| --- | ---: | ---: |
| Comment IDs | 0 | 0 |
| Shared article URLs and affected rows | 95 articles, 2,715 rows | 56 articles, 120 rows |
| Shared umbrella debate URLs and affected rows | 74 debates, 5,782 rows | 56 debates, 257 rows |

The old frozen cohort fails original-debate isolation. This evidence leaves its bytes and order intact. The separate signed decision governs any restricted redesign. VAST and the Argument Reasoning Comprehension source share one family. [Signed reconstruction scope](../../PROSPECTIVE_VAST_LINEAGE_DECISION.md) · [VAST author paper](https://aclanthology.org/2020.emnlp-main.717/)

The VAST author release gives no dataset-specific grant. The original archive's README identifies the contributors as rightsholders for their comments, while the underlying ARC repository's Apache-2.0 license concerns its own release. Current NYT service terms also address model uses of material on the service. Whether these grants cover the archived comment text remains open, independently of the thread isolation failure. [ARC third-party rights note](https://github.com/UKPLab/argument-reasoning-comprehension-task/blob/929f5847487e28036e60803f72e26a82c638db43/README.md#3-rd-party-licenses) · [NYT terms](https://help.nytimes.com/policies/115014893428-Terms-of-Service)
