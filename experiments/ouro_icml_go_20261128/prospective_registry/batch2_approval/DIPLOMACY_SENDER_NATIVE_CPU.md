# Diplomacy sender-intention source audit

The pinned author repository includes a CC BY 4.0 notice. Its native archive contains 17,289 messages in 12 games, and the game IDs are disjoint across train, validation and test. Each `(game_id, absolute_message_index)` occurs once and each game contains the complete integer index sequence. Each nonempty dialogue preserves chronological order, message-relative indices and sender–recipient direction. Its 252 physical dialogue records include six empty dialogues, yielding the same 246 nonempty dialogues and 17,289 messages listed by the authors for ConvoKit. The author documents ConvoKit as a format conversion of these games, and the public conversion ZIP did not pass TLS verification from this environment. Treat the conversion and receiver-perception label variant as the same source family. The data do not resolve repeated human players across games. [Author bytes and terms](https://github.com/DenisPeskoff/2020_acl_diplomacy/tree/c28c0870a639f6f388c87d4f8eaf685e64bfb1a6) · [Original paper](https://aclanthology.org/2020.acl-main.353/) · [Author ConvoKit description](https://convokit.cornell.edu/documentation/diplomacy.html)

The train split has 13,132 messages from nine games. The audit screened normalized exact text and the existing word-trigram threshold against both author held splits and the three bound LIAR/MCTest text-only roles. It removed 56 messages that normalized to empty, 337 further messages that matched held text, and 199 within-train normalized copies. There were zero witnesses against the three specified protected role projections. The 12,540 survivors retain all nine training games. [Aggregate receipt](DIPLOMACY_SENDER_NATIVE_CPU.json) · [Audit program](audit_diplomacy_sender_parent.py)

| Train game | Original messages | Retained and fitting all views |
| ---: | ---: | ---: |
| 1 | 2,618 | 2,529 |
| 2 | 3,302 | 3,121 |
| 3 | 1,914 | 1,838 |
| 5 | 427 | 400 |
| 6 | 521 | 486 |
| 7 | 1,003 | 970 |
| 8 | 905 | 866 |
| 9 | 1,611 | 1,529 |
| 10 | 831 | 801 |

The current-message rendering classifies the sender's own Truth/Lie annotation. It preserves full message text, omits game state and later messages, and does not use the sender class value or any receiver labels. All 50,160 requests across two answer orders and candidate/letter-teacher views fit the provisional 1,024-token and 16,384 K4 padded-token-loop caps. The longest branch was 406 tokens. Peak candidate and teacher work was 3,248 and 1,624 padded token-loops per request. These are CPU input costs before optimizer packing. The pilot establishes capacity and native identity for one candidate family. Comprehensive joint screening, any sampled roster, and prospective fitting remain pending.

The batch named-source check covers 204 earlier local inputs and scripts, 18 pinned V3–V5 assets and ten current V6 entrypoints. It found zero alias matches for the three nominated parent groups under the recorded patterns. Unpublished fit populations and backbone pretraining exposure remain unresolved. [Named scope receipt](NEW_PARENT_HISTORY_NAMES_CPU.json)
