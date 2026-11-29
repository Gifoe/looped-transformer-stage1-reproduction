# CaseHOLD citing-opinion verification pilot

We selected eight citing prompts from each author split by a fixed salted content hash, before querying any locator. The pilot uses the visible input context on both sides of the held marker. We retrieved candidate citations from public text search and checked canonical Harvard JSON against the authors' CAP task registry. All checks concern citation identity and order of surrounding text. The holding answer and candidate options do not enter selection or verification. [Selection lock](CASEHOLD_CAP_PILOT_SELECTION.json) · [Candidate citations](CASEHOLD_CAP_PILOT_CANDIDATES.json) · [Canonical verification](CASEHOLD_CAP_PILOT_REVIEWED.json)

| Author split | Checked | One verified candidate in shortlist | Unresolved |
| --- | ---: | ---: | ---: |
| Train | 8 | 5 | 3 |
| Validation | 8 | 4 | 4 |
| Test | 8 | 5 | 3 |
| Total | 24 | 14 | 10 |

Ten verified candidates match both complete visible context fragments after Unicode and punctuation normalization. Three match contiguous anchors on both sides, and one matches a sequence of windows around OCR discrepancies. Each accepted match has a CAP ID in the author task registry. The initial pass found nine. Applying exact CAP caption aliases, following one official parallel reporter entry, and checking ordered visible windows increased the count to fourteen without changing the prompts. One parallel citation points to a CAP entry outside the author registry, while the official reporter entry contains the matching body under a registered ID. [Initial pass](CASEHOLD_CAP_PILOT_RESULT.json) · [Verified cases](CASEHOLD_CAP_PILOT_REVIEWED.json)

The unresolved cases include seven with no shortlisted citing-opinion locator, two with no exact result in the nominated CAP reporter volume, and one with partial contextual evidence that failed the ordered check. Search returned repeated passages from statutes, prior opinions and source material rather than establishing which opinion cited them. The finite shortlist contains no second verified candidate for an item. It establishes neither uniqueness across the CAP corpus nor a complete index. Harvard serves the canonical files, while unauthenticated CourtListener API and frontend checks returned 401 and 403 from this workspace. CaseHOLD stays on hold pending a practical, verifiable whole-corpus linkage across the source and protected splits. [Harvard CAP transition](https://lil.law.harvard.edu/blog/2024/03/26/transitions-for-the-caselaw-access-project/) · [CourtListener search documentation](https://wiki.free.law/c/courtlistener/help/api/rest/v4/search) · [Signed scope](../../PROSPECTIVE_CASEHOLD_AND_V6_SCALING_DECISION.md)
