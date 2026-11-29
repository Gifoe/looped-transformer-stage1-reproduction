"""Cross-check attested VOA article bodies and native contexts against bound reference text."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import pyarrow.parquet as pq

from quail_voa_custody import CUSTODY, PROJECT, RELEASE, encode, write_once, digest
from quail_voa_lineage import audit, check, get_story, norm, rules, retained_train_documents


sys.path.insert(0, str(PROJECT / "prospective_fidelity"))
from audit_contractnli_held_passages import held_index
from contractnli_passage_witnesses import longest_per_held
from build_fidelity import read_reference_catalog, reference_rows


CATALOG_SHA = "f7db9b15bf3a1f5f41ba1ab2c84feb3b39b8876538f1787af845bbc1b49d64a4"
DOWNLOADS_SHA = "4b3ba3d322a68594b1c9883b476720b991a156a259229b2391a0b507324ccc0a"
TEXT_FIELDS = {"ag_news": ("text",), "race": ("article",), "squad": ("context",), "cosmosqa": ("context",),
               "dream": ("dialogue",), "mcscript": ("inputs",), "mctest": ("story",), "quartz": ("para",)}


class Match:
    def __init__(self, rows, documents):
        self.items = {}
        self.tokens = {}
        self.native_by_key = {}
        self.exact = defaultdict(set)
        projections = []
        for row in rows:
            if row["split"] != "train":
                continue
            native = row["native_context_id"]
            self.native_by_key[native] = row
            body = get_story(row["canonical_story_id"]).get("article_text", "")
            fields = {"whole_voa_article": body, "native_quail_context": documents[native]["context"]}
            for field, text in fields.items():
                identity = (native, field)
                key = norm(text)
                if len(key) < 8:
                    continue
                self.exact[key].add(identity)
                self.tokens[identity] = key
                self.items[identity] = len(projections)
                projections.append({"family": "quail_voa", "split": "train", "stem_key": "",
                                    "context_key": rules.normalized(text), "item_sha256": ""})
        self.identities = list(self.items)
        self.matcher = rules.Overlap(projections)
        self.index = held_index(self.tokens)
        self.witnesses = defaultdict(dict)

    def row(self, scope, identity, context):
        words = norm(context)
        if len(words) < 8:
            return
        token_text = rules.normalized(context)
        self.matcher({"family": scope, "split": "protected", "stem_key": "", "context_key": token_text,
                      "item_sha256": "no_item"}, scope)
        for key in self.exact.get(words, ()):
            self.witnesses[key][(scope, "whole_normalized_equal")] = (len(words), identity)
        for key, (length, _, _) in longest_per_held(words, self.tokens, self.index).items():
            old = self.witnesses[key].get((scope, "max_exact_run"), (0, None))
            if length > old[0]:
                self.witnesses[key][(scope, "max_exact_run")] = (length, identity)

    def summarize(self):
        result, private = defaultdict(lambda: defaultdict(set)), []
        for idx, entries in self.matcher.flags.items():
            key = self.identities[idx]
            for scope, metric in entries:
                native, field = key
                result[scope][metric].add(native)
                private.append({"private_context_id": native, "candidate_field": field, "reference": scope, "rule": metric})
        for (native, field), rows in self.witnesses.items():
            for (scope, metric), (size, ref) in rows.items():
                if metric == "max_exact_run":
                    result[scope]["shares_eight_words"].add(native)
                    if size >= 16:
                        result[scope]["shares_sixteen_words"].add(native)
                else:
                    result[scope][metric].add(native)
                private.append({"private_context_id": native, "candidate_field": field, "reference": scope, "rule": metric,
                                "reference_id": ref, "normalized_word_count": size})
        counts = {scope: {metric: len(hits) for metric, hits in metrics.items()} for scope, metrics in result.items()}
        hard = set.union(set(), *(hits for metrics in result.values() for name, hits in metrics.items()
                                 if name in ("whole_normalized_equal", "context_key_exact", "context_key_near")))
        diagnostic = set.union(set(), *(hits for metrics in result.values() for name, hits in metrics.items()
                                       if name == "shares_sixteen_words"))
        return counts, sorted(private, key=lambda row: tuple(str(row.get(k)) for k in
                      ("reference", "rule", "candidate_field", "private_context_id", "reference_id"))), hard, diagnostic


def internal_held(match, documents):
    coverage = {}
    for split in ("dev", "challenge"):
        scope = "quail_native_held/" + split
        seen_stories = set()
        for native, row in documents[split].items():
            match.row(scope, native, row["context"])
            if row["domain"] == "news":
                from quail_voa_custody import story_id
                canon = story_id(row["metadata"]["url"])
                if canon not in seen_stories:
                    seen_stories.add(canon)
                    match.row(scope, f"voa/{canon}", get_story(canon).get("article_text", ""))
        coverage[scope] = {"all_contexts": len(documents[split]), "whole_voa_news_articles": len(seen_stories),
                           "parent_row_sha256": RELEASE[split][2]}
    return coverage


def pinned_reading(match):
    reg = PROJECT / "prospective_registry"
    pinned = json.loads(check(reg / "DOWNLOADS_ALL.json", DOWNLOADS_SHA))
    result = {}
    for name, fields in TEXT_FIELDS.items():
        for item in pinned[name]:
            scope = "pinned_news_and_reading/" + name + "/" + item["split"]
            fp = reg / "upstream" / item["local_path"]
            check(fp, item["sha256"])
            seen, n = set(), 0
            for batch in pq.ParquetFile(fp).iter_batches(columns=list(fields)):
                for row in batch.to_pylist():
                    n += 1
                    for value in row.values():
                        text = "\n".join(value) if isinstance(value, list) else value
                        if not text:
                            continue
                        if name == "mcscript":
                            text = text.removeprefix("Story: ").rsplit("\nQuestion: ", 1)[0]
                        key = digest(text.encode())
                        if key not in seen:
                            seen.add(key)
                            match.row(scope, n - 1, text)
            section = result.setdefault(scope, {"rows": 0, "per_asset_sha256": {}, "per_asset_distinct_body_texts": {}})
            section["rows"] += n
            section["per_asset_sha256"][item["local_path"]] = item["sha256"]
            section["per_asset_distinct_body_texts"][item["local_path"]] = len(seen)
    return result


def current_protected(match):
    fp = PROJECT / "prospective_fidelity/DRAFT_REFERENCE_CATALOG_V5.json"
    check(fp, CATALOG_SHA)
    _, catalog = read_reference_catalog(fp)
    result = {}
    for name, spec in catalog.items():
        scope = f"current_protected_catalog/{name}"
        path = (PROJECT / spec["path"]).resolve()
        check(path, spec["sha256"])
        count = 0
        for identity, titles, stems, passages, options, extras, _ in reference_rows(path, spec):
            for text in dict.fromkeys(titles + stems + passages + options + extras):
                match.row(scope, identity, text)
            count += 1
        if count != spec["rows"]:
            raise ValueError("Bound reference row count changed")
        result[scope] = {"rows": count, "sha256": spec["sha256"]}
    return result


def main():
    frames, contexts, articles, docs, question_rows, previous_sha = audit()
    match = Match(contexts, docs["train"])
    coverage = internal_held(match, docs) | pinned_reading(match) | current_protected(match)
    counts, witnesses, hard, diagnostics = match.summarize()
    # Canonical groups are the unit of quarantine, including aliases and multiple native contexts.
    all_hard = {row["canonical_story_id"] for row in contexts if row["split"] == "train" and
                (row["native_context_id"] in hard or row["article_cross_split"])}
    all_diag = {row["canonical_story_id"] for row in contexts if row["split"] == "train" and row["native_context_id"] in diagnostics}
    private = {"frames": frames, "contexts": contexts, "primary_articles": articles, "text_witnesses": witnesses,
               "candidate_excluded_story_groups": sorted(all_hard), "candidate_sixteen_word_groups": sorted(all_diag),
               "overlap_counts": counts, "coverage": coverage, "registered_blind_pool_sha256": previous_sha}
    raw = encode(private)
    write_once(CUSTODY / "QUAIL_VOA_PRIVATE_PROVENANCE_AND_PROTECTION.json", raw)
    print(digest(raw), "hard groups", len(all_hard), "sixteen word groups", len(all_diag), flush=True)


if __name__ == "__main__":
    main()
