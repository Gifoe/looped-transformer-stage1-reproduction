"""Compare both complete OpenAssistant releases and OASST1 contexts to the WikiText frame."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

from oasst_native_preflight_cpu import PROJECT, REVISIONS, candidates, owner_only, parquet_messages, verify_inputs
from dynahate_fidelity_cpu import V7
from prospective_fidelity.build_fidelity import ARTICLE_SALT, ARTICLES, Protection, history, ordering
from prospective_fidelity.check_quail_voa_frame import V5, articles_and_bank
from prospective_fidelity.replay_civilcomments_draft import CUSTODY, LOCK, SELECTED, WINDOW_COUNTS, unique_records
from shp2_academia_archive_full_cpu import commit, digest, serialize
from shp2_academia_joint_cpu import PRIVATE as SHP2_PRIVATE
from shp2_academia_readout_cpu import W103 as SHP2_W103


DECISION = "bda1a9fd9a22df025837e3acc9acd8a699200d54a725db0e47f444ec02a8a750"
HERE = Path(__file__).resolve().parent
NATIVE_DENOMINATORS = {"oasst1": 161443, "oasst2": 208584}


def current_bank():
    receipt_path = PROJECT / "prospective_fidelity/NEW_PARENT_FIDELITY_DRAFT_CPU.json"
    history.verify(receipt_path, V7)
    ready = history.load(receipt_path)
    bank = CUSTODY / ready["version"]
    history.verify(bank / LOCK, ready["private_bank_lock_sha256"])
    lock = history.load(bank / LOCK)
    for file in ("EXCLUDED_ARTICLES.jsonl", SELECTED, WINDOW_COUNTS):
        if lock["files"][file] != ready["payload_sha256"][file]:
            raise ValueError("V7 custody file digests differ")
        history.verify(bank / file, lock["files"][file])
    excluded = set(unique_records(bank / "EXCLUDED_ARTICLES.jsonl"))
    selected = unique_records(bank / SELECTED)
    windows = unique_records(bank / WINDOW_COUNTS)
    if (len(excluded), len(selected), len(windows)) != (1089, ARTICLES, 1400) or set(excluded) & windows.keys():
        raise ValueError("V7 exclusion/selection populations differ")
    return ready["private_bank_lock_sha256"], excluded, selected, windows


def exact_siblings(custody, matcher):
    counts = {}
    for edition, path in (("oasst1", "uno-all.messages.jsonl.gz"), ("oasst2", "dos-all.messages.jsonl.gz")):
        identifiers = set()
        with gzip.open(custody / path, "rt", encoding="utf-8") as stream:
            for item in map(json.loads, stream):
                ident = item["message_id"]
                if ident in identifiers:
                    raise ValueError("Repeated native identity in author archive")
                identifiers.add(ident)
                matcher.protect(f"{edition}/complete_messages", ident, (), (), (item["text"],), (), (), ())
        counts[edition] = len(identifiers)
        if counts[edition] != NATIVE_DENOMINATORS[edition]:
            raise ValueError("Author fidelity scope count differs")
        print(f"{edition} {counts[edition]} physical messages screened", flush=True)
    complete_contexts = candidates(parquet_messages(custody / "uno-train.parquet", 84437))
    for parent, (_, context, _) in complete_contexts.items():
        matcher.protect("oasst1/complete_candidate_context", parent, (), (), (context,), (), (), ())
    if len(complete_contexts) != 7831:
        raise ValueError("Resolved native candidate contexts differ from the preflight")
    return counts, len(complete_contexts)


def audit(custody):
    verify_inputs(custody)
    history.verify(PROJECT / "PROSPECTIVE_OASST1_JOINT_SCOPE_DECISION.md", DECISION)
    history.verify(HERE / "SHP2_ACADEMIA_W103_CPU.json", SHP2_W103)
    shp2 = history.load(HERE / "SHP2_ACADEMIA_W103_CPU.json")
    shp2_path = SHP2_PRIVATE / "SHP2_W103_WITNESSES.json"
    owner_only(shp2_path)
    history.verify(shp2_path, shp2["private_witness_sha256"])
    shp2_hits = {ident for ident, *_ in json.loads(shp2_path.read_bytes())}
    articles, v5_excluded, v5_selected = articles_and_bank()
    lock, excluded, v7_selected, windows = current_bank()
    if len(articles) != 2489 or len(shp2_hits) != 7 or not v5_excluded <= excluded or set(windows) != articles.keys() - excluded:
        raise ValueError("Inherited witness, eligible pool or baseline corpus changed")
    matcher = Protection(sorted(articles), articles)
    messages, contexts = exact_siblings(custody, matcher)
    hits = {article for article in articles if matcher.all_matches(article)}
    long_hits = set(matcher.sixteen)
    if not long_hits <= hits:
        raise ValueError("A contiguous 16-word witness escaped the registered hold")
    by_rule = Counter()
    witness = []
    for article in sorted(hits):
        records = matcher.all_matches(article)
        by_rule.update(f"{scope}/{rule}" for scope, rule in records)
        witness.append((article, sorted((scope, rule, value) for (scope, rule), value in records.items()),
                        sorted(matcher.sixteen.get(article, {}).items())))
    private_data = serialize(witness)
    witness_path = custody / "OASST_W103_WITNESSES_PRIVATE.json"
    commit(witness_path, private_data)
    owner_only(witness_path)

    eligible = windows.keys() - (shp2_hits | hits)
    old = sorted((a for a in windows if windows[a]["eligible_starts"] > 0), key=lambda a: (ordering(ARTICLE_SALT, a), a))
    new = [a for a in old if a in eligible][:ARTICLES]
    if old[:ARTICLES] != list(v7_selected) or len(new) != ARTICLES:
        raise ValueError("Frozen V7 first-pass article order or remaining bank size differs")
    return {"status": "CPU_OASST_FULL_AUTHOR_WIKITEXT_WITNESSES_NO_BANK_RELEASE",
            "signed_scope_sha256": DECISION, "author_revisions": REVISIONS, "v5_lock_sha256": V5,
            "v7_receipt_sha256": V7, "v7_bank_lock_sha256": lock, "shp2_w103_receipt_sha256": SHP2_W103,
            "full_author_messages": messages, "oasst1_intact_contexts": contexts, "original_w103_articles": len(articles),
            "native_article_hits": len(hits), "contiguous_16_article_hits": len(long_hits),
            "hits_by_rule": dict(by_rule), "raw_hit_intersection_with_shp2": len(hits & shp2_hits),
            "new_holds_relative_to_v7": len(hits - excluded),
            "new_holds_relative_to_v7_plus_shp2": len(hits - (excluded | shp2_hits)),
            "v5_selected_articles_hit": len(hits & v5_selected),
            "v7_selected_articles_hit": len(hits & v7_selected.keys()),
            "conditional_remaining_articles": len(eligible),
            "conditional_v7_window_replacements": len(set(new) - v7_selected.keys()),
            "private_witness_sha256": digest(private_data), "rank_or_label_values_used": False,
            "current_bank_modified": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, default=Path(os.environ["LOCALAPPDATA"]) /
                        "OuroResearchCustody/OpenAssistant-fdf72ae0-179dd21f")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = serialize(audit(args.custody))
    commit(args.output, raw)
    print(sha256(raw).hexdigest(), flush=True)
