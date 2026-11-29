"""Seal the exact first 512+2048 audited article prefixes and separate target IDs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile

from tokenizers import Tokenizer

import corpus as c


ROUND1 = {
    "intervention_lock": "ca7d9a8ee2dc5f89fd9b0f87a720f3501de27701218bebcaa0f0c7cff9e16cde",
    "capture": "4b43cf51fb2c57e9ca81365bee0410b9f2e65acc239e8a3f0aeb5759e1d6ea86",
}
ADDITIONAL_BOUNDARY_REVIEW_SHA = "3a462bc86e47ec9a3614713622fea34c600b9a2f474ce6c70072db8f03c9d53f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round1", type=Path, required=True)
    parser.add_argument("--scope-decision", type=Path, required=True)
    args = parser.parse_args()
    source = args.audit / "CORPUS_LOCK.json"
    lock = c.load(source)
    if lock["status"] != "ELIGIBILITY_AUDIT_ONLY":
        raise ValueError("This seal requires the complete outcome-blind corpus audit")
    if (lock["code_sha256"] != c.sha(Path(c.__file__)) or
            lock["scope_decision_sha256"] != c.verify(args.scope_decision, c.SCOPE_SHA)):
        raise ValueError("Current corpus builder and the signed scoped amendment differ from the audit")
    if lock["missing_named_scope_references"] or lock["v3_candidate_sha256"] != c.V3_CANDIDATES_SHA:
        raise ValueError("The named protected parents or original WikiText candidate bytes are incomplete")
    round1 = c.read_round1(args.round1)
    if round1 != ROUND1:
        raise ValueError("The requested frozen Round 1 capture and intervention ledger do not match")
    intervention = c.load(args.round1.parent / c.load(args.round1)["intervention_lock"]["path"])
    if intervention["capture_sha256"] != round1["capture"]:
        raise ValueError("Round 1 intervention lock does not bind the pinned captured inputs")
    cells = lock["files"]
    for filename, digest in cells.items():
        c.verify(args.audit / filename, digest)
    audit_roster = list(c.records(args.audit / "ELIGIBLE.jsonl"))
    if len(audit_roster) != lock["eligible"] or len({r["id"] for r in audit_roster}) != lock["eligible"]:
        raise ValueError("Missing or duplicate articles in audited roster")
    audit_sha = c.sha(source)
    review = Path(__file__).with_name("BOUNDARY_DEVIATIONS.json")
    review_sha = c.verify(review, ADDITIONAL_BOUNDARY_REVIEW_SHA)
    resolution = c.load(review)
    if (resolution["raw_train_file_sha256"] != dict(c.UPSTREAM[c.WIKI103]) or
            resolution["status"] != "NO_UNRESOLVED_ADDITIONAL_DELIMITER_CASES"):
        raise ValueError("Supplemental one-sided boundary review does not match the supplied train shards")
    args.out.mkdir(parents=True, exist_ok=False)
    for filename in cells:
        copyfile(args.audit / filename, args.out / filename)
    copyfile(review, args.out / review.name)
    cells[review.name] = review_sha
    lock.update(audit_sha256=audit_sha, round1=round1, seal_code_sha256=c.sha(Path(__file__)),
                sealed_utc=datetime.now(timezone.utc).isoformat())
    count = c.SCREEN + c.CONFIRM
    if len(audit_roster) < count:
        lock["status"] = "HOLD_INSUFFICIENT_ELIGIBLE_ARTICLES"
        c.save(args.out / "CORPUS_LOCK.json", lock)
        print(lock["status"], len(audit_roster))
        return
    if c.wiki_assets() != lock["upstream_sha256"]:
        raise ValueError("Original full-shard WikiText inputs differ from the audit")
    tok_path = c.ASSETS / "tokenizer/tokenizer.json"
    c.verify(tok_path, lock["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(tok_path))
    frozen = audit_roster[:count]
    wanted = {row["id"]: row for row in frozen}
    actual = {
        article.id: article
        for article in c.wiki_articles(c.WIKI103, list(c.UPSTREAM[c.WIKI103]))
        if article.id in wanted
    }
    observed_order = sorted(actual, key=lambda key: c.article_order(actual[key]))
    if observed_order != [row["id"] for row in frozen]:
        raise ValueError("Article SHA-salted priorities differ from the audited selected rows")
    inputs, gold = [], []
    for offset in range(0, count, 32):
        batch = [actual[key] for key in observed_order[offset:offset + 32]]
        encoding = tokenizer.encode_batch([article.supplied_text for article in batch], add_special_tokens=False)
        for article, entry in zip(batch, encoding, strict=True):
            ids = entry.ids
            if c.article_receipt(article, len(ids)) != wanted[article.id] or lock["pad_id"] in ids:
                raise ValueError(f"A supplied article or token count differs from the audit: {article.id}")
            pos = c.target_position(article.id, len(ids))
            inputs.append({"id": article.id, "input_ids": ids[pos - c.PREFIX:pos],
                           "class": c.token_class(tokenizer.decode([ids[pos - 1]], skip_special_tokens=False))})
            gold.append({"id": article.id, "target_id": ids[pos]})
    for role, start, stop in (("screen", 0, c.SCREEN), ("confirmation", c.SCREEN, count)):
        for name, rows in ((f"{role}_inputs.jsonl", inputs[start:stop]), (f"{role}_targets.jsonl", gold[start:stop])):
            cells[name] = c.save_rows(args.out / name, rows)
    lock["status"] = ("PASS_FROZEN_ELIGIBLE_POPULATION" if lock["all_required_groups_complete"]
                      else "PASS_FROZEN_SCOPED_ARTICLE_POPULATION")
    c.save(args.out / "CORPUS_LOCK.json", lock)
    print(lock["status"], lock["eligible"], c.sha(args.out / "CORPUS_LOCK.json"))


if __name__ == "__main__":
    main()
