"""Compare all MCTest story text against three pinned neighboring reading families."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import pyarrow.parquet as pq

from story_witnesses import REGISTRY, full_story_pairs, mctest, rules, text_sha


FIELDS = {"race": "article", "dream": "dialogue", "mutual": "article"}


def available(family, receipts):
    field = FIELDS[family]
    corpus, files = {}, []
    pool = Counter()
    records = receipts[family]
    if {row["split"] for row in records} != {"train", "validation", "test"}:
        raise ValueError(f"Missing public released split bytes for {family}")
    for record in records:
        file = REGISTRY / "upstream" / record["local_path"]
        if rules.sha(file) != record["sha256"]:
            raise ValueError(f"Unverified released input {family}/{record['split']}")
        metadata = pq.ParquetFile(file)
        row_no = 0
        for batch in metadata.iter_batches(batch_size=1024, columns=[field]):
            for row in batch.to_pylist():
                text = row[field]
                if isinstance(text, list):
                    text = "\n".join(text)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Unusable published {family} context row {row_no}")
                context_sha = text_sha(text)
                corpus.setdefault(context_sha, {"text": text, "origin": f"{family}/{record['split']}/{row_no}"})
                row_no += 1
        if row_no != metadata.metadata.num_rows:
            raise ValueError(f"Incomplete public released split scan for {family}")
        pool[record["split"]] += row_no
        files.append({"path": record["local_path"], "sha256": record["sha256"], "rows": row_no})
    return corpus, files, dict(pool)


def main(out):
    receipt = REGISTRY / "DOWNLOADS_ALL.json"
    receipts = json.loads(receipt.read_bytes())
    target, _, members = mctest()
    result = {}
    for family in FIELDS:
        documents, fingerprints, counts = available(family, receipts)
        checks = full_story_pairs(documents, target)
        for mode, pairs in checks.items():
            checks[mode] = [{"source_text_sha256": sha, "source_input": documents[sha]["origin"], "mctest_story_id": key}
                            for sha, key in pairs]
        result[family] = {"source_row_counts": counts, "unique_native_released_texts": len(documents),
                          "source_files": fingerprints, "checks": checks}
        print(family, len(documents), {key: len(value) for key, value in checks.items()}, flush=True)
    rules.dump(out, {"status": "SCOPED_BLIND_STORY_COMPARISONS", "source_inventory_sha256": rules.sha(receipt),
                     "mctest_text_member_sha256": members, "mctest_story_groups": len(target), "families": result,
                     "comparison_scope": "Exact current pinned public text across every split and all author MCTest stories. Historical consumption and backbone exposure remain separate.",
                     "false_history_certificate": False, "source_or_target_keys_read": False})
    print(out, rules.sha(out))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
