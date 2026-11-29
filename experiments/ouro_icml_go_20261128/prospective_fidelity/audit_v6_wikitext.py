"""Reconstruct the peer's WikiText-2 cached inputs and check the fidelity frame."""

import hashlib
import json
from bisect import bisect_right
from pathlib import Path

from build_fidelity import HISTORICAL_LOCK, PROJECT, history


V6_CACHE = {
    "train": (
        "wikitext_fit",
        "40fffacf759cb3a0719cb6dafe2fd1103f170d9649e0c833c795e8ec8c1fb561",
        "eb6bbc19487505a62aadf167cc6b91b59cce96fcb20beb1b8d3663f0b907a244",
    ),
    "validation": (
        "wikitext_audit",
        "bf3626226484b37b51d7f6f443125aaa843ab9a693fe5028f95479e15a0ea511",
        "525780803231bc3203a6a72da68bc00834b43818ab06f9826d8dee800b86f1b3",
    ),
}


def audit(output):
    if output.exists():
        raise FileExistsError(output)
    root = PROJECT / "natural_gate_followup/cohort"
    lock = root / "CORPUS_LOCK.json"
    history.verify(lock, HISTORICAL_LOCK)
    upstream = history.wiki_assets()
    locked = history.load(lock)
    if upstream != locked["upstream_sha256"] or history.sha(Path(history.__file__)) != locked["code_sha256"]:
        raise ValueError("The inherited corpus or its article parser changed")
    previous = {}
    for file in ("ELIGIBLE.jsonl", "screen_inputs.jsonl", "confirmation_inputs.jsonl"):
        history.verify(root / file, locked["files"][file])
        previous[file] = {row["id"] for row in history.records(root / file)}
    frame = previous["ELIGIBLE.jsonl"] - previous["screen_inputs.jsonl"] - previous["confirmation_inputs.jsonl"]
    if len(frame) != 2489:
        raise ValueError("The fidelity frame must have 2,489 articles")
    cache_receipts, grams = {}, set()
    for split, (cache, remote_raw, expected_order) in V6_CACHE.items():
        filename = f"{split}-00000-of-00001.parquet"
        source = list(history.wiki_text(history.WIKI2, [filename]))
        eligible = [(pos, item.strip()) for pos, item in enumerate(source)
                    if len(item.strip()) >= 220 and not item.strip().startswith("=")][:1024]
        order = json.dumps([item for _, item in eligible], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(eligible) != 1024 or hashlib.sha256(order).hexdigest() != expected_order:
            raise ValueError(f"The live V6 cache did not replay for {split}")
        parents = list(history.wiki_articles(history.WIKI2, [filename]))
        starts = [parent.start for parent in parents]
        used = set()
        for pos, text in eligible:
            index = bisect_right(starts, pos) - 1
            if index < 0 or not pos < parents[index].stop or text not in parents[index].supplied_text:
                raise ValueError(f"Cached row {pos} has no complete protected parent in {split}")
            used.add(index)
            grams.update(history.grams(history.norm(text), 8))
        cache_receipts[cache] = {"split": split, "cached_raw_sha256": remote_raw, "ordered_text_sha256": expected_order,
                                 "matched_cached_rows": len(eligible), "containing_articles": len(used)}
    seen, hits = set(), []
    for article in history.wiki_articles(history.WIKI103, list(history.UPSTREAM[history.WIKI103])):
        if article.id in frame:
            seen.add(article.id)
            if any(gram in grams for gram in history.grams(history.norm(article.supplied_text), 8)):
                hits.append(article.id)
    if seen != frame:
        raise ValueError("The full inherited frame did not reconstruct")
    result = {"status": "EXACT_CACHE_PARENT_AND_FRAME_CHECK", "corpus_lock_sha256": HISTORICAL_LOCK,
              "v6_setup_sha256": "8a2d55a5147700dc7e978f65273a4fdbd65ed89b224bc681491f6a96ab56ee92",
              "v6_cache": cache_receipts, "frame_articles": len(seen), "eight_word_overlap_article_ids": hits,
              "scope": "cached source text; sampled continuations and other V6 inputs are outside this receipt",
              "gpu_inference": False}
    history.save(output, result)
    print(len(seen), len(hits), history.sha(output))


if __name__ == "__main__":
    audit(Path(__file__).with_name("V6_WIKITEXT_CONTAINMENT.json"))
