"""Independently replay all selected text windows and both selector formatter modes."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import sys

from transformers import AutoTokenizer, __version__ as transformers_version

from build_fidelity import PROJECT, history


sys.path.insert(0, str(PROJECT))
from source_policy.forecast import validate_fidelity_panel
from source_policy.fidelity import fidelity_token_sha
from source_policy.ouro_model import Formatter


def validate(bank, audit):
    lock_path = bank / "FIDELITY_LOCK.json"
    lock = history.load(lock_path)
    for name, expected in lock["files"].items():
        history.verify(bank / name, expected)
    original = history.ASSETS / "tokenizer"
    history.verify(original / "tokenizer.json", lock["tokenizer_sha256"])
    tokenizer = AutoTokenizer.from_pretrained(original, local_files_only=True)
    stored = history.load(bank / "FIDELITY_TOKEN_IDS.json")
    tokens = validate_fidelity_panel(stored, {}, set(), set(), prospective=True)
    texts = validate_fidelity_panel(history.load(bank / "FIDELITY_TEXT.json"), {}, set(), set(), prospective=False)
    provenance = {row["id"]: row for row in history.records(bank / "SELECTED_WINDOW_PROVENANCE.jsonl")}
    assert list(provenance) == list(tokens) == list(texts) and len(tokens) == 512
    available = [row["id"] for row in history.records(bank / "WINDOW_COUNTS.jsonl") if row["eligible_starts"]]
    canonical = lambda item: hashlib.sha256(b"ouro-source-fidelity-v1/articles\x00" + item.encode("utf-8")).digest()
    assert list(tokens) == sorted(available, key=lambda item: (canonical(item), item))[:512]
    articles = {item.id: item for item in history.wiki_articles(history.WIKI103, list(history.UPSTREAM[history.WIKI103]))
                if item.id in tokens}
    assert set(articles) == set(tokens)
    formatter = Formatter.__new__(Formatter)
    formatter.tokenizer = tokenizer
    formatter.formatting = {"fidelity_overflow": "error"}
    formatter.packing = {"maximum_sequence_length": 128, "pad_token_id": 0}
    total = 0
    for key, record in provenance.items():
        supplied = articles[key].supplied_text
        assert hashlib.sha256(supplied.encode("utf-8")).hexdigest() == record["full_article_sha256"]
        lower, upper = record["utf8_offsets"]
        picked = supplied.encode("utf-8")[lower:upper].decode("utf-8")
        char_lower, char_upper = record["char_offsets"]
        assert picked == supplied[char_lower:char_upper] == record["text"] == texts[key]["text"]
        wide = tokenizer(supplied, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        start, stop = record["start"], record["stop_exclusive"]
        assert wide["input_ids"][start:stop] == record["token_ids"] == tokens[key]["token_ids"]
        assert wide["offset_mapping"][start][0] == char_lower and wide["offset_mapping"][stop - 1][1] == char_upper
        offsets = wide["offset_mapping"]
        window_salt = b"ouro-source-fidelity-v1/windows\x00" + key.encode("utf-8") + b"\x00"
        starts = sorted(range(len(offsets) - 128), key=lambda i: (hashlib.sha256(window_salt + str(i).encode("ascii")).digest(), i))
        for candidate in starts:
            end = candidate + 128
            lo, hi = offsets[candidate][0], offsets[end][1]
            boundary = (0 <= lo < hi <= len(supplied) and offsets[candidate][1] > lo and offsets[end][0] < hi and
                        (candidate == 0 or offsets[candidate - 1][1] <= lo) and
                        (end + 1 == len(offsets) or offsets[end + 1][0] >= hi))
            if boundary and tokenizer.encode(supplied[lo:hi], add_special_tokens=False) == wide["input_ids"][candidate:end + 1]:
                assert candidate == start
                break
        else:
            raise ValueError(f"No lossless candidate start can be independently reproduced for {key}")
        a, b = formatter.fidelity(texts[key]), formatter.fidelity(tokens[key])
        assert (a.tokens, a.predictors, a.targets) == (b.tokens, b.predictors, b.targets)
        assert b.token_ids_sha256 == fidelity_token_sha(tokens[key])
        assert a.predictors == tuple(range(128)) and len(a.targets) == 128 and record["predictor_mask"] == [1] * 128
        assert list(a.tokens) == record["token_ids"][:-1] and list(a.targets) == record["token_ids"][1:]
        total += len(a.targets)
    assert total == lock["targets"] == 65536
    output = {"status": "CPU_EXACT_BANK_SCHEMA_AND_PARITY_PASS", "count": len(tokens), "prediction_targets": total,
              "same_text_and_token_mode": True, "full_article_and_source_slice_parity": True,
              "all_selected_window_hash_priorities_reproduced": True, "model_evaluation": False,
              "transformers": transformers_version, "bank_lock_sha256": history.sha(lock_path),
              "validator_sha256": history.sha(Path(__file__))}
    history.save(audit, output)
    print(output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("bank", type=Path)
    cli.add_argument("audit", type=Path)
    options = cli.parse_args()
    validate(options.bank, options.audit)
