"""Re-create the exact zero-shot MMLU request bytes from the pinned upstream test file."""

from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as parquet


ROOT = Path(__file__).resolve().parent
REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
PARQUET_SHA256 = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"
REQUEST_SHA256 = "1262beee0a03d05f104f9f5ed834307bdcf9d9859bcf4368f9e76b7f508b746f"


def main():
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{base}/datasets/cais/mmlu/resolve/{REVISION}/all/test-00000-of-00001.parquet"
    with urlopen(url, timeout=60) as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != PARQUET_SHA256:
        raise ValueError("Pinned MMLU Parquet bytes differ")
    groups = defaultdict(list)
    for row in parquet.read_table(io.BytesIO(data)).to_pylist():
        groups[row["subject"]].append(row)
    lines = []
    for subject, rows in sorted(groups.items()):
        task = f"mmlu_{subject}"
        description = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        for index, row in enumerate(rows):
            letters = list("ABCD")
            options = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, row["choices"], strict=True))
            prefix = description + row["question"].strip() + "\n" + options + "\nAnswer:"
            request = {
                "id": f"{task}:{index}", "task": task, "benchmark": "mmlu",
                "doc_id": index, "target": row["answer"], "choices": letters,
                "requests": [{"type": "loglikelihood", "args": [prefix, " " + letter], "idx": i}
                             for i, letter in enumerate(letters)],
            }
            lines.append(json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n")
    payload = "".join(lines).encode()
    if len(groups) != 57 or len(lines) != 14042 or hashlib.sha256(payload).hexdigest() != REQUEST_SHA256:
        raise ValueError("MMLU export does not reproduce the archived Harness 0.4.13 request digest")
    target = ROOT / "assets/stage2/inputs/mmlu.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError("Existing MMLU request file is different")
    else:
        with target.open("xb") as stream:
            stream.write(payload)
    print(target, len(lines), REQUEST_SHA256)


if __name__ == "__main__":
    main()
