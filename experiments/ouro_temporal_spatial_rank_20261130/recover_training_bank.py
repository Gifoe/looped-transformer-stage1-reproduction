"""Recover the historical ARC training pool from its archived identities and official rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import pyarrow.parquet as parquet
from transformers import AutoTokenizer


def read_json(path):
    return json.loads(path.read_bytes())


def selected_ids(path):
    wanted = {f"stage4_d3/sample_scores/arc_challenge/fold_{i}/SCORES.jsonl" for i in range(4)}
    seen = set()
    ids = []
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name in wanted:
                if not member.isfile() or name in seen:
                    raise ValueError(f"Duplicate or invalid archived feature shard: {name}")
                seen.add(name)
                ids.extend(json.loads(line)["id"] for line in archive.extractfile(member))
    if seen != wanted or len(ids) != len(set(ids)):
        raise ValueError("The historical ARC feature folds did not cover unique rows")
    return set(ids)


def content_record(row):
    dataset = "arc_challenge"
    question, row_id = row["question"], row["id"]
    options, source_labels = row["choices"]["text"], row["choices"]["label"]
    if (not isinstance(row_id, str) or not isinstance(question, str) or not question.strip()
        or not 2 <= len(options) == len(source_labels) == len(set(source_labels))
        or row["answerKey"] not in source_labels
        or not all(isinstance(option, str) and option.strip() for option in options)):
        raise ValueError(f"Malformed historical ARC input {row_id}")
    labels = [chr(65 + i) for i in range(len(options))]
    correct = source_labels.index(row["answerKey"])
    answer, label = options[correct], labels[correct]
    instruction = "Answer with the full text of the correct option."
    choices = "\n".join(f"{k}. {v}" for k, v in zip(labels, options, strict=True))
    prompt = f"Question: {question}\n{choices}\n{instruction}\nAnswer:"
    return dict(instruction=instruction, context=question, response=answer, task_type="mc_content",
                dataset=dataset, sample_id=row_id, prompt=prompt, options=options, label=label,
                answer_content=answer, candidate=dict(id=row_id, question=question,
                                                      choices=dict(label=labels, text=options), answerKey=label))


def recover(args):
    state = read_json(args.audit)["sources"]["arc_challenge"]
    historical_pool = state["source_sha256"]
    if args.config is not None and read_json(args.config)["pools"]["arc_challenge"]["sha256"] != historical_pool:
        raise ValueError("The alternative configuration disagrees with the archived ARC pool")
    accepted = selected_ids(args.features)
    upstream = parquet.read_table(args.official).to_pylist()
    original = [row for row in upstream if row["id"] in accepted]
    ids = [row["id"] for row in original]
    if len(ids) != len(accepted) or len(ids) != state["n"]:
        raise ValueError("The official ARC release does not cover the historical IDs")
    encoded_ids = json.dumps(ids, separators=(",", ":")).encode()
    if sha256(encoded_ids).hexdigest() != state["ordered_ids_sha256"]:
        raise ValueError("The ARC pool does not reproduce the historical source order")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS")
    lines = []
    for row in original:
        new = content_record(row)
        prefix = tokenizer.encode(new["prompt"], add_special_tokens=False)
        whole = tokenizer.encode(new["prompt"] + " " + new["response"], add_special_tokens=False)
        if whole[:len(prefix)] != prefix or len(whole) <= len(prefix):
            raise ValueError(f"ARC answer does not extend the prompt for {new['sample_id']}")
        new.update(input_tokens=len(whole), response_tokens=len(whole)-len(prefix)+1,
                   fold_key=new["sample_id"], source_question=row["question"])
        lines.append(json.dumps(new,ensure_ascii=False,separators=(",",":"))+"\n")
    content="".join(lines).encode("utf-8")
    digest=sha256(content).hexdigest()
    if digest!=historical_pool:
        raise ValueError(f"Historical ARC contents differ despite recovered order: {digest}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    report={"source":"allenai/ai2_arc/ARC-Challenge@210d026faf9955653af8916fad021475a3f00453/train",
            "parent_pool_rows":len(original),"ordered_ids_sha256":state["ordered_ids_sha256"],
            "reconstructed_pool_sha256":digest,"matches_final_archived_pool":True,
            "teacher_train_prefix_rows":860,"teacher_train_prefix_ids":ids[:860],
            "teacher_labels":"pending exact historical rotation recipe; no new forward executed"}
    args.output.with_name("HISTORICAL_ARC_POOL_RECOVERY.json").write_bytes(
        (json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
    print(f"Recovered {len(original)} rows with historical byte identity; teacher prefix 860.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("audit","features","official","tokenizer","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--config",type=Path)
    recover(parser.parse_args())
