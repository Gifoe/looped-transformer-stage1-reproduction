"""Replay the same-item Thinking protocol interaction from immutable local archives."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile

import numpy as np

N = 12032
SEED = 42
DRAWS = 5000
INPUT_SHA = "c82f9488f84e656c3f2d9ba4bccb0f37c1bdfa2d85fd444c39485ad16bdac468"
ID_SHA = "afdd69ce7498c6bf77f36d6c476f2bbb1ddcdc5e245785500dcafcc9bd6a1654"
ROOT = Path("experiments/ouro_rank1_mechanistic_circuits/results")
MODEL_LOCKS = {
    "14": ("ouro-1.4b-thinking", 8, "b89c91f9b5f0768b34b80e708f3daff11aed0674"),
    "26": ("ouro-2.6b-thinking", 4, "828bb3f60cc083dea183eb45d5b55506a784d606"),
}
GEN_LETTER = re.compile(r"^\s*(?:\(\s*)?([A-J])(?=\W|$)")
ARMS = ("native", "controlled")
VIEWS = ("full_candidate", "letter", "generation")
TRANSITIONS = ("both_correct", "native_only_correct", "t1_only_correct", "neither_correct")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(repo, revision, filename):
    return subprocess.check_output(["git", "cat-file", "blob", f"{revision}:{filename.as_posix()}"], cwd=repo)


def generation_prediction(text, n_options):
    match = GEN_LETTER.match(text)
    prediction = ord(match[1])-65 if match else None
    return prediction if prediction is not None and prediction < n_options else None


def archived_metrics(repo, label, official):
    model, batch_size, revision = MODEL_LOCKS[label]
    rel = ROOT/f"m5_thinking_{label}_verified"
    verification_file = rel/"VERIFICATION.json"
    archive_file = rel/f"raw_ouro_{label}_thinking.tar.gz"
    for file in (archive_file, verification_file):
        assert (repo/file).read_bytes() == git_blob(repo, revision, file)
    verified = json.loads((repo/verification_file).read_bytes())
    reference = verified["provenance"] if label=="14" else verified["producer"]
    assert reference["input_sha256"] == INPUT_SHA and reference["ordered_ids_sha256"] == ID_SHA
    members = {}
    with tarfile.open(repo/archive_file,"r:gz") as archive:
        for item in archive:
            if item.isdir():
                assert PurePosixPath(item.name).parts == (model,)
                continue
            assert item.isfile()
            path = PurePosixPath(item.name)
            assert len(path.parts)==2 and path.parts[0]==model and path.name not in members
            members[path.name] = archive.extractfile(item).read()
    manifest = {f"results/m5_protocol/{model}/{name}":sha(raw) for name,raw in members.items()}
    digest = sha("".join(f"{k}\0{v}\n" for k,v in sorted(manifest.items())).encode())
    assert digest == reference["raw_file_sha256_manifest_digest"]
    assert len(members) == reference["raw_files"] == N//batch_size + 3 + int(label=="26")
    lock = json.loads(members["LOCK.json"])
    assert (lock["model"],lock["inputs_sha256"],lock["counts"],lock["K"]) == (model,INPUT_SHA,N,4)
    assert lock["controller_sha256"] == reference["controller_sha256"]
    assert json.loads(members["PACKING.json"]) == {"request_batch_size":batch_size}
    assert sha(members["LOCK.json"]) == reference["lock_sha256"]
    assert sha(members["GPU_RUN.json"]) == reference["gpu_run_sha256"]
    if label=="26":
        split=json.loads(members["SPLIT_RECEIPT.json"])
        assert sha(members["SPLIT_RECEIPT.json"]) == reference["merged_split_receipt_sha256"]
        assert all(split["raw_sha256"][name] == sha(raw) for name,raw in members.items() if name.startswith("batch_"))
    correctness = {view:{arm:[] for arm in ARMS} for view in VIEWS}
    validity = {arm:[] for arm in ARMS}
    batches = sorted(name for name in members if name.startswith("batch_"))
    assert batches == [f"batch_{start:06d}.json" for start in range(0,N,batch_size)]
    for start, filename in zip(range(0,N,batch_size),batches,strict=True):
        items = official[start:start+batch_size]
        ids = [row["id"] for row in items]
        obj = json.loads(members[filename])
        assert obj["ids"] == ids and set(obj["arms"]) == set(ARMS)
        for arm, record in obj["arms"].items():
            assert set(record)=={*VIEWS,"generation_cost"}
            for view in VIEWS:
                rows = record[view]
                assert [r["id"] for r in rows] == ids
                for row,official_row in zip(rows,items,strict=True):
                    gold = official_row["gold"]
                    n_options = len(official_row["options"])
                    assert row["gold"]==gold and 0<=gold<n_options
                    if view == "generation":
                        text = row["decode"]["text"]
                        pred = generation_prediction(text,n_options)
                        assert row["prediction"]==pred and row["correct"]==int(pred==gold)
                        validity[arm].append(pred is not None)
                    else:
                        scores = row["scores"] if view=="full_candidate" else row["logits"]
                        assert len(scores)==n_options and np.isfinite(scores).all()
                        pred = max(range(n_options),key=scores.__getitem__)
                        key = "pred" if view=="full_candidate" else "prediction"
                        assert row[key] == pred
                    correctness[view][arm].append(int(pred==gold))
    correct = {view:{arm:np.asarray(values,dtype=np.int8) for arm,values in arms.items()}
               for view,arms in correctness.items()}
    parsed = {arm:np.asarray(values,dtype=bool) for arm,values in validity.items()}
    return correct,parsed,{"revision":revision,"archive_sha256":sha((repo/archive_file).read_bytes()),
                           "verification_receipt_sha256":sha((repo/verification_file).read_bytes()),
                           "canonical_raw_member_manifest_digest":digest,"member_count":len(members),
                           "batch_count":len(batches),"controller_sha256":lock["controller_sha256"]}


def full_candidate_transitions(correct, parsed):
    new_valid = ~parsed["native"] & parsed["controlled"]
    assert int(new_valid.sum())==4399
    a,b=(correct["full_candidate"][arm].astype(bool) for arm in ARMS)
    hit=correct["generation"]["controlled"].astype(bool)
    masks={"t1_free_correct":new_valid & hit,"t1_free_incorrect":new_valid & ~hit,"total":new_valid}
    transitions=dict(zip(TRANSITIONS,(a & b,a & ~b,~a & b,~a & ~b),strict=True))
    out = {}
    for name,mask in masks.items():
        n=int(mask.sum())
        cells={k:int((mask & m).sum()) for k,m in transitions.items()}
        assert sum(cells.values())==n
        out[name]={"n":n,**cells,"native_full_correct":int((mask & a).sum()),"t1_full_correct":int((mask & b).sum())}
    assert (out["t1_free_correct"]["n"],out["t1_free_incorrect"]["n"])==(2068,2331)
    assert all(out["t1_free_correct"][key]+out["t1_free_incorrect"][key]==out["total"][key] for key in out["total"])
    return out


def protocol_interaction(c14,c26):
    def contrast(c):
        def diff(view):
            return c[view]["controlled"]-c[view]["native"]
        return diff("generation")-diff("full_candidate")
    delta=contrast(c26)-contrast(c14)
    total=int(delta.sum())
    assert total==2303
    rng=np.random.default_rng(SEED)
    samples=[]
    for _ in range(DRAWS//100):
        indices=rng.integers(0,N,(100,N))
        samples.append(delta[indices].mean(1))
    ci=(100*np.quantile(np.concatenate(samples),[.025,.975])).tolist()
    return {"n":N,
            "definition":"[(2.6 generation T1−Native)−(2.6 full-candidate T1−Native)]−same contrast for 1.4",
            "exact_sum_of_per_item_interactions":total,"point_pp":100*float(delta.mean()),
            "paired_percentile_95_ci_pp":ci,"resamples":DRAWS,"seed":SEED,
            "counts_by_item_interaction":{str(x):int((delta==x).sum()) for x in range(-4,5)}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--official",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    raw=args.official.read_bytes()
    assert sha(raw)==INPUT_SHA
    official=json.loads(raw)
    ids=[r["id"] for r in official]
    assert len(set(ids))==len(ids)==N
    ids_sha=sha(("\n".join(ids)+"\n").encode())
    assert ids_sha==ID_SHA
    gold_sha=sha("".join(f'{row["id"]}\t{row["gold"]}\n' for row in official).encode())
    c14,_,r14=archived_metrics(args.repo,"14",official)
    c26,p26,r26=archived_metrics(args.repo,"26",official)
    report={"scope":"published Ouro Thinking, shared official MMLU-Pro population, historical T1. Supplement only.",
            "official_input_sha256":INPUT_SHA,"ordered_id_sha256":ids_sha,"ordered_id_tab_gold_lf_sha256":gold_sha,
            "model_release_receipts":{"1.4B":r14,"2.6B":r26},
            "2.6B_t1_only_generation_parse_valid_cross_tab":full_candidate_transitions(c26,p26),
            "same_item_interaction":protocol_interaction(c14,c26),
            "limits":"Generation parse validity and free correctness define post-output descriptive strata. The within-item protocol contrast does not identify mediation, model capacity effects, or generalization to other checkpoints."}
    rendered=json.dumps(report,ensure_ascii=False,indent=2)+"\n"
    if args.out is not None:
        args.out.write_text(rendered,encoding="utf-8")
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=="__main__":
    main()
