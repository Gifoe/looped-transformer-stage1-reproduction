"""Audit completed Ouro Thinking MMLU-Pro archives without inference."""
import argparse
import ast
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

MODELS = {"ouro-1.4b-thinking":8,"ouro-2.6b-thinking":4}
MODES = ("full_candidate", "letter", "generation")
ARMS = ("native", "controlled")
N = 12032
GENERATOR = re.compile(r"^\s*(?:\(\s*)?([A-J])(?=\W|$)")
OUTPUT = Path("results/m5_protocol")
PREVIOUS = Path("../ouro-temporal-spatial-rank-20261130")
FROZEN_INPUT_SHA = "c82f9488f84e656c3f2d9ba4bccb0f37c1bdfa2d85fd444c39485ad16bdac468"
FROZEN_T1_SHA = "91d4919308bf9060ce0c44e4046e4851e7e59f65b9692c77045535f96534efd2"
HOST_TZ = "+08:00"
FROZEN_SPLIT_SHA = "ed37f0da06d6d21a877a08bd36180657c9606e31fe5a4ee2d9e095e683a211b8"


def read(path):
    return json.loads(path.read_bytes())


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_functions(path, names):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {n.name: sha(ast.dump(n, include_attributes=False).encode()) for n in tree.body
             if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names}
    assert found.keys() == set(names)
    return found


def get_last_model_paths(model):
    alias, snapshot, revision = Path(f"multihost/input_{model}.tsv").read_text().rstrip("\n").split("\t")
    assert alias == model
    path = Path("..") / snapshot
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    letters = [tok.encode(f" {chr(65+i)}", add_special_tokens=False).ids[-1] for i in range(10)]
    config = read(path / "tokenizer_config.json")
    eos_token = config["eos_token"]
    if isinstance(eos_token, dict):
        eos_token = eos_token["content"]
    eos = tok.token_to_id(eos_token)
    assert len(set(letters)) == 10 and eos is not None and eos not in letters
    return revision, letters, eos, path


def count_outcome(mode, row, item, option_ids, eos):
    gold = item["gold"]
    n = len(item["options"])
    assert row["gold"] == gold and 0 <= gold < n
    if mode == "full_candidate":
        scores = row["scores"]
        assert len(scores) == n and all(map(math.isfinite, scores))
        prediction = max(range(n), key=scores.__getitem__)
        assert row["pred"] == prediction
        challengers = [score for idx, score in enumerate(scores) if idx != gold]
        margin = scores[gold] - np.logaddexp.reduce(challengers)
        assert math.isclose(row["margin"], margin, abs_tol=2e-5)
        return int(prediction == gold), ()
    if mode == "letter":
        logits = row["logits"]
        assert len(logits) == n and all(map(math.isfinite, logits))
        prediction = max(range(n), key=logits.__getitem__)
        correct = int(prediction == gold)
        assert (row["prediction"], row["correct"]) == (prediction, correct)
        token_id = row["greedy_token_id"]
        assert row["greedy_is_candidate_letter"] == (token_id in option_ids[:n])
        assert row["greedy_is_eos"] == (token_id == eos)
        candidate_mass, eos_mass = row["valid_letter_mass"], row["eos_mass"]
        assert 0 <= candidate_mass <= 1 + 2e-6 and 0 <= eos_mass <= 1 and candidate_mass + eos_mass <= 1 + 2e-6
        return correct, (candidate_mass, eos_mass, row["greedy_is_candidate_letter"], row["greedy_is_eos"])
    decoded = row["decode"]
    text = decoded["text"]
    assert type(decoded["n_tokens"]) is int and 0 <= decoded["n_tokens"] <= 8
    assert type(decoded["hit_eos"]) is bool and row["f1"] is None
    match = GENERATOR.match(text)
    prediction = ord(match[1]) - 65 if match else None
    if prediction is not None and prediction >= n:
        prediction = None
    correct = int(prediction == gold)
    strict = prediction is not None and len(text.strip()) == 1 and text.strip() in "ABCDEFGHIJ"
    assert (row["prediction"], row["correct"], row["strict_format"]) == (prediction, correct, strict)
    return correct, (prediction is not None, strict, decoded["hit_eos"], decoded["n_tokens"])


def manifest_for(model):
    path = Path(f"multihost/m5_protocol_{model}.SHA256")
    mirrored = Path(f"multihost/m5_protocol_offloaded/{model}.MERGED")
    receipt = {}
    if not path.exists():
        when,stage = mirrored.read_text().strip().split(maxsplit=1)
        path = Path(stage)/"multihost"/path.name
        log = Path(stage)/"verified.log"
        rows = log.read_text().splitlines()
        assert all(row.endswith(": OK") for row in rows)
        receipt = {"mirrored_at":when, "verified_log_sha256":file_sha(log), "verified_count":len(rows)}
    entries = {}
    for line in path.read_text().splitlines():
        raw_hash, target = line.split(maxsplit=1)
        target = target.lstrip("*").removeprefix("./")
        assert target not in entries and re.fullmatch("[0-9a-f]{64}", raw_hash)
        entries[target] = raw_hash
    return entries, {"manifest_sha256":file_sha(path), **receipt}


def exact_mcnemar(rescued, damaged):
    n = rescued + damaged
    if n == 0:
        return 1.0,"1.00000000000E+0"
    denominator=1 << n
    numerator=min(denominator,2 * sum(math.comb(n,k) for k in range(min(rescued,damaged)+1)))
    with localcontext() as context:
        context.prec=32
        magnitude=format(Decimal(numerator)/Decimal(denominator),".11E")
    return numerator/denominator,magnitude


def paired_metrics(mode_rows):
    order = (*MODES, "generation_minus_full_candidate")
    values = {}
    metrics = {}
    for mode, panels in mode_rows.items():
        data = {arm:np.asarray([score for score,_ in panel],dtype=np.int8) for arm,panel in panels.items()}
        a,b = data["native"],data["controlled"]
        values[mode] = b-a
        rescued = int(((a==0)&(b==1)).sum())
        damaged = int(((a==1)&(b==0)).sum())
        corr = {key:int(v.sum()) for key,v in data.items()}
        p,p_magnitude=exact_mcnemar(rescued,damaged)
        metrics[mode] = {"n":len(a),"native_correct":corr["native"],"t1_correct":corr["controlled"],
                         "native_accuracy":float(a.mean()),"t1_accuracy":float(b.mean()),
                         "stable_correct":int(((a==1)&(b==1)).sum()),"rescued":rescued,
                         "damaged":damaged,"stable_wrong":int(((a==0)&(b==0)).sum()),
                         "mcnemar_exact_two_sided_p":p if p>0 else None,
                         "mcnemar_exact_two_sided_p_decimal":p_magnitude}
        if mode == "letter":
            masses = ("valid_letter_mass","eos_mass","greedy_is_candidate_letter","greedy_is_eos")
            metrics[mode]["behavior"] = {arm:dict(zip(masses,
                np.asarray([x for _,x in records]).mean(axis=0).tolist(),strict=True))
                for arm,records in panels.items()}
            for arm,records in panels.items():
                metrics[mode]["behavior"][arm]["unrestricted_greedy_candidate_letter_count"] = sum(x[2] for _,x in records)
                metrics[mode]["behavior"][arm]["unrestricted_greedy_eos_count"] = sum(x[3] for _,x in records)
        if mode == "generation":
            metrics[mode]["behavior"] = {}
            for arm,records in panels.items():
                parsed,strict,eos,tokens = np.asarray([x for _,x in records],dtype=int).T
                metrics[mode]["behavior"][arm] = {"parser_valid":int(parsed.sum()),"parser_valid_rate":float(parsed.mean()),
                    "strict_one_letter":int(strict.sum()),"strict_one_letter_rate":float(strict.mean()),
                    "decode_hit_eos":int(eos.sum()),"decode_hit_eos_rate":float(eos.mean()),
                    "total_decode_tokens":int(tokens.sum()),"mean_decode_tokens":float(tokens.mean()),
                    "decode_at_eight_token_cap":int((tokens==8).sum())}
            native_valid=np.asarray([v[0] for _,v in panels["native"]],dtype=bool)
            controlled_valid=np.asarray([v[0] for _,v in panels["controlled"]],dtype=bool)
            bins={"both_valid":native_valid & controlled_valid,"native_only_valid":native_valid & ~controlled_valid,
                  "t1_only_valid":~native_valid & controlled_valid,"neither_valid":~native_valid & ~controlled_valid}
            transitions={}
            for name,mask in bins.items():
                x,y=a[mask],b[mask]
                rescued=int(((x==0)&(y==1)).sum())
                damaged=int(((x==1)&(y==0)).sum())
                transitions[name]={"n":len(x),"native_correct":int(x.sum()),"t1_correct":int(y.sum()),
                    "stable_correct":int(((x==1)&(y==1)).sum()),"rescued":rescued,"damaged":damaged,
                    "stable_wrong":int(((x==0)&(y==0)).sum()),"net_correct":rescued-damaged}
            assert sum(q["n"] for q in transitions.values())==N
            assert sum(q["net_correct"] for q in transitions.values())==int((b-a).sum())
            metrics[mode]["parser_validity_transitions"]={"stratum_definition":"joint post-output parser status on identical questions",
                "interpretation":"descriptive accounting of observed true/false parser validity, not causal conditioning",
                "counts":transitions}
    values[order[-1]] = values["generation"] - values["full_candidate"]
    metrics[order[-1]] = {"n":N,"contrast":"(T1-Native) generation minus (T1-Native) full candidate, same question"}
    rng = np.random.default_rng(42)
    samples = {mode:[] for mode in order}
    for _ in range(50):
        index = rng.integers(0,N,(100,N))
        for mode in order:
            samples[mode].append(values[mode][index].mean(axis=1))
    for mode in order:
        x = values[mode]
        metrics[mode]["net_correct_equivalent"] = int(x.sum())
        metrics[mode]["delta_pp"] = 100*float(x.mean())
        metrics[mode]["paired_percentile_95_ci_pp"] = (100*np.quantile(np.concatenate(samples[mode]),[.025,.975])).tolist()
    metrics[order[-1]]["counts_by_question_difference"] = {str(d):int((values[order[-1]]==d).sum()) for d in range(-2,3)}
    dated = metrics[order[-1]]
    metrics["full_candidate_minus_generation"] = {"n":N,
        "contrast":"(T1-Native) full candidate minus (T1-Native) generation on the same question",
        "net_correct_equivalent":-dated["net_correct_equivalent"],"delta_pp":-dated["delta_pp"],
        "paired_percentile_95_ci_pp":[-v for v in dated["paired_percentile_95_ci_pp"][::-1]]}
    return metrics


def generation_work(parts):
    result = {arm:{} for arm in ARMS}
    for path in parts:
        data = read(path)
        for arm in ARMS:
            amounts = data["arms"][arm]["generation_cost"]
            for key,value in amounts.items():
                prior=result[arm].get(key,0)
                result[arm][key]=max(prior,value) if key=="peak_device_bytes" else prior+value
    return result


def same_measured_work(expected, actual):
    assert set(expected)==set(actual)
    for arm,fields in expected.items():
        assert set(fields)==set(actual[arm])
        for key,val in fields.items():
            assert math.isclose(val,actual[arm][key],rel_tol=1e-12,abs_tol=1e-12)


def audit_split_first_party(stage, root, receipt, data, option_ids, eos, snapshot):
    plan_path=stage/"PLAN.json"
    plan=read(plan_path)
    assert file_sha(plan_path)==FROZEN_SPLIT_SHA and plan["batch"]==4
    prefix_end=plan["legacy"]["end"]
    assert prefix_end==3436 and plan["ranges"]=={"0":[3436,7732],"1":[7732,12032]}
    assert plan["identity"]==read(root/"LOCK.json")
    assert plan["legacy"]["lock_sha"]==file_sha(root/"LOCK.json")
    assert plan["legacy"]["packing_sha"]==file_sha(root/"PACKING.json")
    assert Path(plan["files"]["model"]).resolve()==snapshot.resolve()
    assert plan["identity"]["inputs_sha256"]==FROZEN_INPUT_SHA
    assert plan["identity"]["controller_sha256"]==FROZEN_T1_SHA
    file_parts=stage.parent/"code"
    script_hashes={"scorer":file_sha(file_parts/"cross_protocol.py"),
                   "worker":file_sha(file_parts/"cross_protocol_shards.py")}
    assert script_hashes["scorer"]==plan["scorer_source_sha256"]
    assert script_hashes["worker"]==plan["worker_source_sha256"]
    assert plan["model_assets_sha256"]==file_sha(Path("multihost/assets_ouro-2.6b-thinking.SHA256"))
    prefix={f"batch_{start:06d}.json":file_sha(root/f"batch_{start:06d}.json") for start in range(0,prefix_end,4)}
    assert prefix==plan["legacy"]["batches"]
    old=receipt["old_prefix"]
    assert old["rows"]==prefix_end and old["process"]==plan["legacy"]["timing"]
    legacy_wall=old["process"]["process_stopped_epoch"]-old["process"]["process_started_epoch"]
    assert math.isclose(old["process_wall_seconds"],legacy_wall,abs_tol=1e-9)
    assert old["process"]["possibly_interrupted_start"] in (None,prefix_end)
    same_measured_work(generation_work([root/k for k in prefix]),old["generation_work"])
    merged=set(prefix)
    intervals={}
    per_shard={}
    for key in ("0","1"):
        directory=stage/"shards"/key
        assert not (directory/"ACTIVE_BATCH.json").exists()
        attempts=[file_sha(p) for p in sorted((directory/"attempts").glob("*.interrupted.json"))]
        lo,hi=plan["ranges"][key]
        start_names=[f"batch_{i:06d}" for i in range(lo,hi,4)]
        assert sorted(p.name for p in (directory/"committed").glob("batch_*"))==start_names
        expected=[]
        timing=[]
        files=[]
        for begin, name in zip(range(lo,hi,4),start_names,strict=True):
            batch=directory/"committed"/name/(name+".json")
            beta=batch.with_name("BATCH.json")
            r=read(beta)
            assert file_sha(batch)==file_sha(root/batch.name)==r["raw_sha"]==receipt["raw_sha256"][batch.name]
            assert batch.name not in merged
            assert (r["plan_sha"],r["shard"],r["begin"],r["rows"])==(FROZEN_SPLIT_SHA,key,begin,4)
            assert r["device"]["physical_slot"]==int(key) and r["device"]["capability"]==[8,9]
            assert r["device"]["bf16"] and "4090" in r["device"]["name"] and r["attempt"]
            assert r["end_epoch"] >= r["start_epoch"] > 0
            assert 0 <= r["score_wall_seconds"] <= r["end_epoch"] - r["start_epoch"] + 2
            assert math.isfinite(r["scoring_cuda_event_ms"]) and r["scoring_cuda_event_ms"]>=0
            ids=read(batch)["ids"]
            assert ids==[x["id"] for x in data[begin:begin+4]]
            expected.append([begin,r["raw_sha"],file_sha(beta)])
            timing.append(r)
            files.append(batch)
            merged.add(batch.name)
        complete=directory/"COMPLETE.json"
        assert read(complete)=={"plan_sha":FROZEN_SPLIT_SHA,"shard":key,"batches":expected}
        assert all(a["device"]==timing[0]["device"] for a in timing)
        span=min(a["start_epoch"] for a in timing),max(a["end_epoch"] for a in timing)
        intervals[key]=span
        expected_shard=receipt["shards"][key]
        assert len(timing)==expected_shard["batches"] and timing[0]["device"]==expected_shard["device"]
        assert math.isclose(span[0],expected_shard["first_epoch"],abs_tol=1e-9)
        assert math.isclose(span[1],expected_shard["last_epoch"],abs_tol=1e-9)
        assert math.isclose(sum(a["score_wall_seconds"] for a in timing),expected_shard["scored_batch_wall_seconds"],rel_tol=1e-12)
        assert math.isclose(sum(a["scoring_cuda_event_ms"] for a in timing)/1000,
                              expected_shard["scoring_cuda_stream_span_seconds"],rel_tol=1e-12)
        same_measured_work(generation_work(files),expected_shard["generation_work"])
        per_shard[key]={"complete_sha256":file_sha(complete),"range_inclusive_exclusive":[lo,hi],
                        "n_batches":len(timing),"interrupted_attempt_receipt_sha256":attempts}
    assert merged==set(receipt["raw_sha256"])=={f"batch_{begin:06d}.json" for begin in range(0,N,4)}
    overlap=max(0.,min(v[1] for v in intervals.values())-max(v[0] for v in intervals.values()))
    span=max(v[1] for v in intervals.values())-min(v[0] for v in intervals.values())
    assert math.isclose(span,receipt["new_concurrent_scoring_span_seconds"],abs_tol=1e-9)
    terminal=stage/"MERGED.json"
    promote=stage/"PROMOTED.json"
    assert read(terminal)["receipt_sha"]==file_sha(root/"SPLIT_RECEIPT.json")
    assert read(terminal)["plan_sha"]==FROZEN_SPLIT_SHA and read(terminal)["rows"]==N
    assert read(promote)["plan_sha"]==FROZEN_SPLIT_SHA and read(promote)["rows"]==N
    assert read(promote)["published_gpu_receipt"] and not read(promote)["rollback"]
    assert not Path("multihost/m5_protocol_locks/ouro-2.6b-thinking.split-active.json").exists()
    return {"plan_file_sha256":file_sha(plan_path),"worker_and_scorer_code_sha256":script_hashes,
            "finalized_stage_sha256":file_sha(terminal),"promotion_sha256":file_sha(promote),
            "per_shard":per_shard,"estimated_scoring_envelope_overlap_seconds":overlap,
            "legacy_possible_unsaved_retry_start":old["process"]["possibly_interrupted_start"]}


def check_model(model, width, data, input_sha, controller_sha, producer_stage=None):
    root = OUTPUT / model
    revision, option_ids, eos, snapshot = get_last_model_paths(model)
    bindings = {name: (root / name).read_bytes() for name in ("LOCK.json", "PACKING.json")}
    split = model=="ouro-2.6b-thinking"
    if split:
        bindings["SPLIT_RECEIPT.json"]=(root/"SPLIT_RECEIPT.json").read_bytes()
    lock = json.loads(bindings["LOCK.json"])
    assert (lock["model"], lock["revision"], lock["rank1"], lock["K"], lock["counts"]) == (
        model, revision, "rank1_t1.pt", 4, N)
    assert (lock["inputs_sha256"], lock["controller_sha256"]) == (input_sha, controller_sha)
    assert lock["seed_rule"] == "same input group, fixed seed for candidate comparisons"
    assert lock["generation_policy"] == "archived protocol on native decoder, no gold input"
    assert json.loads(bindings["PACKING.json"]) == {"request_batch_size": width}
    done_path = root / "GPU_RUN.json"
    files = sorted(root.glob("batch_*.json"))
    finished = done_path.exists() and len(files) == N // width
    if not finished:
        raise ValueError(f"{model}: finalized official batch files are absent")
    if finished:
        bindings[done_path.name] = done_path.read_bytes()
        done = json.loads(bindings[done_path.name])
        assert (done["n"], done["K"], done["batch_size"]) == (N, 4, width)
    manifest, transfer = manifest_for(model)
    mode_rows = {mode: {arm: [] for arm in ARMS} for mode in MODES}
    hashed = {}
    work = {arm:{} for arm in ARMS}
    for i, path in enumerate(files):
        assert path.name == f"batch_{i*width:06d}.json"
        payload = path.read_bytes()
        batch = json.loads(payload)
        originals = data[i*width:(i+1)*width]
        ids = [r["id"] for r in originals]
        assert len(ids) == width and batch["ids"] == ids
        assert set(batch["arms"]) == set(ARMS)
        for arm in ARMS:
            children = batch["arms"][arm]
            assert set(children) == {*MODES, "generation_cost"}
            costs = children["generation_cost"]
            assert set(costs) == {"seconds","peak_device_bytes","core_calls","dose_audit_device_seconds"}
            assert all(math.isfinite(v) and v >= 0 for v in costs.values())
            for key,value in costs.items():
                prior = work[arm].get(key,0)
                work[arm][key] = max(prior,value) if key == "peak_device_bytes" else prior+value
            for mode in MODES:
                assert [r["id"] for r in children[mode]] == ids
                mode_rows[mode][arm].extend(count_outcome(mode, r, src, option_ids, eos)
                                           for r, src in zip(children[mode], originals, strict=True))
        hashed[path.as_posix()] = sha(payload)
    for name, payload in bindings.items():
        hashed[(root / name).as_posix()] = sha(payload)
    assert len(files)==N//width and len(hashed)==N//width+3+int(split) and hashed==manifest
    aggregate = sha("".join(f"{k}\0{v}\n" for k, v in sorted(hashed.items())).encode())
    files_by_module = {n:file_sha(Path("code")/n) for n in ("cross_protocol.py","circuits.py","cross_geometry.py")}
    files_by_module.update({f"previous/{n}":file_sha(PREVIOUS/"code"/n)
                            for n in ("e7_eval.py","e7_backend.py","e8_backend.py","e1_atlas.py","temporal.py")})
    asset_manifest = Path(f"multihost/assets_{model}.SHA256")
    model_assets = {}
    for line in asset_manifest.read_text().splitlines():
        digest,relative = line.split(maxsplit=1)
        path = Path("..")/relative
        assert path.parent.resolve() == snapshot.resolve() and file_sha(path) == digest
        model_assets[path.name] = digest
    assert len(model_assets) == 9
    result = {
        "scope":f"{model}, K4, historical T1 transfer, labeled full official MMLU-Pro only",
        "observed_utc":datetime.now(timezone.utc).isoformat(),
        "coverage": len(files) * width,
        "row_records_validated": len(files) * width * len(ARMS) * len(MODES),
        "completed": finished,
        "raw_files": len(hashed),
        "raw_file_sha256_manifest_digest": aggregate,
        "transport":transfer,
        "input_sha256": input_sha,
        "controller_sha256": controller_sha,
        "ordered_ids_sha256":sha(("\n".join(row["id"] for row in data)+"\n").encode()),
        "snapshot_revision":revision,
        "snapshot_asset_manifest_sha256":file_sha(asset_manifest),
        "snapshot_assets":model_assets,
        "module_sha256":files_by_module,
        "circuits_scoring_ast_sha256":digest_functions(Path("code/circuits.py"),
            {"read","save","standard_task","packed","objective","margins","describe","by_item"}),
        "lock_sha256":sha(bindings["LOCK.json"]),
        "packing_sha256":sha(bindings["PACKING.json"]),
        "gpu_run_sha256":sha(bindings["GPU_RUN.json"]),
        "gpu_run":done,
        "first_batch_mtime_utc":datetime.fromtimestamp(files[0].stat().st_mtime,timezone.utc).isoformat(),
        "last_batch_mtime_utc":datetime.fromtimestamp(files[-1].stat().st_mtime,timezone.utc).isoformat(),
        "generation_reducer_work":work,
    }
    if split:
        frozen_raw=bindings["SPLIT_RECEIPT.json"]
        frozen=json.loads(frozen_raw)
        assert sha(frozen_raw)==done["split_receipt_sha"] and frozen["plan_sha"]==FROZEN_SPLIT_SHA
        assert frozen["rows"]==N and frozen["rollback"] is False
        assert frozen["old_prefix"]["rows"]==3436 and done["seconds"]==frozen["new_concurrent_scoring_span_seconds"]
        assert frozen["raw_sha256"]=={Path(name).name:val for name,val in hashed.items() if Path(name).name.startswith("batch_")}
        result["merged_split_receipt_sha256"]=sha(frozen_raw)
        result["merged_split_timing_and_work"]={k:v for k,v in frozen.items() if k!="raw_sha256"}
        if producer_stage is not None:
            result["producer_stage_verified"]=audit_split_first_party(producer_stage,root,frozen,data,option_ids,eos,snapshot)
    result["metrics"] = paired_metrics(mode_rows)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=MODELS,required=True)
    parser.add_argument("--producer-stage",type=Path)
    args=parser.parse_args()
    raw = (PREVIOUS / "data/e7/mmlu_pro.json").read_bytes()
    data = json.loads(raw)
    assert len(data) == len({r["id"] for r in data}) == N
    assert all(type(r["id"]) is str and 2 <= len(r["options"]) <= 10 for r in data)
    controller_sha = sha((PREVIOUS / "data/e8/rank1_t1.pt").read_bytes())
    assert sha(raw) == FROZEN_INPUT_SHA and controller_sha == FROZEN_T1_SHA
    print(json.dumps(check_model(args.model,MODELS[args.model],data,sha(raw),controller_sha,args.producer_stage),indent=2))


if __name__ == "__main__":
    main()
