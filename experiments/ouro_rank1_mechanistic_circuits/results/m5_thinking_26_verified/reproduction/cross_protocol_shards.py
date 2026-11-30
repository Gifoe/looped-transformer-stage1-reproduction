"""Disjoint Ouro-2.6B Thinking resumption under the legacy host lock."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from types import SimpleNamespace
import time
import uuid

KEY = "ouro-2.6b-thinking"
N = 12032
BATCH = 4
K = 4
ARMS = ("native", "controlled")
MODES = ("full_candidate", "letter", "generation")
COST_FIELDS = ("seconds", "peak_device_bytes", "core_calls", "dose_audit_device_seconds")
BATCH_FILE = re.compile(r"batch_(\d{6})\.json")
GENERATION = re.compile(r"^\s*(?:\(\s*)?([A-J])(?=\W|$)")
SCHEMA = 1
ASSET_NAMES = {"config.json","configuration_ouro.py","merges.txt","model.safetensors","modeling_ouro.py",
               "special_tokens_map.json","tokenizer.json","tokenizer_config.json","vocab.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encode(value):
    # Keep the original circuits.save payload byte format for raw predictions.
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        temporary.write_bytes(encode(value))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def file_lock(path, exclusive):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Active worker or coordinator owns {path}") from error
        yield


def legacy_paths(study):
    control = study / "multihost" / "m5_protocol_locks"
    return (study / "results" / "m5_protocol" / KEY, control / f"{KEY}.lock",
            control / f"{KEY}.split-active.json")


def batch_name(begin):
    return f"batch_{begin:06d}.json"


def existing_starts(root):
    found = {}
    for path in root.glob("batch_*.json"):
        match = BATCH_FILE.fullmatch(path.name)
        require(match is not None and path.is_file() and not path.is_symlink(), f"Invalid batch path {path}")
        found[int(match[1])] = path
    return found


def snapshot_args(plan):
    return SimpleNamespace(**{key: Path(plan["files"][key]) for key in ("model","v6","previous","controller")},
                           key=KEY, revision=plan["identity"]["revision"], batch=BATCH)


def read_inputs(files):
    source = files.previous / "data/e7/mmlu_pro.json"
    raw = source.read_bytes()
    data = json.loads(raw)
    require(len(data) == len({r["id"] for r in data}) == N, "Official population is incomplete")
    return data, sha(raw), sha(files.controller.read_bytes())


def verify_model_assets(study, files, verify_bytes):
    asset_map = study/"multihost"/f"assets_{KEY}.SHA256"
    raw = asset_map.read_bytes()
    records = {}
    for line in raw.decode().splitlines():
        digest,relative = line.split(maxsplit=1)
        path = study.parent/relative.lstrip("*")
        require(path.parent.resolve() == files.model and path.name not in records,
                "Model asset is outside the frozen snapshot or duplicated")
        require(path.is_file() and re.fullmatch("[0-9a-f]{64}",digest),"Invalid snapshot asset binding")
        if verify_bytes:
            require(file_sha(path) == digest,f"Snapshot asset SHA mismatch {path.name}")
        records[path.name] = digest
    require(set(records) == ASSET_NAMES,"The legacy snapshot asset set changed")
    return sha(raw)


def tokenizer_metadata(snapshot):
    from tokenizers import Tokenizer
    target = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    config = read(snapshot / "tokenizer_config.json")
    eos = config["eos_token"]
    eos_id = target.token_to_id(eos["content"] if isinstance(eos, dict) else eos)
    letters = [target.encode(f" {chr(65+i)}", add_special_tokens=False).ids[-1] for i in range(10)]
    require(eos_id is not None and len(set(letters)) == 10 and eos_id not in letters, "Unexpected tokenizer binding")
    return letters, eos_id


def decoded_prediction(text, n):
    match = GENERATION.match(text)
    prediction = ord(match[1]) - 65 if match else None
    return prediction if prediction is not None and prediction < n else None


def validate_batch(raw, data, begin, tokenizer):
    batch = json.loads(raw)
    items = data[begin:begin + BATCH]
    ids = [row["id"] for row in items]
    location = batch_name(begin)
    require(len(ids) == BATCH and set(batch) == {"ids", "arms"} and batch["ids"] == ids, f"Batch identity {location}")
    require(set(batch["arms"]) == set(ARMS), f"Arms differ {location}")
    letters, eos = tokenizer
    for label in ARMS:
        arm = batch["arms"][label]
        require(set(arm) == {*MODES, "generation_cost"}, f"Modes differ {location}/{label}")
        for mode in MODES:
            records = arm[mode]
            require([r["id"] for r in records] == ids, f"Mode identity {location}/{label}/{mode}")
            for row,item in zip(records,items,strict=True):
                gold, n = item["gold"], len(item["options"])
                require(row["gold"] == gold and 0 <= gold < n, f"Gold differs {location}/{label}/{mode}")
                if mode != "generation":
                    scores = row["scores" if mode == "full_candidate" else "logits"]
                    require(len(scores) == n and all(map(math.isfinite,scores)), f"Invalid scores {location}")
                    pred = max(range(n), key=scores.__getitem__)
                    if mode == "full_candidate":
                        other = [value for choice,value in enumerate(scores) if choice != gold]
                        shift = max(other)
                        margin = scores[gold] - (shift + math.log(sum(math.exp(value-shift) for value in other)))
                        require(row["pred"] == pred and math.isclose(row["margin"],margin,abs_tol=2e-5),
                                f"Full candidate metric differs {location}")
                        continue
                    token = row["greedy_token_id"]
                    mass, eos_mass = row["valid_letter_mass"], row["eos_mass"]
                    require(0 <= mass and 0 <= eos_mass and mass + eos_mass <= 1+2e-6
                            and row["greedy_is_candidate_letter"] == (token in letters[:n])
                            and row["greedy_is_eos"] == (token == eos),f"First letter flags differ {location}")
                else:
                    decoder = row["decode"]
                    text = decoder["text"]
                    pred = decoded_prediction(text,n)
                    strict = pred is not None and len(text.strip()) == 1 and text.strip() in "ABCDEFGHIJ"
                    require(type(decoder["n_tokens"]) is int and 0 <= decoder["n_tokens"] <= 8 and
                            type(decoder["hit_eos"]) is bool and row["strict_format"] == strict and row["f1"] is None,
                            f"Generation parser or decode metadata differs {location}")
                require((row["prediction"],row["correct"]) == (pred,int(pred == gold)),
                        f"Answer metric differs {location}/{label}/{mode}")
        cost = arm["generation_cost"]
        require(set(cost) == set(COST_FIELDS) and all(math.isfinite(cost[k]) and cost[k] >= 0 for k in COST_FIELDS),
                f"Generation cost differs {location}/{label}")
    return batch


def validate_ranges(prefix_end, ranges):
    require(0 < prefix_end < N and prefix_end % BATCH == 0, "Invalid legacy prefix boundary")
    require(set(ranges) == {"0","1"}, "Two workers are required")
    next_begin = prefix_end
    for shard in ("0","1"):
        start, stop = ranges[shard]
        require(start == next_begin and stop > start and stop <= N and stop % BATCH == 0,
                "Overlapping, missing, or nonaligned planned starts")
        next_begin = stop
    require(next_begin == N, "Incomplete plan")


def freeze(study, stage, files, confirmation):
    legacy, gate, active = legacy_paths(study)
    with file_lock(gate, exclusive=True):
        require(not active.exists() and not (stage / "PLAN.json").exists(), "A split plan already owns this study")
        require(not (legacy / "GPU_RUN.json").exists(), "Legacy already completed")
        require(confirmation["pid"] > 0 and confirmation["process_started_epoch"] < confirmation["process_stopped_epoch"],
                "A measured legacy owner interval is required")
        require(not Path(f"/proc/{confirmation['pid']}").exists(), "Legacy worker still exists")
        data,input_sha,controller_sha = read_inputs(files)
        identity = read(legacy / "LOCK.json")
        require((identity["model"], identity["revision"], identity["rank1"], identity["K"],
                 identity["counts"], identity["inputs_sha256"], identity["controller_sha256"])
                == (KEY, files.revision, files.controller.name, K, N, input_sha, controller_sha), "Legacy binding differs")
        require(read(legacy / "PACKING.json") == {"request_batch_size": BATCH}, "Legacy packing differs")
        tokenizer = tokenizer_metadata(files.model)
        existing = existing_starts(legacy)
        end = BATCH * len(existing)
        require(set(existing) == set(range(0,end,BATCH)), "Legacy output is not a single contiguous prefix")
        require(confirmation.get("possibly_interrupted_start") in (None,end) and end <= N-2*BATCH,
                "Handoff record must assign at most the first unseen start to legacy retry owner")
        require(all(confirmation["process_started_epoch"] - 2 <= p.stat().st_mtime
                    <= confirmation["process_stopped_epoch"] + 2 for p in existing.values()),
                "Legacy process window does not cover all prefix files")
        prefix = {}
        for begin, path in sorted(existing.items()):
            raw = path.read_bytes()
            validate_batch(raw,data,begin,tokenizer)
            prefix[path.name] = sha(raw)
        ranges = {"0":[end,end + BATCH*((N-end)//BATCH//2)],"1":[end + BATCH*((N-end)//BATCH//2),N]}
        validate_ranges(end,ranges)
        plan = {"schema":SCHEMA,"study":str(study),"stage":str(stage),"identity":identity,
                "files":{k:str(getattr(files,k)) for k in ("model","v6","previous","controller")},
                "legacy":{"timing":confirmation,"end":end,"batches":prefix,
                          "lock_sha":sha((legacy/"LOCK.json").read_bytes()),
                          "packing_sha":sha((legacy/"PACKING.json").read_bytes())},
                "batch":BATCH,"ranges":ranges,"model_assets_sha256":verify_model_assets(study,files,True),
                "worker_source_sha256":sha(Path(__file__).read_bytes()),
                "scorer_source_sha256":sha(Path(__file__).with_name("cross_protocol.py").read_bytes())}
        atomic(stage / "PLAN.json",plan)
        atomic(active,{"stage":str(stage),"plan_sha":sha((stage/"PLAN.json").read_bytes())})
        return plan


def load_plan(study, stage):
    path = stage / "PLAN.json"
    raw = path.read_bytes()
    digest = sha(raw)
    p = json.loads(raw)
    legacy, _, active = legacy_paths(study)
    require(read(active) == {"stage":str(stage),"plan_sha":digest}, "Plan lost model ownership or changed")
    require((p["schema"],p["study"],p["stage"],p["batch"]) == (SCHEMA,str(study),str(stage),BATCH), "Plan path differs")
    require(p["worker_source_sha256"] == sha(Path(__file__).read_bytes()) and
            p["scorer_source_sha256"] == sha(Path(__file__).with_name("cross_protocol.py").read_bytes()), "Staged code drifted")
    validate_ranges(p["legacy"]["end"],p["ranges"])
    require(sha((legacy/"LOCK.json").read_bytes()) == p["legacy"]["lock_sha"]
            and sha((legacy/"PACKING.json").read_bytes()) == p["legacy"]["packing_sha"]
            and not (legacy/"GPU_RUN.json").exists(), "The old output binding changed")
    actual = existing_starts(legacy)
    require({v.name:sha(v.read_bytes()) for v in actual.values()} == p["legacy"]["batches"],
            "The old prefix changed after split freeze")
    files = snapshot_args(p)
    require(verify_model_assets(study,files,False) == p["model_assets_sha256"],"Model asset manifest changed after freeze")
    data,input_sha,controller_sha = read_inputs(files)
    require((input_sha,controller_sha) == (p["identity"]["inputs_sha256"],p["identity"]["controller_sha256"]),
            "Inputs or controller changed after the split")
    return p,digest,legacy,files,data


def audit_commit(bundle, digest, shard, begin, data, tokenizer):
    raw_path = bundle / batch_name(begin)
    receipt_path = bundle / "BATCH.json"
    require(set(q.name for q in bundle.iterdir()) == {raw_path.name,receipt_path.name}
            and not raw_path.is_symlink() and not receipt_path.is_symlink(), f"Unexpected committed bundle {bundle}")
    receipt = read(receipt_path)
    raw = raw_path.read_bytes()
    require((receipt["plan_sha"],receipt["shard"],receipt["begin"],receipt["rows"],receipt["raw_sha"])
            == (digest,shard,begin,BATCH,sha(raw)),f"Invalid raw SHA or batch ownership {bundle}")
    require(receipt["end_epoch"] >= receipt["start_epoch"] > 0 and 0 <= receipt["score_wall_seconds"]
            <= receipt["end_epoch"] - receipt["start_epoch"] + 2, f"Invalid timing {bundle}")
    cuda_ms = receipt["scoring_cuda_event_ms"]
    require(math.isfinite(cuda_ms) and cuda_ms >= 0 and receipt["device"]["bf16"] is True and receipt["attempt"],
            f"Missing CUDA timing or launch identity {bundle}")
    validate_batch(raw,data,begin,tokenizer)
    return raw_path,receipt,sha(receipt_path.read_bytes())


def audit_shard(folder, plan, digest, shard, data, tokenizer, complete):
    start,stop = plan["ranges"][shard]
    committed = folder / "committed"
    valid = {}
    for bundle in committed.glob("batch_*"):
        match = re.fullmatch(r"batch_(\d{6})",bundle.name)
        require(match is not None and bundle.is_dir() and not bundle.is_symlink(), f"Unexpected shard output {bundle}")
        begin = int(match[1])
        require(begin in range(start,stop,BATCH) and begin not in valid, f"Out-of-range shard {bundle}")
        valid[begin] = audit_commit(bundle,digest,shard,begin,data,tokenizer)
    require(set(valid) == set(range(start,start+len(valid)*BATCH,BATCH)),
            f"Shard {shard} output is not a contiguous prefix")
    receipt_path = folder / "COMPLETE.json"
    require(not complete or receipt_path.exists(), f"No final receipt for shard {shard}")
    if receipt_path.exists():
        require(set(valid) == set(range(start,stop,BATCH)) and
                read(receipt_path) == shard_manifest(digest,shard,valid), f"Shard {shard} completion receipt differs")
    return valid


def shard_manifest(digest, shard, valid):
    return {"plan_sha":digest,"shard":shard,"batches":[[begin,receipt["raw_sha"],receipt_sha]
                     for begin,(_,receipt,receipt_sha) in sorted(valid.items())]}


def run_worker(study, stage, shard, launch=None, score=None, tokens=None):
    _, gate, _ = legacy_paths(study)
    device_lock = study/"multihost"/f"gpu_{shard}.lock"
    with (file_lock(device_lock,exclusive=True), file_lock(gate,exclusive=False),
          file_lock(stage/"shards"/shard/"worker.lock",exclusive=True)):
        p,digest,_,files,data = load_plan(study,stage)
        folder = stage/"shards"/shard
        require(not (stage/"MERGED.json").exists() and not (stage/"ROLLBACK.json").exists(), "Split no longer accepts work")
        tokenizer = tokens if tokens is not None else tokenizer_metadata(files.model)
        valid = audit_shard(folder,p,digest,shard,data,tokenizer,complete=False)
        start,stop = p["ranges"][shard]
        if len(valid) == (stop-start)//BATCH and (folder/"COMPLETE.json").exists():
            return
        device, model, arms, inference = launch(files) if launch is not None else load_model(files)
        require(device["bf16"] and device["capability"] == [8,9] and "4090" in device["name"],
                "Worker must use an RTX 4090 with BF16")
        require(device["name"] == p["legacy"]["timing"]["gpu_name"],"The worker GPU type differs from the legacy GPU")
        require(device["physical_slot"] == int(shard), "Worker is pinned to a different physical GPU")
        for _,receipt,_ in valid.values():
            require(receipt["device"] == device,"A resumed shard must keep the physical device and runtime")
        attempt = uuid.uuid4().hex
        active = folder/"ACTIVE_BATCH.json"
        if active.exists():
            stale = read(active)
            require((stale["plan_sha"],stale["shard"]) == (digest,shard)
                    and stale["begin"] in range(start,stop,BATCH), "Unrelated interrupted shard marker")
            atomic(folder/"attempts"/f"{attempt}.interrupted.json",{"prior":stale,"already_committed":stale["begin"] in valid})
        committed = folder/"committed"
        committed.mkdir(exist_ok=True)
        with inference():
            for begin in range(start,stop,BATCH):
                if begin in valid:
                    continue
                began = time.time()
                atomic(active,{"plan_sha":digest,"shard":shard,"begin":begin,"attempt":attempt,"start_epoch":began})
                tick = time.perf_counter()
                result,cuda_ms = (score or score_model)(model,arms,data[begin:begin+BATCH],K,begin)
                seconds = time.perf_counter()-tick
                raw = encode(result)
                ended = time.time()
                validate_batch(raw,data,begin,tokenizer)
                receipt = {"plan_sha":digest,"shard":shard,"begin":begin,"rows":BATCH,"raw_sha":sha(raw),
                           "start_epoch":began,"end_epoch":ended,"score_wall_seconds":seconds,
                           "scoring_cuda_event_ms":cuda_ms,"device":device,"attempt":attempt}
                temporary = committed/f".partial.{attempt}.{begin:06d}"
                temporary.mkdir()
                (temporary/batch_name(begin)).write_bytes(raw)
                (temporary/"BATCH.json").write_bytes(encode(receipt))
                bundle = committed/f"batch_{begin:06d}"
                require(not bundle.exists(),f"Refusing to replace an existing committed batch {begin}")
                temporary.rename(bundle)
                valid[begin] = audit_commit(bundle,digest,shard,begin,data,tokenizer)
                active.unlink()
        atomic(folder/"COMPLETE.json",shard_manifest(digest,shard,valid))


def load_model(files):
    import torch
    from cross_protocol import protocol_model
    require(torch.cuda.device_count() == 1,"Mask exactly one physical GPU")
    with torch.inference_mode():
        model, arms = protocol_model(files,K)
    props = torch.cuda.get_device_properties(model.device)
    slot = os.environ.get("CUDA_VISIBLE_DEVICES","")
    require(slot in {"0","1"},"Use one numeric CUDA_VISIBLE_DEVICES slot")
    device = {"name":props.name,"capability":[props.major,props.minor],"total_memory":props.total_memory,
              "physical_slot":int(slot),"bf16":torch.cuda.is_bf16_supported(including_emulation=False),
              "pytorch":torch.__version__,"cuda":torch.version.cuda}
    return device,model,arms,torch.inference_mode


def score_model(*args):
    import torch
    from cross_protocol import score_batch
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    batch = score_batch(*args)
    end.record()
    end.synchronize()
    return batch,start.elapsed_time(end)


def generation_work(raw_paths):
    outcomes = {arm:{field:0 for field in COST_FIELDS} for arm in ARMS}
    for path in raw_paths:
        data = read(path)
        for arm in ARMS:
            for key,value in data["arms"][arm]["generation_cost"].items():
                if key == "peak_device_bytes":
                    outcomes[arm][key] = max(outcomes[arm][key],value)
                else:
                    outcomes[arm][key] += value
    return outcomes


def append_immutable(path, raw):
    if path.exists():
        require(path.read_bytes() == raw,f"Existing peer byte mismatch {path}")
        return False
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        temporary.write_bytes(raw)
        os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def promote(study,stage,destination):
    canonical,gate,active = legacy_paths(study)
    with file_lock(gate,exclusive=True):
        require(not active.exists(),"A split plan remains active")
        require(destination.parent == study and destination != study/"results","Invalid verified sibling results")
        verified = destination/"m5_protocol"/KEY
        raw_receipt = (verified/"SPLIT_RECEIPT.json").read_bytes()
        receipt = json.loads(raw_receipt)
        terminal = read(stage/("ROLLBACK.json" if receipt["rollback"] else "MERGED.json"))
        plan_path = stage/"PLAN.json"
        plan = read(plan_path)
        require((terminal["destination"],terminal["receipt_sha"],terminal["plan_sha"],terminal["rows"])
                == (str(destination),sha(raw_receipt),sha(plan_path.read_bytes()),receipt["rows"]),
                "Sibling destination does not belong to the retired plan")
        require(all((canonical/name).read_bytes() == (verified/name).read_bytes()
                    for name in ("LOCK.json","PACKING.json")), "Legacy input lock or packing changed")
        expected = receipt["raw_sha256"]
        require(len(expected)*BATCH == receipt["rows"] and
                all(expected.get(name) == digest for name,digest in plan["legacy"]["batches"].items()),
                "Verified sibling lost old prefix data")
        have = {path.name:sha(path.read_bytes()) for path in existing_starts(canonical).values()}
        source = {path.name:path for path in existing_starts(verified).values()}
        require(set(source) == set(expected) and all(expected.get(name) == digest for name,digest in have.items())
                and set(plan["legacy"]["batches"]) <= set(have), "Canonical or verified sibling content changed")
        for name,path in source.items():
            require(file_sha(path) == expected[name],f"Verified sibling raw SHA changed {name}")
        done = verified/"GPU_RUN.json"
        require(done.exists() != receipt["rollback"],"Wrong terminal state for promotion")
        canonical_done = canonical/"GPU_RUN.json"
        canonical_receipt = canonical/"SPLIT_RECEIPT.json"
        require(not canonical_receipt.exists() or canonical_receipt.read_bytes() == raw_receipt,
                "An unrelated split produced the canonical receipt")
        if done.exists():
            entry = read(done)
            require(entry["n"] == N and entry["K"] == K and entry["batch_size"] == BATCH and
                    entry["split_receipt_sha"] == sha(raw_receipt) and len(expected) == N//BATCH,
                    "Terminal GPU receipt differs")
            require(not canonical_done.exists() or canonical_done.read_bytes() == done.read_bytes(),
                    "An unrelated GPU run already closed the canonical directory")
        else:
            require(not canonical_done.exists(),"A complete run already owns the canonical directory")
        copied = 0
        for name in sorted(set(expected)-set(have)):
            raw = source[name].read_bytes()
            require(sha(raw) == expected[name],f"Copied file changed {name}")
            copied += int(append_immutable(canonical/name,raw))
        append_immutable(canonical/"SPLIT_RECEIPT.json",raw_receipt)
        if done.exists():
            append_immutable(canonical/"GPU_RUN.json",done.read_bytes())
        result = {"plan_sha":terminal["plan_sha"],"rows":receipt["rows"],"copied_this_pass":copied,
                  "published_gpu_receipt":done.exists(),"rollback":receipt["rollback"]}
        atomic(stage/"PROMOTED.json",result)
        return result


def merge(study,stage,destination,rollback=False,tokens=None):
    legacy,gate,active = legacy_paths(study)
    with file_lock(gate,exclusive=True):
        terminal = stage/("ROLLBACK.json" if rollback else "MERGED.json")
        other = stage/("MERGED.json" if rollback else "ROLLBACK.json")
        require(not other.exists(),"Plan already retired with a different action")
        output_root = destination/"m5_protocol"/KEY
        if terminal.exists() and not active.exists():
            stored = read(terminal)
            raw = (output_root/"SPLIT_RECEIPT.json").read_bytes()
            require(stored["destination"] == str(destination) and stored["receipt_sha"] == sha(raw),
                    "Retired output destination or receipt changed")
            return json.loads(raw)
        p,digest,_,files,data = load_plan(study,stage)
        tokenizer = tokens if tokens is not None else tokenizer_metadata(files.model)
        # The unmodified runner derives this same guard from output.parent.
        require(destination.parent == study and destination != study/"results",
                "Use a distinct sibling results root under the guarded study")
        old_paths = existing_starts(legacy)
        merged = dict(old_paths)
        shards = {}
        timing = {}
        for shard in ("0","1"):
            folder = stage/"shards"/shard
            valid = audit_shard(folder,p,digest,shard,data,tokenizer,complete=not rollback)
            require(not (set(valid)&set(merged)),f"Cross-source overlap in shard {shard}")
            merged.update({begin:v[0] for begin,v in valid.items()})
            shards[shard] = valid
            if valid:
                attempts = [receipt for _,receipt,_ in valid.values()]
                devices = {json.dumps(receipt["device"],sort_keys=True) for receipt in attempts}
                require(len(devices) == 1 and attempts[0]["device"]["physical_slot"] == int(shard),
                        f"Shard {shard} changes physical device or runtime")
                timing[shard] = {"first_epoch":min(a["start_epoch"] for a in attempts),
                                 "last_epoch":max(a["end_epoch"] for a in attempts),
                                 "scored_batch_wall_seconds":sum(a["score_wall_seconds"] for a in attempts),
                                 "scoring_cuda_stream_span_seconds":sum(a["scoring_cuda_event_ms"] for a in attempts)/1000,
                                 "batches":len(attempts),"device":attempts[0]["device"],
                                 "generation_work":generation_work([valid[begin][0] for begin in sorted(valid)])}
        if len(timing) == 2:
            consistent = lambda device:{k:v for k,v in device.items() if k != "physical_slot"}
            require(consistent(timing["0"]["device"]) == consistent(timing["1"]["device"]),
                    "The two 4090 workers changed device type, BF16 support, or runtime")
        if not rollback:
            require(set(merged) == set(range(0,N,BATCH)) and len(merged)==N//BATCH, "Global coverage is not exact")
        ids = []
        manifest = {}
        for begin,path in sorted(merged.items()):
            raw = path.read_bytes()
            ids.extend(validate_batch(raw,data,begin,tokenizer)["ids"])
            manifest[batch_name(begin)] = sha(raw)
        require(ids == [r["id"] for begin in sorted(merged) for r in data[begin:begin+BATCH]],
                "Global ordered IDs differ")
        last = max((t["last_epoch"] for t in timing.values()),default=None)
        first = min((t["first_epoch"] for t in timing.values()),default=None)
        old = p["legacy"]["timing"]
        record = {"plan_sha":digest,"old_prefix":{"rows":p["legacy"]["end"],"process":old,
                  "process_wall_seconds":old["process_stopped_epoch"]-old["process_started_epoch"],
                  "generation_work":generation_work([old_paths[begin] for begin in sorted(old_paths)])},"shards":timing,
                  "new_concurrent_scoring_span_seconds":last-first if first is not None else 0,
                  "rows":len(ids),"raw_sha256":manifest,"rollback":rollback}
        receipt_sha = sha(encode(record))
        gpu_receipt = None
        if not rollback:
            gpu_receipt = {"seconds":record["new_concurrent_scoring_span_seconds"],"n":N,"K":K,
                           "gpu":timing["0"]["device"]["name"],"batch_size":BATCH,"split_receipt_sha":receipt_sha,
                           "seconds_definition":"new concurrent scoring wall, excludes old prefix"}
        if not destination.exists():
            scratch = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
            root = scratch/"m5_protocol"/KEY
            root.mkdir(parents=True)
            for name in ("LOCK.json","PACKING.json"):
                shutil.copyfile(legacy/name,root/name)
            for begin,path in merged.items():
                shutil.copyfile(path,root/batch_name(begin))
            require({path.name:sha(path.read_bytes()) for path in root.glob("batch_*.json")} == manifest,
                    "Staged copy changes raw bytes")
            atomic(root/"SPLIT_RECEIPT.json",record)
            if gpu_receipt is not None:
                atomic(root/"GPU_RUN.json",gpu_receipt)
            scratch.rename(destination)
        else:
            require(read(output_root/"SPLIT_RECEIPT.json") == record and
                    {path.name:sha(path.read_bytes()) for path in output_root.glob("batch_*.json")} == manifest
                    and all((output_root/name).read_bytes() == (legacy/name).read_bytes()
                            for name in ("LOCK.json","PACKING.json")), "Existing destination is not this same transaction")
            done = output_root/"GPU_RUN.json"
            require((read(done) if done.exists() else None) == gpu_receipt,"Destination GPU receipt differs")
        atomic(terminal,{"destination":str(destination),"plan_sha":digest,"rows":len(ids),"receipt_sha":receipt_sha})
        active.unlink()
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--stage",type=Path,required=True)
    sub = parser.add_subparsers(dest="command",required=True)
    plan = sub.add_parser("plan")
    for item in ("model","v6","previous","controller","legacy-timing"):
        plan.add_argument(f"--{item}",type=Path,required=True)
    plan.add_argument("--revision",required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--shard",choices=("0","1"),required=True)
    for mode in ("finalize","rollback-resume","promote"):
        command = sub.add_parser(mode)
        command.add_argument("--destination",type=Path,required=True)
    args = parser.parse_args()
    study,stage = args.study.resolve(),args.stage.resolve()
    if args.command == "plan":
        for item in ("model","v6","previous","controller"):
            setattr(args,item,getattr(args,item).resolve())
        require((study/"multihost") in stage.parents,"Stage a new directory under this study's multihost")
        result = freeze(study,stage,args,read(args.legacy_timing))
    elif args.command == "worker":
        run_worker(study,stage,args.shard)
        return
    elif args.command == "promote":
        result = promote(study,stage,args.destination.resolve())
    else:
        result = merge(study,stage,args.destination.resolve(),rollback=args.command == "rollback-resume")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
