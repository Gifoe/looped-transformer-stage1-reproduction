"""Audit one completed Ouro-1.4B Thinking MMLU-Pro archive without inference."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

MODEL = "ouro-1.4b-thinking"
BATCH = 8
MODES = ("full_candidate", "letter", "generation")
ARMS = ("native", "controlled")
N = 12032
GENERATOR = re.compile(r"^\s*(?:\(\s*)?([A-J])(?=\W|$)")
OUTPUT = Path("results/m5_protocol")
PREVIOUS = Path("../ouro-temporal-spatial-rank-20261130")
FROZEN_INPUT_SHA = "c82f9488f84e656c3f2d9ba4bccb0f37c1bdfa2d85fd444c39485ad16bdac468"
FROZEN_T1_SHA = "91d4919308bf9060ce0c44e4046e4851e7e59f65b9692c77045535f96534efd2"
HOST_TZ = "+08:00"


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
        return 1.0
    return min(1.0, (2 * sum(math.comb(n,k) for k in range(min(rescued,damaged)+1))) / (1 << n))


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
        metrics[mode] = {"n":len(a),"native_correct":corr["native"],"t1_correct":corr["controlled"],
                         "native_accuracy":float(a.mean()),"t1_accuracy":float(b.mean()),
                         "stable_correct":int(((a==1)&(b==1)).sum()),"rescued":rescued,
                         "damaged":damaged,"stable_wrong":int(((a==0)&(b==0)).sum()),
                         "mcnemar_exact_two_sided_p":exact_mcnemar(rescued,damaged)}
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
    return metrics


def check_model(model, width, data, input_sha, controller_sha):
    root = OUTPUT / model
    revision, option_ids, eos, snapshot = get_last_model_paths(model)
    bindings = {name: (root / name).read_bytes() for name in ("LOCK.json", "PACKING.json")}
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
    assert len(files) == 1504 and len(hashed) == 1507 and hashed == manifest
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
        "scope":"Ouro-1.4B Thinking, K4, historical T1 transfer, labeled full official MMLU-Pro only",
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
    result["metrics"] = paired_metrics(mode_rows)
    return result


def main():
    raw = (PREVIOUS / "data/e7/mmlu_pro.json").read_bytes()
    data = json.loads(raw)
    assert len(data) == len({r["id"] for r in data}) == N
    assert all(type(r["id"]) is str and 2 <= len(r["options"]) <= 10 for r in data)
    controller_sha = sha((PREVIOUS / "data/e8/rank1_t1.pt").read_bytes())
    assert sha(raw) == FROZEN_INPUT_SHA and controller_sha == FROZEN_T1_SHA
    print(json.dumps(check_model(MODEL, BATCH, data, sha(raw), controller_sha), indent=2))


if __name__ == "__main__":
    main()
