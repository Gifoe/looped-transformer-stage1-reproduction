"""Prefetch ByteDance/Ouro-1.4B + verify & cache all parquet benchmarks on weste (96GB Blackwell)."""
import json
import os
import random
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path("/root/autodl-tmp/icml_v6/data_cache")
OUT.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fetch_all_datasets():
    t0 = time.perf_counter()

    # 1. ARC-Challenge & ARC-Easy
    for cfg_name, tag in [("ARC-Challenge", "arc_challenge"), ("ARC-Easy", "arc_easy")]:
        if all((OUT / f"{tag}_{s}.json").exists() for s in ("train", "validation", "test")):
            print(f"  [CACHED] {tag}", flush=True)
            continue
        ds = load_dataset("allenai/ai2_arc", cfg_name)
        for split in ("train", "validation", "test"):
            rows = []
            for r in ds[split]:
                labs = list(r["choices"]["label"])
                txts = list(r["choices"]["text"])
                ak = str(r["answerKey"]).strip()
                if ak not in labs:
                    continue
                rows.append({"id": r["id"], "question": r["question"].strip(), "options": txts, "gold": labs.index(ak)})
            save_json(OUT / f"{tag}_{split}.json", rows)
        print(f"  [OK] {tag}: train={len(ds['train'])}, val={len(ds['validation'])}, test={len(ds['test'])}", flush=True)

    # 2. SciQ
    if all((OUT / f"sciq_{s}.json").exists() for s in ("validation", "test")):
        print("  [CACHED] sciq", flush=True)
    else:
        ds = load_dataset("allenai/sciq")
        for split in ("validation", "test"):
            rows = []
            for i, r in enumerate(ds[split]):
                opts = [r["correct_answer"].strip(), r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
                rng = random.Random(f"sciq/{split}/{i}")
                order = [0, 1, 2, 3]
                rng.shuffle(order)
                rows.append({"id": f"sciq_{split}_{i}", "question": r["question"].strip(), "options": [opts[k] for k in order], "gold": order.index(0)})
            save_json(OUT / f"sciq_{split}.json", rows)
        print(f"  [OK] sciq: val={len(ds['validation'])}, test={len(ds['test'])}", flush=True)

    # 3. MMLU (dev 285, val 1531, test 14042)
    if all((OUT / f"mmlu_{s}.json").exists() for s in ("dev", "validation", "test")):
        print("  [CACHED] mmlu", flush=True)
    else:
        ds = load_dataset("cais/mmlu", "all")
        for split in ("dev", "validation", "test"):
            rows = []
            for i, r in enumerate(ds[split]):
                rows.append({
                    "id": f"mmlu_{split}_{i}", "subject": r["subject"],
                    "question": r["question"].strip(), "options": [str(c).strip() for c in r["choices"]], "gold": int(r["answer"]),
                })
            save_json(OUT / f"mmlu_{split}.json", rows)
        print(f"  [OK] mmlu: dev={len(ds['dev'])}, val={len(ds['validation'])}, test={len(ds['test'])}", flush=True)

    # 4. HellaSwag (validation 10042)
    if (OUT / "hellaswag_validation.json").exists():
        print("  [CACHED] hellaswag", flush=True)
    else:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        rows = []
        for i, r in enumerate(ds):
            ctx = (r["ctx_a"].strip() + " " + r["ctx_b"].strip()).strip()
            rows.append({"id": f"hs_{i}", "question": ctx, "options": [e.strip() for e in r["endings"]], "gold": int(r["label"])})
        save_json(OUT / "hellaswag_validation.json", rows)
        print(f"  [OK] hellaswag: val={len(rows)}", flush=True)

    # 5. WinoGrande (validation 1267)
    if (OUT / "winogrande_validation.json").exists():
        print("  [CACHED] winogrande", flush=True)
    else:
        ok = False
        for repo, cfg in [("allenai/winogrande", "winogrande_xl"), ("winogrande", "winogrande_xl"), ("EleutherAI/winogrande", "winogrande_xl")]:
            try:
                ds = load_dataset(repo, cfg, split="validation")
                rows = []
                for i, r in enumerate(ds):
                    sent = r["sentence"]
                    idx = sent.index("_")
                    pref = sent[:idx].strip()
                    suf = sent[idx + 1:].strip()
                    opt1 = (r["option1"].strip() + " " + suf).strip()
                    opt2 = (r["option2"].strip() + " " + suf).strip()
                    rows.append({"id": f"wg_{i}", "question": pref, "options": [opt1, opt2], "gold": int(r["answer"]) - 1, "sentence": sent, "opt_raw": [r["option1"], r["option2"]]})
                save_json(OUT / "winogrande_validation.json", rows)
                print(f"  [OK] winogrande ({repo}): val={len(rows)}", flush=True)
                ok = True
                break
            except Exception as e:
                print(f"  [WARN] winogrande {repo}: {e}", flush=True)
        if not ok:
            # Direct official allenai zip fallback
            zpath = OUT / "winogrande_1.1.zip"
            urllib.request.urlretrieve("https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip", zpath)
            with zipfile.ZipFile(zpath) as zf:
                raw = zf.read("winogrande_1.1/dev.jsonl").decode("utf-8").splitlines()
            rows = []
            for i, line in enumerate(raw):
                r = json.loads(line)
                sent = r["sentence"]
                idx = sent.index("_")
                pref, suf = sent[:idx].strip(), sent[idx + 1:].strip()
                rows.append({"id": f"wg_{i}", "question": pref, "options": [(r["option1"].strip() + " " + suf).strip(), (r["option2"].strip() + " " + suf).strip()], "gold": int(r["answer"]) - 1, "sentence": sent, "opt_raw": [r["option1"], r["option2"]]})
            save_json(OUT / "winogrande_validation.json", rows)
            zpath.unlink(missing_ok=True)
            print(f"  [OK] winogrande (direct zip): val={len(rows)}", flush=True)

    # 6. PIQA (validation 1838)
    if (OUT / "piqa_validation.json").exists():
        print("  [CACHED] piqa", flush=True)
    else:
        ok = False
        for repo in ("baber/piqa", "lighteval/piqa", "regisss/piqa", "ybisk/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                rows = []
                for i, r in enumerate(ds):
                    rows.append({"id": f"piqa_{i}", "question": r["goal"].strip(), "options": [r["sol1"].strip(), r["sol2"].strip()], "gold": int(r["label"])})
                save_json(OUT / "piqa_validation.json", rows)
                print(f"  [OK] piqa ({repo}): val={len(rows)}", flush=True)
                ok = True
                break
            except Exception as e:
                print(f"  [WARN] piqa {repo}: {e}", flush=True)
        if not ok:
            zpath = OUT / "piqa_valid.zip"
            urllib.request.urlretrieve("https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip", zpath)
            with zipfile.ZipFile(zpath) as zf:
                dev_q = [json.loads(l) for l in zf.read("physicaliqa-train-dev/dev.jsonl").decode("utf-8").splitlines()]
                dev_y = [int(l.strip()) for l in zf.read("physicaliqa-train-dev/dev-labels.lst").decode("utf-8").splitlines()]
            rows = [{"id": f"piqa_{i}", "question": r["goal"].strip(), "options": [r["sol1"].strip(), r["sol2"].strip()], "gold": y} for i, (r, y) in enumerate(zip(dev_q, dev_y))]
            save_json(OUT / "piqa_validation.json", rows)
            zpath.unlink(missing_ok=True)
            print(f"  [OK] piqa (direct zip): val={len(rows)}", flush=True)

    # 7. OpenBookQA & CommonsenseQA
    if not (OUT / "obqa_test.json").exists():
        ds = load_dataset("allenai/openbookqa", "main", split="test")
        rows = []
        for r in ds:
            labs = list(r["choices"]["label"])
            rows.append({"id": r["id"], "question": r["question_stem"].strip(), "options": list(r["choices"]["text"]), "gold": labs.index(r["answerKey"])})
        save_json(OUT / "obqa_test.json", rows)
        print(f"  [OK] obqa: test={len(rows)}", flush=True)
    else:
        print("  [CACHED] obqa", flush=True)

    if not (OUT / "csqa_validation.json").exists():
        ds = load_dataset("tau/commonsense_qa", split="validation")
        rows = []
        for r in ds:
            labs = list(r["choices"]["label"])
            if r["answerKey"] in labs:
                rows.append({"id": r["id"], "question": r["question"].strip(), "options": list(r["choices"]["text"]), "gold": labs.index(r["answerKey"])})
        save_json(OUT / "csqa_validation.json", rows)
        print(f"  [OK] csqa: val={len(rows)}", flush=True)
    else:
        print("  [CACHED] csqa", flush=True)

    # 8. GSM8K & SQuAD v1.1
    if not (OUT / "gsm8k_test.json").exists():
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [{"id": f"gsm8k_{i}", "question": r["question"].strip(), "answer": r["answer"].strip()} for i, r in enumerate(ds)]
        save_json(OUT / "gsm8k_test.json", rows)
        print(f"  [OK] gsm8k: test={len(rows)}", flush=True)
    else:
        print("  [CACHED] gsm8k", flush=True)

    if not (OUT / "squad_validation.json").exists():
        ds = load_dataset("rajpurkar/squad", split="validation")
        rows = [{"id": r["id"], "context": r["context"].strip(), "question": r["question"].strip(), "answers": list(r["answers"]["text"])} for r in ds.select(range(1500))]
        save_json(OUT / "squad_validation.json", rows)
        print(f"  [OK] squad: val={len(rows)}", flush=True)
    else:
        print("  [CACHED] squad", flush=True)

    # 9. MedMCQA
    if not (OUT / "medmcqa_train.json").exists():
        ds = load_dataset("openlifescienceai/medmcqa", split="train[:2000]")
        rows = []
        for i, r in enumerate(ds):
            cop = int(r["cop"])
            if 0 <= cop <= 3:
                opts = [str(r["opa"]).strip(), str(r["opb"]).strip(), str(r["opc"]).strip(), str(r["opd"]).strip()]
                if all(opts):
                    rows.append({"id": f"med_{i}", "question": r["question"].strip(), "options": opts, "gold": cop})
        save_json(OUT / "medmcqa_train.json", rows)
        print(f"  [OK] medmcqa: train={len(rows)}", flush=True)
    else:
        print("  [CACHED] medmcqa", flush=True)

    # 10. WikiText-2
    if not (OUT / "wikitext_fit.json").exists() or not (OUT / "wikitext_audit.json").exists():
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        for split, tag in [("train", "wikitext_fit"), ("validation", "wikitext_audit")]:
            docs = [r["text"].strip() for r in ds[split] if len(r["text"].strip()) >= 220 and not r["text"].strip().startswith("=")]
            save_json(OUT / f"{tag}.json", docs[:1024])
            print(f"  [OK] {tag}: {min(len(docs), 1024)} docs", flush=True)
    else:
        print("  [CACHED] wikitext", flush=True)

    print(f"ALL DATASETS CACHED in {time.perf_counter()-t0:.1f}s", flush=True)


def verify_ouro_and_check_7b():
    t0 = time.perf_counter()
    print("\nDownloading & verifying ByteDance/Ouro-1.4B...", flush=True)
    tok = AutoTokenizer.from_pretrained("ByteDance/Ouro-1.4B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "ByteDance/Ouro-1.4B", trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0}
    ).requires_grad_(False).eval()
    print(f"  Ouro-1.4B loaded in {time.perf_counter()-t0:.1f}s | d={model.config.hidden_size} | layers={model.config.num_hidden_layers} | mem={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    wdir = Path("/root/autodl-tmp/icml_v6/weights")
    for name in ("Best_ZeroLabel_4096.pt", "FixW_MeanMu_2048.pt", "Pareto_ZeroNLL_4096.pt", "ZeroQA_WikiText_4096.pt"):
        ck = torch.load(wdir / name, map_location="cpu", weights_only=False)
        st = ck["state"]
        print(f"  [CKPT OK] {name:26s} encode={tuple(st['encode.weight'].shape)} out={tuple(st['out.weight'].shape)} ||u||={st['out.weight'].float().norm():.4f} ||w||={st['encode.weight'].float().norm():.4f}", flush=True)

    from huggingface_hub import model_info
    for repo in ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-1.5B", "ByteDance/Ouro-2.6B", "NousResearch/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-14B"):
        try:
            info = model_info(repo)
            print(f"  [HF READY] {repo:32s} gated={info.gated}", flush=True)
        except Exception as e:
            print(f"  [HF FAIL ] {repo:32s} {e}", flush=True)


if __name__ == "__main__":
    fetch_all_datasets()
    verify_ouro_and_check_7b()
    print("V6_SETUP_COMPLETE", flush=True)
