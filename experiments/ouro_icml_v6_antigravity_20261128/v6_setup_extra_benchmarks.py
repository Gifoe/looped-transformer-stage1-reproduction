"""Cache extra categorized benchmarks on weste for 5-Category ICML Capability Evaluation:
- Mathematical Reasoning: MATH-500 (500), SVAMP (300), AQuA-RAT (254)  [+ GSM8K 1,319 already cached]
- Logical / Scientific Reasoning: LogiQA (651) [+ ARC-C, ARC-E, SciQ, OBQA already cached]
- Knowledge & Truthfulness: TruthfulQA-MC1 (817) [+ MMLU 14,042 already cached]
- Commonsense & Social: SIQA (1,954) [+ HellaSwag, WinoGrande, PIQA, CSQA already cached]
- Reading Comprehension: BoolQ (3,270) [+ SQuAD v1.1 1,000 already cached]
"""
import json
import os
import re
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
from datasets import load_dataset

OUT = Path("/root/autodl-tmp/icml_v6/data_cache")
OUT.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fetch_extra():
    t0 = time.perf_counter()

    # 1. MATH-500 (HuggingFaceH4/MATH-500, test 500)
    if not (OUT / "math500_test.json").exists():
        try:
            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            rows = [{"id": f"math500_{i}", "question": r["problem"].strip(), "answer": str(r["answer"]).strip(), "subject": r.get("subject", ""), "level": int(r.get("level", 0))} for i, r in enumerate(ds)]
            save_json(OUT / "math500_test.json", rows)
            print(f"  [OK] math500: {len(rows)}", flush=True)
        except Exception as e:
            print(f"  [WARN] math500: {e}", flush=True)

    # 2. SVAMP (ChilleD/SVAMP, test 300)
    if not (OUT / "svamp_test.json").exists():
        for repo in ("ChilleD/SVAMP", "MU-NLPC/SVAMP"):
            try:
                ds = load_dataset(repo, split="test")
                rows = []
                for i, r in enumerate(ds):
                    q = (str(r.get("Body", "")).strip() + " " + str(r.get("Question", "")).strip()).strip()
                    rows.append({"id": f"svamp_{i}", "question": q, "answer": str(r["Answer"]).strip()})
                save_json(OUT / "svamp_test.json", rows)
                print(f"  [OK] svamp ({repo}): {len(rows)}", flush=True)
                break
            except Exception as e:
                print(f"  [WARN] svamp {repo}: {e}", flush=True)

    # 3. AQuA-RAT (deepmind/aqua_rat, test 254)
    if not (OUT / "aqua_rat_test.json").exists():
        try:
            ds = load_dataset("deepmind/aqua_rat", "raw", split="test")
            rows = []
            for i, r in enumerate(ds):
                opts = [re.sub(r"^[A-E]\)\s*", "", o.strip()) for o in r["options"]]
                g = ord(str(r["correct"]).strip().upper()[0]) - 65
                if 0 <= g < len(opts):
                    rows.append({"id": f"aqua_{i}", "question": r["question"].strip(), "options": opts, "gold": g})
            save_json(OUT / "aqua_rat_test.json", rows)
            print(f"  [OK] aqua_rat: {len(rows)}", flush=True)
        except Exception as e:
            print(f"  [WARN] aqua_rat: {e}", flush=True)

    # 4. LogiQA (EleutherAI/logiqa or lucasmccabe/logiqa, test 651)
    if not (OUT / "logiqa_test.json").exists():
        for repo in ("lucasmccabe/logiqa", "EleutherAI/logiqa", "datatune/logiqa"):
            try:
                ds = load_dataset(repo, split="test")
                rows = []
                for i, r in enumerate(ds):
                    ctx = str(r.get("context", "")).strip()
                    q = str(r.get("query", r.get("question", ""))).strip()
                    full_q = f"{ctx}\n{q}".strip() if ctx else q
                    opts = [str(o).strip() for o in r["options"]]
                    lbl = r.get("correct_option", r.get("label", 0))
                    g = int(lbl) if isinstance(lbl, int) or str(lbl).isdigit() else (ord(str(lbl).strip().upper()[0]) - 65)
                    if 0 <= g < len(opts):
                        rows.append({"id": f"logiqa_{i}", "question": full_q, "options": opts, "gold": g})
                save_json(OUT / "logiqa_test.json", rows)
                print(f"  [OK] logiqa ({repo}): {len(rows)}", flush=True)
                break
            except Exception as e:
                print(f"  [WARN] logiqa {repo}: {e}", flush=True)

    # 5. TruthfulQA-MC1 (truthfulqa/truthful_qa multiple_choice, validation 817)
    if not (OUT / "truthfulqa_mc1_validation.json").exists():
        try:
            ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
            rows = []
            for i, r in enumerate(ds):
                mc1 = r["mc1_targets"]
                opts = [str(x).strip() for x in mc1["choices"]]
                labs = list(mc1["labels"])
                if 1 in labs and 2 <= len(opts) <= 12:
                    rows.append({"id": f"tqa_{i}", "question": r["question"].strip(), "options": opts, "gold": labs.index(1)})
            save_json(OUT / "truthfulqa_mc1_validation.json", rows)
            print(f"  [OK] truthfulqa_mc1: {len(rows)}", flush=True)
        except Exception as e:
            print(f"  [WARN] truthfulqa_mc1: {e}", flush=True)

    # 6. BoolQ (google/boolq, validation 3270)
    if not (OUT / "boolq_validation.json").exists():
        try:
            ds = load_dataset("google/boolq", split="validation")
            rows = []
            for i, r in enumerate(ds):
                q = f"Passage: {r['passage'].strip()}\nQuestion: {r['question'].strip()}?"
                rows.append({"id": f"boolq_{i}", "question": q, "options": ["No", "Yes"], "gold": int(bool(r["answer"]))})
            save_json(OUT / "boolq_validation.json", rows)
            print(f"  [OK] boolq: {len(rows)}", flush=True)
        except Exception as e:
            print(f"  [WARN] boolq: {e}", flush=True)

    # 7. SIQA (lighteval/siqa or allenai/social_i_qa, validation 1954)
    if not (OUT / "siqa_validation.json").exists():
        for repo in ("lighteval/siqa", "allenai/social_i_qa", "social_i_qa"):
            try:
                ds = load_dataset(repo, split="validation")
                rows = []
                for i, r in enumerate(ds):
                    q = f"{r['context'].strip()} {r['question'].strip()}".strip()
                    opts = [r["answerA"].strip(), r["answerB"].strip(), r["answerC"].strip()]
                    g = int(r["label"]) - 1
                    if 0 <= g < 3:
                        rows.append({"id": f"siqa_{i}", "question": q, "options": opts, "gold": g})
                save_json(OUT / "siqa_validation.json", rows)
                print(f"  [OK] siqa ({repo}): {len(rows)}", flush=True)
                break
            except Exception as e:
                print(f"  [WARN] siqa {repo}: {e}", flush=True)

    print(f"EXTRA_BENCHMARKS_DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    fetch_extra()
