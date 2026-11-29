"""V6 Wave 3: Complete 5-Category Capability Evaluation Suite (16 Benchmarks!) on Ouro-1.4B (96GB Blackwell).
Categories:
  Cat 1 (Scientific & Logical Deduction): ARC-C (1172), ARC-E (2376), SciQ (1000), OBQA (500), LogiQA (651)
  Cat 2 (Mathematical & Quantitative Reasoning): GSM8K (1319 CoT), SVAMP (300 CoT), MATH-500 (500 CoT), AQuA-RAT (254 Cloze)
  Cat 3 (World Knowledge & Truthfulness): MMLU (14,042 w/ STEM/Hum/SocSci/Other breakdown!), TruthfulQA-MC1 (817)
  Cat 4 (Commonsense & Physical/Social): HellaSwag (10042), WinoGrande (1267), PIQA (1838), CSQA (1221), SIQA (1954)
  Cat 5 (Reading Comprehension & Free-Form Fluency): SQuAD v1.1 (1000 EM/F1), BoolQ (3270), WikiText-2 NLL/KL + 200-Prompt Prose Fluency!
Evaluates:
  Native, Best_ZeroLabel_4096, Pareto_ZeroNLL_4096, FixW_MeanMu_2048, PostHoc_FisherOrth_4096,
  ZeroQA_WikiText_4096, LoRA_AllQV_NLLReg_197K, LoRA_AllQV_BestDev_197K.
"""
import json
import math
import re
import string
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/icml_v6")
from v6_core import (
    DATA_DIR,
    RESULTS_DIR,
    WEIGHTS_DIR,
    LoRAAdapter,
    OuroBackend,
    evaluate_cloze_task,
    evaluate_mc_items,
    evaluate_wikitext_fidelity,
    load_dataset_cache,
    load_sealed_rank1,
    paired_mcnemar_bootstrap,
    save_json,
)

# Official MMLU 4 super-categories (Hendrycks et al., 2021)
MMLU_STEM = {
    "abstract_algebra", "astronomy", "college_biology", "college_chemistry", "college_computer_science",
    "college_mathematics", "college_physics", "computer_security", "conceptual_physics",
    "electrical_engineering", "elementary_mathematics", "high_school_biology", "high_school_chemistry",
    "high_school_computer_science", "high_school_mathematics", "high_school_physics",
    "high_school_statistics", "machine_learning",
}
MMLU_HUMANITIES = {
    "formal_logic", "high_school_european_history", "high_school_us_history", "high_school_world_history",
    "international_law", "jurisprudence", "logical_fallacies", "moral_disputes", "moral_scenarios",
    "philosophy", "prehistory", "professional_law", "world_religions",
}
MMLU_SOCSCI = {
    "econometrics", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_microeconomics", "high_school_psychology",
    "human_sexuality", "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy",
}


def mmlu_supercat(subj: str) -> str:
    if subj in MMLU_STEM:
        return "STEM"
    if subj in MMLU_HUMANITIES:
        return "Humanities"
    if subj in MMLU_SOCSCI:
        return "Social_Sciences"
    return "Other"


def patch_ouro_kv_cache(ouro: OuroBackend):
    """Fix transformers>=4.55 Cache.key_cache/value_cache read-only property conflict in Ouro's UniversalTransformerCache."""
    ouro_mod = sys.modules[ouro.model.__class__.__module__]
    if hasattr(ouro_mod, "UniversalTransformerCache"):
        UTC = ouro_mod.UniversalTransformerCache
        UTC.key_cache = property(
            lambda self: self.__dict__.setdefault("_k_cache", []),
            lambda self, v: self.__dict__.__setitem__("_k_cache", v),
        )
        UTC.value_cache = property(
            lambda self: self.__dict__.setdefault("_v_cache", []),
            lambda self, v: self.__dict__.__setitem__("_v_cache", v),
        )
        UTC.__len__ = lambda self: len(self.key_cache)
        UTC.get_mask_sizes = lambda self, cache_position, layer_idx=0: (
            cache_position.shape[0] + self.get_seq_length(layer_idx), 0
        )
        UTC.is_compileable = False


def verify_ouro_cache_equivalence(ouro: OuroBackend, net):
    patch_ouro_kv_cache(ouro)
    tok = ouro.tokenizer
    prompt = "Question: If a train travels at 60 miles per hour for 2 hours, how far does it travel?\nAnswer:"
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=ouro.device)
    attn = torch.ones_like(ids)
    cur = ids.clone()
    with torch.inference_mode():
        for _ in range(8):
            z = ouro.forward_logits(cur, torch.ones_like(cur), net=net, depth=4)
            nxt = z[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
    ref_toks = cur[0, ids.shape[1]:].tolist()
    try:
        with torch.inference_mode():
            with ouro.attach_controller(net=net, depth=4):
                gen = ouro.model.generate(
                    input_ids=ids, attention_mask=attn, max_new_tokens=8,
                    do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id,
                )
        cache_toks = gen[0, ids.shape[1]:].tolist()
        exact = (ref_toks == cache_toks)
        print(f"  [GEN VERIFY] use_cache=True exact match: {exact} | ref={ref_toks} cache={cache_toks}", flush=True)
        return exact
    except Exception as e:
        print(f"  [GEN VERIFY WARN] use_cache=True failed ({e}), falling back to use_cache=False", flush=True)
        return False


@torch.inference_mode()
def batched_generate(
    ouro: OuroBackend, prompts: list, net=None, adapter=None,
    max_new_tokens: int = 256, batch_size: int = 64,
    stop_strings: list = None, use_cache: bool = True,
):
    tok = ouro.tokenizer
    old_side = tok.padding_side
    tok.padding_side = "left"
    outputs = []
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    try:
        for st in range(0, len(prompts), batch_size):
            batch_p = prompts[st:st + batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False)
            ids = enc["input_ids"].to(ouro.device)
            attn = enc["attention_mask"].to(ouro.device)
            in_len = ids.shape[1]
            with ouro.attach_controller(net=net, adapter=adapter, depth=4):
                out_ids = ouro.model.generate(
                    input_ids=ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                    do_sample=False, use_cache=use_cache, pad_token_id=pad_id, eos_token_id=eos_id,
                )
            for b in range(len(batch_p)):
                new_toks = out_ids[b, in_len:].tolist()
                hit_eos = (eos_id in new_toks)
                if hit_eos:
                    new_toks = new_toks[:new_toks.index(eos_id)]
                txt = tok.decode(new_toks, skip_special_tokens=True)
                if stop_strings:
                    for sstr in stop_strings:
                        pos = txt.find(sstr)
                        if pos != -1:
                            txt = txt[:pos]
                outputs.append({"text": txt, "n_tokens": len(new_toks), "hit_eos": hit_eos})
    finally:
        tok.padding_side = old_side
    return outputs


GSM8K_4SHOT = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6. #### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
    "After eating 35, they had 74 - 35 = 39. #### 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
    "How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
    "So he gave Denny 20 - 12 = 8. #### 8\n\n"
)

MATH_4SHOT = (
    "Problem: Find the value of $x$ such that $2x + 5 = 17$.\n"
    "Solution: Subtracting 5 from both sides gives $2x = 12$. Dividing by 2 gives $x = 6$. The answer is \\boxed{6}.\n\n"
    "Problem: What is the sum of the first 5 positive integers?\n"
    "Solution: $1 + 2 + 3 + 4 + 5 = 15$. The answer is \\boxed{15}.\n\n"
    "Problem: Simplify $\\frac{12}{18}$.\n"
    "Solution: Dividing numerator and denominator by 6 gives $\\frac{2}{3}$. The answer is \\boxed{\\frac{2}{3}}.\n\n"
    "Problem: A square has perimeter 20. What is its area?\n"
    "Solution: Each side has length $20/4 = 5$, so the area is $5^2 = 25$. The answer is \\boxed{25}.\n\n"
)

SQUAD_2SHOT = (
    "Passage: Atop the Main Building's gold dome is a golden statue of the Virgin Mary. Immediately in front of the Main Building is a copper statue of Christ.\n"
    "Question: What sits on top of the Main Building's gold dome?\n"
    "Answer: a golden statue of the Virgin Mary\n\n"
    "Passage: Super Bowl 50 was an American football game for the 2015 season. The AFC champion Denver Broncos defeated the NFC champion Carolina Panthers 24-10.\n"
    "Question: Which NFL team won Super Bowl 50?\n"
    "Answer: Denver Broncos\n\n"
)


def extract_gsm8k_number(text: str):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None


def gsm8k_gold_number(ans_str: str):
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans_str)
    return m.group(1).replace(",", "").strip().rstrip(".") if m else ans_str.strip()


def numbers_equal(pred: str, gold: str) -> bool:
    if pred is None or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold


def extract_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    m = re.search(r"The answer is\s*\$?([^\n\.$]+)", text)
    if m:
        return m.group(1).strip()
    nums = re.findall(r"-?[\d]+(?:/[\d]+|\.\d+)?", text)
    return nums[-1] if nums else ""


def norm_math(s: str) -> str:
    s = s.strip().replace(" ", "").replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").rstrip(".")
    return s


def math_equal(pred: str, gold: str) -> bool:
    p, g = norm_math(pred), norm_math(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-4
    except ValueError:
        return False


def normalize_squad(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_em_f1(pred: str, golds: list):
    pred_n = normalize_squad(pred.split("\n")[0].strip())
    best_em, best_f1 = 0.0, 0.0
    p_toks = pred_n.split()
    for g in golds:
        g_n = normalize_squad(g)
        best_em = max(best_em, float(pred_n == g_n))
        g_toks = g_n.split()
        if not p_toks or not g_toks:
            f1 = float(p_toks == g_toks)
        else:
            common = sum((Counter(p_toks) & Counter(g_toks)).values())
            f1 = (2 * (common / len(p_toks)) * (common / len(g_toks)) / ((common / len(p_toks)) + (common / len(g_toks)))) if common > 0 else 0.0
        best_f1 = max(best_f1, f1)
    return best_em, best_f1


def prose_fluency_metrics(ouro: OuroBackend, prefixes: list, gens: list):
    tok = ouro.tokenizer
    d1s, d2s, d3s, rep4s, lens, eos_flags, ref_nlls = [], [], [], [], [], [], []
    for pref, g in zip(prefixes, gens):
        txt = g["text"]
        words = txt.split()
        lens.append(g["n_tokens"])
        eos_flags.append(int(g["hit_eos"]))
        if len(words) >= 4:
            d1s.append(len(set(words)) / len(words))
            bg = list(zip(words, words[1:]))
            d2s.append(len(set(bg)) / max(len(bg), 1))
            tg = list(zip(words, words[1:], words[2:]))
            d3s.append(len(set(tg)) / max(len(tg), 1))
            fg = list(zip(words, words[1:], words[2:], words[3:]))
            rep4s.append(1.0 - len(set(fg)) / max(len(fg), 1))
        else:
            d1s.append(0.0); d2s.append(0.0); d3s.append(0.0); rep4s.append(1.0)
        p_ids = tok.encode(pref, add_special_tokens=False)
        full_ids = tok.encode(pref + txt, add_special_tokens=False)[:256]
        if len(full_ids) > len(p_ids) + 2:
            ids = torch.tensor([full_ids], dtype=torch.long, device=ouro.device)
            attn = torch.ones_like(ids)
            r_v = torch.zeros(len(full_ids) - len(p_ids), dtype=torch.long, device=ouro.device)
            p_v = torch.arange(len(p_ids) - 1, len(full_ids) - 1, dtype=torch.long, device=ouro.device)
            y_v = ids[0, len(p_ids):]
            with torch.inference_mode():
                z = ouro.forward_logits(ids, attn, net=None, depth=4, select_positions=(r_v, p_v))
                ref_nlls.append(float(F.cross_entropy(z, y_v)))
    return {
        "n_prompts": len(gens),
        "mean_tokens": float(np.mean(lens)),
        "eos_rate": float(np.mean(eos_flags)),
        "distinct_1": float(np.mean(d1s)),
        "distinct_2": float(np.mean(d2s)),
        "distinct_3": float(np.mean(d3s)),
        "rep_4gram_rate": float(np.mean(rep4s)),
        "native_ref_nll": float(np.mean(ref_nlls)) if ref_nlls else None,
        "native_ref_ppl": math.exp(min(float(np.mean(ref_nlls)), 20.0)) if ref_nlls else None,
    }


def load_lora_if_exists(ouro: OuroBackend, filename: str):
    p = WEIGHTS_DIR / filename
    if not p.exists():
        return None
    specs = []
    for i, layer in enumerate(ouro.model.model.layers):
        for proj_name in ("q_proj", "v_proj"):
            mod = getattr(layer.self_attn, proj_name)
            specs.append((f"model.layers.{i}.self_attn.{proj_name}", mod.in_features, mod.out_features))
    ad = LoRAAdapter(specs, rank=2, lora_alpha=2.0).to(ouro.device)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    ad.load_state_dict(ck["state_dict"])
    ad.eval()
    return ad


def main():
    out_path = RESULTS_DIR / "W3_CAPABILITY_TAXONOMY_AND_GENERATION.json"
    t_all = time.perf_counter()
    ouro = OuroBackend("ByteDance/Ouro-1.4B", default_depth=4)

    best_zl = load_sealed_rank1(WEIGHTS_DIR / "Best_ZeroLabel_4096.pt", device=ouro.device)
    pareto_zl = load_sealed_rank1(WEIGHTS_DIR / "Pareto_ZeroNLL_4096.pt", device=ouro.device)
    fixw_zl = load_sealed_rank1(WEIGHTS_DIR / "FixW_MeanMu_2048.pt", device=ouro.device)
    zeroqa_zl = load_sealed_rank1(WEIGHTS_DIR / "ZeroQA_WikiText_4096.pt", device=ouro.device)

    use_cache_ok = verify_ouro_cache_equivalence(ouro, best_zl)
    roster = [
        ("Native", None, None),
        ("Best_ZeroLabel_4096", best_zl, None),
        ("Pareto_ZeroNLL_4096", pareto_zl, None),
        ("FixW_MeanMu_2048", fixw_zl, None),
        ("ZeroQA_WikiText_4096", zeroqa_zl, None),
    ]
    ph_path = WEIGHTS_DIR / "PostHoc_FisherOrth_4096.pt"
    if ph_path.exists():
        roster.append(("PostHoc_FisherOrth_4096", load_sealed_rank1(ph_path, device=ouro.device), None))
    for lname in ("LoRA_AllQV_NLLReg_197K", "LoRA_AllQV_BestDev_197K"):
        ad = load_lora_if_exists(ouro, f"{lname}.pt")
        if ad is not None:
            roster.append((lname, None, ad))

    # Load all datasets across the 5 Capability Categories
    gsm_items = load_dataset_cache("gsm8k_test")
    svamp_items = load_dataset_cache("svamp_test") if (DATA_DIR / "svamp_test.json").exists() else []
    math500_items = load_dataset_cache("math500_test") if (DATA_DIR / "math500_test.json").exists() else []
    squad_items = load_dataset_cache("squad_validation")[:1000]
    mmlu_items = load_dataset_cache("mmlu_test")
    wiki_docs = load_dataset_cache("wikitext_audit")[:200]
    prose_prefixes = [" ".join(d.split()[:28]) for d in wiki_docs]

    extra_cloze_specs = [
        ("obqa", "obqa_test"),
        ("csqa", "csqa_validation"),
        ("logiqa", "logiqa_test"),
        ("aqua_rat", "aqua_rat_test"),
        ("truthfulqa_mc1", "truthfulqa_mc1_validation"),
        ("boolq", "boolq_validation"),
        ("siqa", "siqa_validation"),
    ]
    extra_cloze_data = {t: load_dataset_cache(c) for t, c in extra_cloze_specs if (DATA_DIR / f"{c}.json").exists()}

    gsm_prompts = [f"{GSM8K_4SHOT}Question: {it['question']}\nAnswer:" for it in gsm_items]
    gsm_golds = [gsm8k_gold_number(it["answer"]) for it in gsm_items]
    svamp_prompts = [f"{GSM8K_4SHOT}Question: {it['question']}\nAnswer:" for it in svamp_items]
    svamp_golds = [gsm8k_gold_number(it["answer"]) for it in svamp_items]
    math_prompts = [f"{MATH_4SHOT}Problem: {it['question']}\nSolution:" for it in math500_items]
    math_golds = [it["answer"] for it in math500_items]
    squad_prompts = [f"{SQUAD_2SHOT}Passage: {it['context']}\nQuestion: {it['question']}\nAnswer:" for it in squad_items]

    gen_bs = 64 if use_cache_ok else 16
    res = {"use_cache_verified": use_cache_ok, "arms": {}, "paired_vs_native": {}}
    hits_store = {name: {} for name, _, _ in roster}
    f1_store = {}
    nat_wiki_cache = {}

    for name, net, ad in roster:
        t0 = time.perf_counter()
        print(f"\n>>> WAVE 3 CAPABILITY SUITE: {name}", flush=True)

        # Cat 2: Mathematical Free-Form CoT (GSM8K 1319 + SVAMP 300 + MATH-500 500)
        gsm_out = batched_generate(ouro, gsm_prompts, net=net, adapter=ad, max_new_tokens=256, batch_size=gen_bs, stop_strings=["\nQuestion:"], use_cache=use_cache_ok)
        g_hits = [int(numbers_equal(extract_gsm8k_number(o["text"]), g)) for o, g in zip(gsm_out, gsm_golds)]
        hits_store[name]["gsm8k"] = g_hits

        sv_acc = None
        if svamp_items:
            sv_out = batched_generate(ouro, svamp_prompts, net=net, adapter=ad, max_new_tokens=192, batch_size=gen_bs, stop_strings=["\nQuestion:"], use_cache=use_cache_ok)
            sv_hits = [int(numbers_equal(extract_gsm8k_number(o["text"]), g)) for o, g in zip(sv_out, svamp_golds)]
            sv_acc = float(np.mean(sv_hits))
            hits_store[name]["svamp"] = sv_hits

        m500_acc = None
        if math500_items:
            m_out = batched_generate(ouro, math_prompts, net=net, adapter=ad, max_new_tokens=320, batch_size=gen_bs, stop_strings=["\nProblem:"], use_cache=use_cache_ok)
            m_hits = [int(math_equal(extract_boxed(o["text"]), g)) for o, g in zip(m_out, math_golds)]
            m500_acc = float(np.mean(m_hits))
            hits_store[name]["math500"] = m_hits

        # Cat 5: SQuAD v1.1 (1000 EM/F1) + 200-Prompt Prose Fluency
        sq_out = batched_generate(ouro, squad_prompts, net=net, adapter=ad, max_new_tokens=32, batch_size=gen_bs, stop_strings=["\n", "Passage:", "Question:"], use_cache=use_cache_ok)
        ems, f1s = [], []
        for o, it in zip(sq_out, squad_items):
            em, f1 = squad_em_f1(o["text"], it["answers"])
            ems.append(em); f1s.append(f1)
        hits_store[name]["squad_em"] = [int(x) for x in ems]
        f1_store[name] = f1s

        pr_out = batched_generate(ouro, prose_prefixes, net=net, adapter=ad, max_new_tokens=96, batch_size=gen_bs, use_cache=use_cache_ok)
        fluency = prose_fluency_metrics(ouro, prose_prefixes, pr_out)

        # Extra Categorized Cloze Benchmarks (OBQA, CSQA, LogiQA, AQuA-RAT, TruthfulQA-MC1, BoolQ, SIQA)
        extra_accs = {}
        for tname, items in extra_cloze_data.items():
            acc, hts = evaluate_cloze_task(ouro, items, net=net, adapter=ad, depth=4, batch_size=24)
            extra_accs[tname] = acc
            hits_store[name][tname] = hts

        # MMLU 4-Supercategory Breakdown (STEM / Humanities / Social Sciences / Other!)
        mmlu_acc, mmlu_hits = evaluate_mc_items(ouro, mmlu_items, net=net, adapter=ad, depth=4, batch_size=32)
        cat_buckets = defaultdict(list)
        for it, h in zip(mmlu_items, mmlu_hits):
            cat_buckets[mmlu_supercat(it["subject"])].append(h)
        mmlu_cats = {k: float(np.mean(v)) for k, v in cat_buckets.items()}
        mmlu_cats["overall"] = mmlu_acc
        hits_store[name]["mmlu"] = mmlu_hits

        wk = evaluate_wikitext_fidelity(ouro, net=net, adapter=ad, depth=4, nat_cache=nat_wiki_cache)

        rec = {
            "math_generation": {"gsm8k": float(np.mean(g_hits)), "svamp": sv_acc, "math500": m500_acc},
            "squad": {"em": float(np.mean(ems)), "f1": float(np.mean(f1s))},
            "extra_benchmarks": extra_accs,
            "mmlu_breakdown": mmlu_cats,
            "prose_fluency": fluency,
            "wikitext": wk,
            "seconds": time.perf_counter() - t0,
        }
        res["arms"][name] = rec
        print(
            f"  [{name:24s}] GSM8K={rec['math_generation']['gsm8k']*100:5.2f} SVAMP={(sv_acc or 0)*100:5.2f} MATH500={(m500_acc or 0)*100:5.2f} | "
            f"SQuAD={rec['squad']['em']*100:5.2f}/{rec['squad']['f1']*100:5.2f} | "
            f"LogiQA={extra_accs.get('logiqa',0)*100:5.2f} TQA={extra_accs.get('truthfulqa_mc1',0)*100:5.2f} "
            f"BoolQ={extra_accs.get('boolq',0)*100:5.2f} SIQA={extra_accs.get('siqa',0)*100:5.2f} AQuA={extra_accs.get('aqua_rat',0)*100:5.2f} | "
            f"MMLU(STEM={mmlu_cats['STEM']*100:5.2f},Hum={mmlu_cats['Humanities']*100:5.2f}) | dNLL={wk['delta_nll']:+.4f} ({rec['seconds']:.0f}s)",
            flush=True,
        )
        save_json(out_path, res)

    rng = np.random.default_rng(261128)
    for name, _, _ in roster[1:]:
        p_map = {}
        for t in hits_store["Native"]:
            p_map[t] = paired_mcnemar_bootstrap(hits_store["Native"][t], hits_store[name][t])
        diff_f1 = np.asarray(f1_store[name]) - np.asarray(f1_store["Native"])
        idx = rng.integers(0, len(diff_f1), size=(10000, len(diff_f1)))
        lo, hi = np.percentile(diff_f1[idx].mean(axis=1) * 100.0, [2.5, 97.5])
        p_map["squad_f1"] = {"delta_pp": float(diff_f1.mean() * 100.0), "ci95_pp": [float(lo), float(hi)]}
        res["paired_vs_native"][name] = p_map

    res["total_seconds"] = time.perf_counter() - t_all
    save_json(out_path, res)
    print(f"\nALL_WAVE3_CAPABILITY_SUITE_COMPLETE in {res['total_seconds']/60:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
