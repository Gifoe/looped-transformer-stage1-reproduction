"""V6 Wave 2: Fair NLL-Regularized PEFT + Matched-2K Baselines + Calibration + 5-Shot ICL Additivity.
Part 2A (W2_FAIR_PEFT_NLL_AND_2K.json):
  - Fair LoRA_AllQV (197K) & IA3_All (147K) with one-sided WikiText NLL trust penalty (lam sweep) + LR sweep
  - LoRA_r1_AllQV (98K), RMSNorm_Gain_Final (2,048), RMSNorm_Gain_PreLoop (2,048), VeRA_AllQV (2,432)
  - Full 31,737-question Official 7-Benchmark verification of best NLL-safe PEFT & 2K baselines vs Rank-1 winners!
Part 2B (W2_CALIBRATION_AND_5SHOT_ICL.json):
  - Training-free calibration baselines: Native, Unconditional PMI, DC-PMI (Holtzman et al. 2021),
    Contextual Calibration (Zhao et al. 2021), Rotated MC, and Rank-1 + DC-PMI additivity
  - 0-Shot vs 5-Shot ICL additivity on full ARC-C (1,172), ARC-E (2,376), SciQ (1,000), OBQA (500), and full MMLU (14,042)!
"""
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/icml_v6")
from v6_core import (
    RESULTS_DIR,
    WEIGHTS_DIR,
    IA3Adapter,
    LoRAAdapter,
    OuroBackend,
    RMSNormGainAdapter,
    UniversalRank1,
    VeRAAllQVAdapter,
    build_trust_seqs,
    cloze_logits_batch,
    evaluate_cloze_task,
    evaluate_fast_dev4,
    evaluate_mc_items,
    evaluate_official7,
    evaluate_wikitext_fidelity,
    load_dataset_cache,
    load_sealed_rank1,
    paired_mcnemar_bootstrap,
    save_json,
    score_mc_rotated,
    train_module,
)


def get_qv_specs(ouro: OuroBackend):
    specs = []
    for i, layer in enumerate(ouro.model.model.layers):
        for proj_name in ("q_proj", "v_proj"):
            mod = getattr(layer.self_attn, proj_name)
            specs.append((f"model.layers.{i}.self_attn.{proj_name}", mod.in_features, mod.out_features))
    return specs


# ---------------------------------------------------------------------------
# PART 2A: Fair PEFT + NLL Trust + Matched-2K Baselines + Full 31,737 Eval
# ---------------------------------------------------------------------------
def run_part2a_fair_peft(ouro: OuroBackend, arc_train: list, arc_mc: list, trust_seqs: list):
    out_path = RESULTS_DIR / "W2_FAIR_PEFT_NLL_AND_2K.json"
    if out_path.exists():
        print("[SKIP] W2_FAIR_PEFT already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ PART 2A: FAIR PEFT + NLL TRUST & MATCHED-2K BASELINES ================", flush=True)
    t0 = time.perf_counter()
    nat_dev = evaluate_fast_dev4(ouro, net=None, depth=4, fast_cap=300)
    nat_cache = {}
    nat_wiki = evaluate_wikitext_fidelity(ouro, net=None, depth=4, max_docs=48, batch_size=16, nat_cache=nat_cache)
    qv_specs = get_qv_specs(ouro)
    all_layers = list(range(len(ouro.model.model.layers)))
    d_kv = ouro.model.model.layers[0].self_attn.k_proj.out_features
    d_ff = ouro.model.model.layers[0].mlp.down_proj.in_features

    # Define comprehensive fair PEFT + matched-2K sweep
    # Format: (arm_name, family, builder_fn, lr, trust_lam, seeds)
    def mk_lora2():
        return LoRAAdapter(qv_specs, rank=2, lora_alpha=2.0)

    def mk_lora1():
        return LoRAAdapter(qv_specs, rank=1, lora_alpha=1.0)

    def mk_ia3():
        return IA3Adapter(all_layers, d=ouro.d, d_kv=d_kv, d_ff=d_ff)

    def mk_rmsnorm_final():
        return RMSNormGainAdapter(d=ouro.d, site="final_norm")

    def mk_rmsnorm_preloop():
        return RMSNormGainAdapter(d=ouro.d, site="pre_final_loop")

    def mk_vera():
        return VeRAAllQVAdapter(qv_specs, rank=8, seed=26112801)  # 48*8 + 2048 = 2,432 params!

    configs = [
        # LoRA All-QV r=2 (393,216 params): Fair LR x NLL trust sweep
        ("LoRA_AllQV_lr1e-4_lam0",    "LoRA_AllQV",      mk_lora2,           1e-4, 0.0, (26112801, 26112802)),
        ("LoRA_AllQV_lr1e-4_lam2",    "LoRA_AllQV",      mk_lora2,           1e-4, 2.0, (26112801, 26112802)),
        ("LoRA_AllQV_lr3e-4_lam0",    "LoRA_AllQV",      mk_lora2,           3e-4, 0.0, (26112801, 26112802)),
        ("LoRA_AllQV_lr3e-4_lam4",    "LoRA_AllQV",      mk_lora2,           3e-4, 4.0, (26112801, 26112802)),
        # LoRA All-QV r=1 (196,608 params)
        ("LoRA_r1_AllQV_lr3e-4_lam2", "LoRA_r1",         mk_lora1,           3e-4, 2.0, (26112801, 26112802)),
        # IA3 All (147,456 params): Fair NLL trust sweep
        ("IA3_All_lr1e-3_lam0",       "IA3_All",         mk_ia3,             1e-3, 0.0, (26112801, 26112802)),
        ("IA3_All_lr1e-3_lam2",       "IA3_All",         mk_ia3,             1e-3, 2.0, (26112801, 26112802)),
        # Matched ~2,048-param baselines!
        ("RMSNorm_Final_2048_lr3e-3",   "RMSNorm_Final",   mk_rmsnorm_final,   3e-3, 0.0, (26112801, 26112802)),
        ("RMSNorm_PreLoop_2048_lr3e-3", "RMSNorm_PreLoop", mk_rmsnorm_preloop, 3e-3, 0.0, (26112801, 26112802)),
        ("VeRA_AllQV_2432_lr3e-3_lam0", "VeRA_AllQV",      mk_vera,            3e-3, 0.0, (26112801, 26112802)),
        ("VeRA_AllQV_2432_lr3e-3_lam2", "VeRA_AllQV",      mk_vera,            3e-3, 2.0, (26112801, 26112802)),
    ]

    sweep_res = {}
    best_by_family = {}  # family -> (score, arm_name, state_dict, builder_fn, rec)
    best_nllsafe_by_family = {}  # family -> best with dNLL <= 0.03

    for arm_name, fam, builder, lr, lam, seeds in configs:
        runs = []
        for s in seeds:
            mod = builder()
            mod, tr = train_module(
                ouro, arc_train, mod, is_adapter=True, objective="hard_pseudo",
                mc_probs=arc_mc, train_depths=[3, 4], steps=420, batch_size=4,
                lr=lr, wd=0.03, trust_lam=lam, trust_seqs=trust_seqs, seed=s, tag=arm_name,
            )
            ev = evaluate_fast_dev4(ouro, adapter=mod, depth=4, fast_cap=300)
            wk = evaluate_wikitext_fidelity(ouro, adapter=mod, depth=4, max_docs=48, batch_size=16, nat_cache=nat_cache)
            rec = {
                "seed": s, "n_params": tr["n_params"], "seconds": tr["seconds"],
                "macro4": ev["macro4"], "cloze3": ev["cloze3"], "mmlu_val": ev["mmlu_val"],
                "delta_macro4_pp": (ev["macro4"] - nat_dev["macro4"]) * 100.0,
                "delta_cloze3_pp": (ev["cloze3"] - nat_dev["cloze3"]) * 100.0,
                "delta_mmlu_pp": (ev["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
                "delta_nll": wk["delta_nll"], "kl": wk["kl_nat_to_ctrl"],
            }
            runs.append(rec)
            # Track best single checkpoint per family (overall and NLL-safe)
            sd_cpu = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            if fam not in best_by_family or rec["delta_macro4_pp"] > best_by_family[fam][0]:
                best_by_family[fam] = (rec["delta_macro4_pp"], f"{arm_name}_s{s}", sd_cpu, builder, rec)
            if rec["delta_nll"] <= 0.035:
                if fam not in best_nllsafe_by_family or rec["delta_macro4_pp"] > best_nllsafe_by_family[fam][0]:
                    best_nllsafe_by_family[fam] = (rec["delta_macro4_pp"], f"{arm_name}_s{s}", sd_cpu, builder, rec)
            del mod
            torch.cuda.empty_cache()

        summary = {
            "family": fam, "n_params": runs[0]["n_params"], "lr": lr, "trust_lam": lam,
            "delta_macro4_mean": float(np.mean([r["delta_macro4_pp"] for r in runs])),
            "delta_macro4_std": float(np.std([r["delta_macro4_pp"] for r in runs], ddof=1)),
            "delta_cloze3_mean": float(np.mean([r["delta_cloze3_pp"] for r in runs])),
            "delta_mmlu_mean": float(np.mean([r["delta_mmlu_pp"] for r in runs])),
            "delta_nll_mean": float(np.mean([r["delta_nll"] for r in runs])),
            "kl_mean": float(np.mean([r["kl"] for r in runs])),
            "runs": runs,
        }
        sweep_res[arm_name] = summary
        print(
            f"  [{arm_name:28s}] p={summary['n_params']:6d} | dMac4={summary['delta_macro4_mean']:+.2f} "
            f"dClz3={summary['delta_cloze3_mean']:+.2f} dMMLU={summary['delta_mmlu_mean']:+.2f} | "
            f"dNLL={summary['delta_nll_mean']:+.4f} KL={summary['kl_mean']:.4f}",
            flush=True,
        )

    # Full 31,737-question Official 7-Benchmark evaluation of the strongest PEFT & 2K winners + our Rank-1 winners!
    print("\n  Running FULL 31,737-question Official-7 comparison for Fair PEFT + Matched-2K vs Rank-1 Winners...", flush=True)
    ev_nat, hits_nat = evaluate_official7(ouro, net=None, depth=4)
    best_zl = load_sealed_rank1(WEIGHTS_DIR / "Best_ZeroLabel_4096.pt", device=ouro.device)
    pareto_zl = load_sealed_rank1(WEIGHTS_DIR / "Pareto_ZeroNLL_4096.pt", device=ouro.device)
    fixw_zl = load_sealed_rank1(WEIGHTS_DIR / "FixW_MeanMu_2048.pt", device=ouro.device)

    official7_table = {"Native": ev_nat}
    official7_hits = {"Native": hits_nat}
    for alias, net in [("Best_ZeroLabel_4096", best_zl), ("Pareto_ZeroNLL_4096", pareto_zl), ("FixW_MeanMu_2048", fixw_zl)]:
        ev, hts = evaluate_official7(ouro, net=net, depth=4)
        official7_table[alias] = ev
        official7_hits[alias] = hts

    # Pick champions to evaluate on Official-7:
    # 1) Best NLL-safe LoRA_AllQV (fair Pareto LoRA!), 2) Best overall LoRA_AllQV,
    # 3) Best NLL-safe IA3_All (fair Pareto IA3!), 4) Best RMSNorm_PreLoop_2048, 5) Best VeRA_AllQV_2432
    eval_roster = []
    if "LoRA_AllQV" in best_nllsafe_by_family:
        eval_roster.append(("LoRA_AllQV_NLLReg_197K", best_nllsafe_by_family["LoRA_AllQV"]))
    if "LoRA_AllQV" in best_by_family:
        eval_roster.append(("LoRA_AllQV_BestDev_197K", best_by_family["LoRA_AllQV"]))
    if "IA3_All" in best_nllsafe_by_family:
        eval_roster.append(("IA3_All_NLLReg_147K", best_nllsafe_by_family["IA3_All"]))
    if "RMSNorm_PreLoop" in best_by_family:
        eval_roster.append(("RMSNorm_PreLoop_2048", best_by_family["RMSNorm_PreLoop"]))
    if "RMSNorm_Final" in best_by_family:
        eval_roster.append(("RMSNorm_Final_2048", best_by_family["RMSNorm_Final"]))
    if "VeRA_AllQV" in best_by_family:
        eval_roster.append(("VeRA_AllQV_2432", best_by_family["VeRA_AllQV"]))

    # Save best NLL-regularized LoRA checkpoint for Wave 3 GSM8K/SQuAD audit!
    for label, (_, tag, sd_cpu, builder, dev_rec) in eval_roster:
        mod = builder().to(ouro.device)
        mod.load_state_dict(sd_cpu)
        mod.eval()
        if label in ("LoRA_AllQV_NLLReg_197K", "LoRA_AllQV_BestDev_197K"):
            torch.save({"state_dict": sd_cpu, "meta": dev_rec, "tag": tag}, WEIGHTS_DIR / f"{label}.pt")
        ev, hts = evaluate_official7(ouro, adapter=mod, depth=4)
        ev["selected_tag"] = tag
        ev["dev_rec"] = dev_rec
        official7_table[label] = ev
        official7_hits[label] = hts
        print(
            f"  [OFFICIAL-7] {label:25s}: Mac7={ev['accs']['macro7']*100:5.2f}% | "
            f"ARC-C={ev['accs']['arc_challenge']*100:5.2f} MMLU={ev['accs']['mmlu']*100:5.2f} "
            f"HS={ev['accs']['hellaswag']*100:5.2f} | dNLL={dev_rec['delta_nll']:+.4f}",
            flush=True,
        )
        del mod
        torch.cuda.empty_cache()

    # Exact paired McNemar + bootstrap of Best_ZeroLabel_4096 & Pareto_ZeroNLL_4096 vs each PEFT champion
    paired_stats = {}
    for ref in ("Best_ZeroLabel_4096", "Pareto_ZeroNLL_4096", "FixW_MeanMu_2048"):
        paired_stats[ref] = {}
        for other in official7_hits:
            if other == ref:
                continue
            paired_stats[ref][f"vs_{other}"] = {
                t: paired_mcnemar_bootstrap(official7_hits[other][t], official7_hits[ref][t])
                for t in official7_hits[ref]
            }

    res = {
        "native_dev4": nat_dev,
        "native_wiki": nat_wiki,
        "sweep": sweep_res,
        "official7_table": official7_table,
        "paired_stats": paired_stats,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)
    return res


# ---------------------------------------------------------------------------
# PART 2B: Training-Free Calibration Baselines + 0-Shot vs 5-Shot ICL Additivity
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_part2b_calibration_and_5shot(ouro: OuroBackend):
    out_path = RESULTS_DIR / "W2_CALIBRATION_AND_5SHOT_ICL.json"
    if out_path.exists():
        print("[SKIP] W2_CALIBRATION already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ PART 2B: CALIBRATION BASELINES & 5-SHOT ICL ADDITIVITY ================", flush=True)
    t0 = time.perf_counter()
    best_zl = load_sealed_rank1(WEIGHTS_DIR / "Best_ZeroLabel_4096.pt", device=ouro.device)
    pareto_zl = load_sealed_rank1(WEIGHTS_DIR / "Pareto_ZeroNLL_4096.pt", device=ouro.device)
    fixw_zl = load_sealed_rank1(WEIGHTS_DIR / "FixW_MeanMu_2048.pt", device=ouro.device)

    # 1. Training-Free Calibration Baselines (Native, PMI, DC-PMI, Rotated MC, Rank-1, Rank-1 + DC-PMI)
    # Tasks: ARC-C test (1,172), ARC-E test (2,376), SciQ test (1,000), OBQA test (500), CSQA val (1,221)
    cal_tasks = [
        ("arc_challenge", "arc_challenge_test"),
        ("arc_easy", "arc_easy_test"),
        ("sciq", "sciq_test"),
        ("obqa", "obqa_test"),
        ("csqa", "csqa_validation"),
    ]
    tok = ouro.tokenizer
    pad_id = tok.pad_token_id

    def score_option_prior(options_list: list, prior_prefix: str, net=None):
        """Compute log P(opt | prior_prefix) for each option string."""
        p_ids = tok.encode(prior_prefix, add_special_tokens=False)
        seqs, spans = [], []
        for opt in options_list:
            opt_c = opt.strip()
            f_ids = tok.encode(f"{prior_prefix} {opt_c}", add_special_tokens=False)
            if len(f_ids) <= len(p_ids):
                c_ids = tok.encode(" " + opt_c, add_special_tokens=False) or [tok.eos_token_id]
                seq = p_ids + c_ids
            else:
                seq = f_ids
            seqs.append(seq)
            spans.append((len(p_ids), len(seq)))
        out_sums = []
        bs = 64
        for st in range(0, len(seqs), bs):
            sub_s = seqs[st:st + bs]
            sub_sp = spans[st:st + bs]
            mx = max(len(s) for s in sub_s)
            ids = torch.full((len(sub_s), mx), pad_id, dtype=torch.long, device=ouro.device)
            attn = torch.zeros((len(sub_s), mx), dtype=torch.long, device=ouro.device)
            tmask = torch.zeros((len(sub_s), mx), dtype=torch.bool, device=ouro.device)
            r_ix, p_ix, y_ix = [], [], []
            for b, (seq, (s0, s1)) in enumerate(zip(sub_s, sub_sp)):
                ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=ouro.device)
                attn[b, :len(seq)] = 1
                for p in range(s0, s1):
                    tmask[b, p - 1] = True
                    r_ix.append(b)
                    p_ix.append(p - 1)
                    y_ix.append(seq[p])
            r_t = torch.tensor(r_ix, dtype=torch.long, device=ouro.device)
            p_t = torch.tensor(p_ix, dtype=torch.long, device=ouro.device)
            y_t = torch.tensor(y_ix, dtype=torch.long, device=ouro.device)
            z = ouro.forward_logits(ids, attn, net=net, token_mask=tmask, depth=4, select_positions=(r_t, p_t))
            tlp = -F.cross_entropy(z, y_t, reduction="none")
            sums = tlp.new_zeros(len(sub_s)).index_add_(0, r_t, tlp)
            out_sums.extend(sums.cpu().tolist())
        return out_sums

    cal_res = {}
    for tname, cname in cal_tasks:
        items = load_dataset_cache(cname)
        flat_opts = [o for it in items for o in it["options"]]
        sizes = [len(it["options"]) for it in items]

        # Native Cloze raw_sum & raw_norm
        nat_norm_hits, nat_pmi_hits, nat_dcpmi_hits = [], [], []
        zl_norm_hits, zl_dcpmi_hits = [], []
        par_norm_hits, fix_norm_hits = [], []

        prior_uncond = score_option_prior(flat_opts, "Answer:", net=None)
        prior_dc = score_option_prior(flat_opts, "Question:\nAnswer:", net=None)
        prior_dc_zl = score_option_prior(flat_opts, "Question:\nAnswer:", net=best_zl)

        off = 0
        for st in range(0, len(items), 24):
            chunk = items[st:st + 24]
            _, rn_nat, rs_nat = cloze_logits_batch(ouro, chunk, net=None, depth=4)
            _, rn_zl, rs_zl = cloze_logits_batch(ouro, chunk, net=best_zl, depth=4)
            _, rn_par, _ = cloze_logits_batch(ouro, chunk, net=pareto_zl, depth=4)
            _, rn_fix, _ = cloze_logits_batch(ouro, chunk, net=fixw_zl, depth=4)
            for it, r_nn, r_ns, r_zn, r_zs, r_pn, r_fn in zip(chunk, rn_nat, rs_nat, rn_zl, rs_zl, rn_par, rn_fix):
                m = len(it["options"])
                pu = torch.tensor(prior_uncond[off:off + m], device=r_ns.device)
                pdc = torch.tensor(prior_dc[off:off + m], device=r_ns.device)
                pdc_z = torch.tensor(prior_dc_zl[off:off + m], device=r_zs.device)
                off += m
                g = it["gold"]
                nat_norm_hits.append(int(int(r_nn.argmax()) == g))
                nat_pmi_hits.append(int(int((r_ns - pu).argmax()) == g))
                nat_dcpmi_hits.append(int(int((r_ns - pdc).argmax()) == g))
                zl_norm_hits.append(int(int(r_zn.argmax()) == g))
                zl_dcpmi_hits.append(int(int((r_zs - pdc_z).argmax()) == g))
                par_norm_hits.append(int(int(r_pn.argmax()) == g))
                fix_norm_hits.append(int(int(r_fn.argmax()) == g))

        # Rotated MC (4x forward cost reference)
        rot_probs = score_mc_rotated(ouro, items, net=None, depth=4, batch_size=32)
        rot_hits = [int(int(np.argmax(p)) == it["gold"]) for p, it in zip(rot_probs, items)]

        cal_res[tname] = {
            "n": len(items),
            "Native_Cloze": float(np.mean(nat_norm_hits)),
            "PMI_Uncond": float(np.mean(nat_pmi_hits)),
            "DC_PMI": float(np.mean(nat_dcpmi_hits)),
            "Rotated_MC_4x": float(np.mean(rot_hits)),
            "Best_ZeroLabel_4096": float(np.mean(zl_norm_hits)),
            "Pareto_ZeroNLL_4096": float(np.mean(par_norm_hits)),
            "FixW_MeanMu_2048": float(np.mean(fix_norm_hits)),
            "Best_ZeroLabel_plus_DCPMI": float(np.mean(zl_dcpmi_hits)),
            "paired_ZL_vs_DCPMI": paired_mcnemar_bootstrap(nat_dcpmi_hits, zl_norm_hits),
        }
        r = cal_res[tname]
        print(
            f"  [CALIB {tname:13s}] Nat={r['Native_Cloze']*100:5.2f} PMI={r['PMI_Uncond']*100:5.2f} "
            f"DC-PMI={r['DC_PMI']*100:5.2f} RotMC={r['Rotated_MC_4x']*100:5.2f} | "
            f"BestZL={r['Best_ZeroLabel_4096']*100:5.2f} FixW={r['FixW_MeanMu_2048']*100:5.2f} ZL+DCPMI={r['Best_ZeroLabel_plus_DCPMI']*100:5.2f}",
            flush=True,
        )

    # Contextual Calibration (Zhao et al., 2021) on MMLU test (14,042)
    letter_ids = [tok.encode(" " + chr(65 + i), add_special_tokens=False)[-1] for i in range(4)]
    cf_probs = []
    for cf_q in ("N/A", "", "[MASK]"):
        p_txt = f"Question: {cf_q}\nA. N/A\nB. N/A\nC. N/A\nD. N/A\nAnswer:"
        seq = tok.encode(p_txt, add_special_tokens=False)
        ids = torch.tensor([seq], dtype=torch.long, device=ouro.device)
        attn = torch.ones_like(ids)
        z = ouro.forward_logits(ids, attn, net=None, depth=4, select_positions=(torch.tensor([0], device=ouro.device), torch.tensor([len(seq) - 1], device=ouro.device)))
        cf_probs.append(torch.softmax(z[0, letter_ids], dim=0).cpu().numpy())
    p_cf = np.mean(cf_probs, axis=0)
    w_cf = torch.tensor(1.0 / np.clip(p_cf, 1e-6, 1.0), dtype=torch.float32, device=ouro.device)

    mmlu_test = load_dataset_cache("mmlu_test")
    mmlu_nat_h, mmlu_cc_h = [], []
    for st in range(0, len(mmlu_test), 32):
        chunk = mmlu_test[st:st + 32]
        prompts = [
            f"Question: {it['question']}\nA. {it['options'][0]}\nB. {it['options'][1]}\nC. {it['options'][2]}\nD. {it['options'][3]}\nAnswer:"
            for it in chunk
        ]
        enc = [tok.encode(p, add_special_tokens=False)[-512:] for p in prompts]
        mx = max(len(x) for x in enc)
        ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=ouro.device)
        attn = torch.zeros((len(enc), mx), dtype=torch.long, device=ouro.device)
        r_ix = torch.arange(len(enc), device=ouro.device)
        p_ix = torch.tensor([len(s) - 1 for s in enc], device=ouro.device)
        for b, s in enumerate(enc):
            ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=ouro.device)
            attn[b, :len(s)] = 1
        z = ouro.forward_logits(ids, attn, net=None, depth=4, select_positions=(r_ix, p_ix))
        probs = torch.softmax(z[:, letter_ids], dim=-1)
        cc_probs = probs * w_cf.unsqueeze(0)
        for b, it in enumerate(chunk):
            mmlu_nat_h.append(int(int(probs[b].argmax()) == it["gold"]))
            mmlu_cc_h.append(int(int(cc_probs[b].argmax()) == it["gold"]))
    mmlu_cc_summary = {
        "n": len(mmlu_test),
        "p_cf": p_cf.tolist(),
        "Native_MMLU": float(np.mean(mmlu_nat_h)),
        "ContextualCalib_MMLU": float(np.mean(mmlu_cc_h)),
        "paired_CC_vs_Nat": paired_mcnemar_bootstrap(mmlu_nat_h, mmlu_cc_h),
    }
    print(f"  [MMLU ContextCalib] Native={mmlu_cc_summary['Native_MMLU']*100:.2f}% -> CC={mmlu_cc_summary['ContextualCalib_MMLU']*100:.2f}%", flush=True)

    # 2. 0-Shot vs 5-Shot ICL Additivity across ARC-C (1172), ARC-E (2376), SciQ (1000), OBQA (500), MMLU (14042)!
    print("\n  Running 0-Shot vs 5-Shot ICL Additivity Suite...", flush=True)
    # Build 5-shot prefixes strictly from validation/dev splits (zero test leakage!)
    def make_cloze_5shot_prefix(dev_items):
        parts = []
        for it in dev_items[:5]:
            parts.append(f"Question: {it['question']}\nAnswer: {it['options'][it['gold']].strip()}\n\n")
        return "".join(parts)

    cloze_5shot_specs = [
        ("arc_challenge", "arc_challenge_test", make_cloze_5shot_prefix(load_dataset_cache("arc_challenge_validation"))),
        ("arc_easy", "arc_easy_test", make_cloze_5shot_prefix(load_dataset_cache("arc_easy_validation"))),
        ("sciq", "sciq_test", make_cloze_5shot_prefix(load_dataset_cache("sciq_validation"))),
        ("obqa", "obqa_test", make_cloze_5shot_prefix(load_dataset_cache("arc_easy_validation")[5:10])),
    ]

    # Official MMLU 5-shot prefixes per subject from mmlu_dev (285 items = exactly 5 per subject!)
    mmlu_dev_by_subj = defaultdict(list)
    for it in load_dataset_cache("mmlu_dev"):
        mmlu_dev_by_subj[it["subject"]].append(it)

    def mmlu_5shot_prefix(item):
        demos = mmlu_dev_by_subj[item["subject"]][:5]
        subj_title = item["subject"].replace("_", " ")
        hdr = f"The following are multiple choice questions (with answers) about {subj_title}.\n\n"
        body = ""
        for d in demos:
            lines = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(d["options"]))
            body += f"Question: {d['question']}\n{lines}\nAnswer: {chr(65 + d['gold'])}\n\n"
        return hdr + body

    arms_icl = [
        ("Native", None),
        ("Best_ZeroLabel_4096", best_zl),
        ("Pareto_ZeroNLL_4096", pareto_zl),
        ("FixW_MeanMu_2048", fixw_zl),
    ]

    icl_res = {"0shot": {}, "5shot": {}, "paired_5shot_vs_native5shot": {}}
    hits_5shot = {a: {} for a, _ in arms_icl}
    for alias, net in arms_icl:
        icl_res["0shot"][alias] = {}
        icl_res["5shot"][alias] = {}
        for tname, cname, pref5 in cloze_5shot_specs:
            items = load_dataset_cache(cname)
            a0, _ = evaluate_cloze_task(ouro, items, net=net, depth=4, batch_size=24, prefix_extra="")
            a5, h5 = evaluate_cloze_task(ouro, items, net=net, depth=4, batch_size=16, prefix_extra=pref5)
            icl_res["0shot"][alias][tname] = a0
            icl_res["5shot"][alias][tname] = a5
            hits_5shot[alias][tname] = h5
        # Full MMLU 14,042 (0-shot and 5-shot!)
        m0, _ = evaluate_mc_items(ouro, mmlu_test, net=net, depth=4, batch_size=32, prefix_fn=None)
        m5, hm5 = evaluate_mc_items(ouro, mmlu_test, net=net, depth=4, batch_size=16, prefix_fn=mmlu_5shot_prefix)
        icl_res["0shot"][alias]["mmlu"] = m0
        icl_res["5shot"][alias]["mmlu"] = m5
        hits_5shot[alias]["mmlu"] = hm5

        tkeys = ["arc_challenge", "arc_easy", "sciq", "obqa", "mmlu"]
        icl_res["0shot"][alias]["macro5"] = float(np.mean([icl_res["0shot"][alias][k] for k in tkeys]))
        icl_res["5shot"][alias]["macro5"] = float(np.mean([icl_res["5shot"][alias][k] for k in tkeys]))
        print(
            f"  [ICL {alias:20s}] 0-shot Mac5={icl_res['0shot'][alias]['macro5']*100:5.2f}% (MMLU={m0*100:5.2f}%) | "
            f"5-shot Mac5={icl_res['5shot'][alias]['macro5']*100:5.2f}% (ARC-C={icl_res['5shot'][alias]['arc_challenge']*100:5.2f}%, MMLU={m5*100:5.2f}%)",
            flush=True,
        )

    for alias, _ in arms_icl[1:]:
        icl_res["paired_5shot_vs_native5shot"][alias] = {
            t: paired_mcnemar_bootstrap(hits_5shot["Native"][t], hits_5shot[alias][t])
            for t in hits_5shot["Native"]
        }

    res = {
        "calibration_baselines": cal_res,
        "mmlu_contextual_calibration": mmlu_cc_summary,
        "icl_0shot_vs_5shot": icl_res,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)
    return res


def main():
    t_all = time.perf_counter()
    ouro = OuroBackend("ByteDance/Ouro-1.4B", default_depth=4)
    arc_train = load_dataset_cache("arc_challenge_train")[:860]
    mc_cache = RESULTS_DIR / "CACHE_OURO14B_ARC_TRAIN_MC.json"
    if mc_cache.exists():
        arc_mc = json.loads(mc_cache.read_text(encoding="utf-8"))
    else:
        arc_mc = score_mc_rotated(ouro, arc_train, net=None, depth=4, batch_size=32)
        save_json(mc_cache, arc_mc)
    trust_seqs = build_trust_seqs(ouro.tokenizer, max_docs=128)

    run_part2a_fair_peft(ouro, arc_train, arc_mc, trust_seqs)
    run_part2b_calibration_and_5shot(ouro)
    print(f"\nALL_WAVE2_COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
