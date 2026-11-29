"""V6 Wave 1: Deep Mathematical Theory Proofs (Propositions 1-4) on 96GB Blackwell (weste).
Exp 1 (Prop 1): Downstream Nonlinear Jacobian Rank Expansion + Loop/Layer Logit-Lens KL Collapse
                (Ouro-1.4B Pre-Final-Loop vs Post-Norm + Qwen2.5-1.5B Layer Depth Sweep L07/L14/L21/L26/PostNorm).
Exp 2 (Prop 2): Anisotropic Mean-Axis Variance Reduction & 5-Seed Low-Data Scaling Curve
                (N in {16, 32, 64, 128, 256, 512, 860} x 5 seeds: FixW_MeanMu_2048 vs Full_Rank1_4096 vs LoRA_AllQV_197K).
Exp 3 (Prop 3): Exact WikiText-2 Empirical Fisher Subspace + Zero-Retraining Closed-Form Post-Hoc Orthogonal Projection
                u_perp_k = (I - V_k V_k^T) u_0 and Ridge Projection (I + gamma F)^{-1} u_0 on Best_ZeroLabel_4096!
Exp 4 (Prop 4): Per-Sample Regime-I/II/III Gradient Geometry & Conflict Interference on ARC-Challenge & MedMCQA
                (HumanGold vs HardPseudo gradient norms, oracle alignment cosines, and confidence-weighted SNR).
"""
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/icml_v6")
from v6_core import (
    RESULTS_DIR,
    WEIGHTS_DIR,
    CausalLMBackend,
    LoRAAdapter,
    OuroBackend,
    UniversalRank1,
    build_trust_seqs,
    cloze_logits_batch,
    evaluate_fast_dev4,
    evaluate_official7,
    evaluate_wikitext_fidelity,
    load_dataset_cache,
    load_sealed_rank1,
    measure_sigma_h,
    paired_mcnemar_bootstrap,
    save_json,
    score_mc_rotated,
    train_module,
)


def svd_rank_metrics(M: torch.Tensor):
    """Exact SVD spectrum, effective rank (Roy & Vetterli 2007), stable rank, and energy dims for [N, d]."""
    X = M.double()
    s = torch.linalg.svdvals(X)
    s2 = (s ** 2).clamp_min(0.0)
    tot = float(s2.sum().clamp_min(1e-18))
    p = s2 / tot
    ent = float(-(p[p > 1e-18] * p[p > 1e-18].log()).sum())
    eff_rank = math.exp(ent)
    stable_rank = float(tot / float(s2[0].clamp_min(1e-18)))
    cum = torch.cumsum(p, dim=0)
    r90 = int((cum < 0.90).sum().item()) + 1
    r95 = int((cum < 0.95).sum().item()) + 1
    r99 = int((cum < 0.99).sum().item()) + 1
    return {
        "n_samples": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "frobenius_norm": float(X.norm()),
        "top1_energy": float(p[0]),
        "top4_energy": float(p[:4].sum()),
        "top16_energy": float(p[:16].sum()),
        "top64_energy": float(p[:64].sum()),
        "effective_rank": eff_rank,
        "stable_rank": stable_rank,
        "rank_90pct": r90,
        "rank_95pct": r95,
        "rank_99pct": r99,
        "top16_singular_values": [float(v) for v in s[:16]],
    }


# ---------------------------------------------------------------------------
# EXP 1 (Prop 1): Nonlinear Jacobian Rank Expansion + Logit-Lens KL Collapse
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_exp1_jacobian_and_logit_lens(ouro: OuroBackend):
    out_path = RESULTS_DIR / "W1_EXP1_JACOBIAN_LOGITLENS.json"
    if out_path.exists():
        print("[SKIP] W1_EXP1 already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ EXP 1 (PROP 1): JACOBIAN RANK EXPANSION & LOGIT-LENS ================", flush=True)
    t0 = time.perf_counter()
    best_net = load_sealed_rank1(WEIGHTS_DIR / "Best_ZeroLabel_4096.pt", device=ouro.device)
    arc_items = load_dataset_cache("arc_challenge_test")[:256]
    tok = ouro.tokenizer
    pad_id = tok.pad_token_id

    # 1A. Collect N=256 Answer-position input & output perturbations on Ouro-1.4B
    def collect_ouro_perturbations(hook_site: str):
        dh_in_list, dh_out_list, dz_list = [], [], []
        bs = 16
        for st in range(0, len(arc_items), bs):
            chunk = arc_items[st:st + bs]
            prompts = [f"Question: {it['question']}\nAnswer:" for it in chunk]
            enc = [tok.encode(p, add_special_tokens=False)[-384:] for p in prompts]
            mx = max(len(x) for x in enc)
            ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=ouro.device)
            attn = torch.zeros((len(enc), mx), dtype=torch.long, device=ouro.device)
            pos = []
            for b, seq in enumerate(enc):
                ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=ouro.device)
                attn[b, :len(seq)] = 1
                pos.append(len(seq) - 1)
            r_ix = torch.arange(len(enc), device=ouro.device)
            p_ix = torch.tensor(pos, device=ouro.device)

            h_bnd = ouro.capture_boundary(ids, attn, depth=4, hook_site=hook_site)
            h_bnd_pos = h_bnd[r_ix, p_ix].float()
            dh_in = best_net.delta(h_bnd_pos)  # [bs, d]

            h_nat_all = ouro.capture_all_loop_hidden(ids, attn, depth=4, net=None)
            h_nat_final = h_nat_all[-1][r_ix, p_ix].float()

            if hook_site == "post_norm":
                h_ctl_final = h_nat_final + dh_in
            else:
                h_ctl_all = ouro.capture_all_loop_hidden(ids, attn, depth=4, net=best_net, hook_site=hook_site)
                h_ctl_final = h_ctl_all[-1][r_ix, p_ix].float()

            dh_out = h_ctl_final - h_nat_final
            # Project onto top-512 vocab subspace (or exact lm_head diff on first 512 common tokens)
            z_nat = ouro.model.lm_head(h_nat_final.to(torch.bfloat16)).float()
            z_ctl = ouro.model.lm_head(h_ctl_final.to(torch.bfloat16)).float()
            dz = (z_ctl - z_nat)[:, :1024]

            dh_in_list.append(dh_in.cpu())
            dh_out_list.append(dh_out.cpu())
            dz_list.append(dz.cpu())

        H_in = torch.cat(dh_in_list, dim=0)
        H_out = torch.cat(dh_out_list, dim=0)
        dZ = torch.cat(dz_list, dim=0)
        # Also compute Jacobian amplification factor ||dh_out|| / ||dh_in||
        amp = (H_out.norm(dim=-1) / H_in.norm(dim=-1).clamp_min(1e-9))
        return {
            "delta_h_in": svd_rank_metrics(H_in),
            "delta_h_out": svd_rank_metrics(H_out),
            "delta_h_out_centered": svd_rank_metrics(H_out - H_out.mean(dim=0, keepdim=True)),
            "delta_z_1024": svd_rank_metrics(dZ),
            "amplification_mean": float(amp.mean()),
            "amplification_std": float(amp.std()),
            "cos_in_out_mean": float(F.cosine_similarity(H_in, H_out, dim=-1).mean()),
        }

    ouro_preloop = collect_ouro_perturbations("pre_final_loop")
    ouro_postnorm = collect_ouro_perturbations("post_norm")
    print(
        f"  Ouro Pre-Final-Loop: in_eff_rank={ouro_preloop['delta_h_in']['effective_rank']:.2f} -> "
        f"out_eff_rank={ouro_preloop['delta_h_out']['effective_rank']:.2f} (cent={ouro_preloop['delta_h_out_centered']['effective_rank']:.2f}, "
        f"r95={ouro_preloop['delta_h_out']['rank_95pct']}, amp={ouro_preloop['amplification_mean']:.2f}x)",
        flush=True,
    )
    print(
        f"  Ouro Post-Norm     : in_eff_rank={ouro_postnorm['delta_h_in']['effective_rank']:.2f} -> "
        f"out_eff_rank={ouro_postnorm['delta_h_out']['effective_rank']:.2f} (r95={ouro_postnorm['delta_h_out']['rank_95pct']})",
        flush=True,
    )

    # 1B. Loop-wise Logit-Lens KL(q_final^MC || p_k^Cloze) on ARC-Challenge test (N=300)
    ll_items = load_dataset_cache("arc_challenge_test")[:300]
    q_mc_final = score_mc_rotated(ouro, ll_items, net=None, depth=4, batch_size=32)
    letter_ids = [tok.encode(" " + chr(65 + i), add_special_tokens=False)[-1] for i in range(5)]

    def logit_lens_loops(net=None):
        mc_hits_k = {k: 0 for k in range(1, 5)}
        clz_hits_k = {k: 0 for k in range(1, 5)}
        kl_k = {k: [] for k in range(1, 5)}
        bs = 12
        # MC per loop
        for st in range(0, len(ll_items), bs):
            chunk = ll_items[st:st + bs]
            prompts = [
                f"Question: {it['question']}\n" + "\n".join(f"{chr(65+j)}. {o}" for j, o in enumerate(it["options"])) + "\nAnswer:"
                for it in chunk
            ]
            enc = [tok.encode(p, add_special_tokens=False)[-512:] for p in prompts]
            mx = max(len(x) for x in enc)
            ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=ouro.device)
            attn = torch.zeros((len(enc), mx), dtype=torch.long, device=ouro.device)
            pos = []
            for b, seq in enumerate(enc):
                ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=ouro.device)
                attn[b, :len(seq)] = 1
                pos.append(len(seq) - 1)
            r_ix = torch.arange(len(enc), device=ouro.device)
            p_ix = torch.tensor(pos, device=ouro.device)
            h_loops = ouro.capture_all_loop_hidden(ids, attn, depth=4, net=net)
            for k in range(1, 5):
                zk = ouro.model.lm_head(h_loops[k - 1][r_ix, p_ix]).float()
                for b, it in enumerate(chunk):
                    m = len(it["options"])
                    if int(zk[b, letter_ids[:m]].argmax()) == it["gold"]:
                        mc_hits_k[k] += 1

        # Cloze per loop
        for st in range(0, len(ll_items), 8):
            chunk = ll_items[st:st + 8]
            all_seqs, all_spans, all_chars, sizes = [], [], [], []
            for it in chunk:
                pref_str = f"Question: {it['question']}\nAnswer:"
                p_ids = tok.encode(pref_str, add_special_tokens=False)[-384:]
                for opt in it["options"]:
                    opt_c = opt.strip()
                    f_ids = tok.encode(f"{pref_str} {opt_c}", add_special_tokens=False)
                    if len(f_ids) <= len(p_ids) or len(f_ids) > 512:
                        c_ids = tok.encode(" " + opt_c, add_special_tokens=False)[:96] or [tok.eos_token_id]
                        seq = p_ids + c_ids
                    else:
                        seq = f_ids
                    all_seqs.append(seq)
                    all_spans.append((len(p_ids), len(seq)))
                    all_chars.append(max(len(opt_c), 1))
                sizes.append(len(it["options"]))
            B = len(all_seqs)
            mx = max(len(s) for s in all_seqs)
            ids = torch.full((B, mx), pad_id, dtype=torch.long, device=ouro.device)
            attn = torch.zeros((B, mx), dtype=torch.long, device=ouro.device)
            rows_ix, pos_ix, targets = [], [], []
            for b, (seq, (s0, s1)) in enumerate(zip(all_seqs, all_spans)):
                ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=ouro.device)
                attn[b, :len(seq)] = 1
                for p in range(s0, s1):
                    rows_ix.append(b)
                    pos_ix.append(p - 1)
                    targets.append(seq[p])
            r_t = torch.tensor(rows_ix, dtype=torch.long, device=ouro.device)
            p_t = torch.tensor(pos_ix, dtype=torch.long, device=ouro.device)
            y_t = torch.tensor(targets, dtype=torch.long, device=ouro.device)
            h_loops = ouro.capture_all_loop_hidden(ids, attn, depth=4, net=net)
            for k in range(1, 5):
                zk = ouro.model.lm_head(h_loops[k - 1][r_t, p_t]).float()
                tlp = -F.cross_entropy(zk, y_t, reduction="none")
                sums = tlp.new_zeros(B).index_add_(0, r_t, tlp)
                chars_t = sums.new_tensor(all_chars)
                raw_norm = (sums / chars_t).split(sizes)
                scaled = (16.0 * sums / chars_t).split(sizes)
                for idx_c, (it, rn, sc) in enumerate(zip(chunk, raw_norm, scaled)):
                    qi = st + idx_c
                    if int(rn.argmax()) == it["gold"]:
                        clz_hits_k[k] += 1
                    pk = torch.softmax(sc.float(), dim=0).cpu().tolist()
                    qm = q_mc_final[qi]
                    kl = sum(q * math.log(max(q, 1e-9) / max(p, 1e-9)) for q, p in zip(qm, pk))
                    kl_k[k].append(kl)

        return {
            f"loop_{k}": {
                "mc_acc": mc_hits_k[k] / len(ll_items),
                "cloze_acc": clz_hits_k[k] / len(ll_items),
                "mc_minus_cloze_pp": (mc_hits_k[k] - clz_hits_k[k]) / len(ll_items) * 100.0,
                "mean_kl_qmc_to_clz": float(np.mean(kl_k[k])),
            }
            for k in range(1, 5)
        }

    ll_native = logit_lens_loops(net=None)
    ll_best = logit_lens_loops(net=best_net)
    print("  Logit-Lens Native:", {k: (round(v["mc_acc"]*100, 1), round(v["cloze_acc"]*100, 1), round(v["mean_kl_qmc_to_clz"], 3)) for k, v in ll_native.items()}, flush=True)
    print("  Logit-Lens BestZL:", {k: (round(v["mc_acc"]*100, 1), round(v["cloze_acc"]*100, 1), round(v["mean_kl_qmc_to_clz"], 3)) for k, v in ll_best.items()}, flush=True)

    # 1C. Qwen2.5-1.5B Depth-Dependent Nonlinear Jacobian Rank Expansion (L07, L14, L21, L26, PostNorm)
    print("  Loading Qwen2.5-1.5B briefly for Prop 1 depth-dependent Jacobian rank sweep...", flush=True)
    qwen = CausalLMBackend("Qwen/Qwen2.5-1.5B", default_site="layer_14")
    q_tok = qwen.tokenizer
    q_pad = q_tok.pad_token_id
    qwen_depth_rank = {}
    for site in ("layer_07", "layer_14", "layer_21", "layer_26", "post_norm"):
        # Compute boundary mu/||mu|| and create deterministic rank-1 perturbation of amplitude 0.25*rms(h)
        st_h = measure_sigma_h(qwen, max_docs=32, hook_site=site, batch_size=8)
        w_vec = st_h["mu"] / st_h["mu"].norm().clamp_min(1e-12)
        g = torch.Generator().manual_seed(26112801)
        u_dir = torch.randn(qwen.d, generator=g)
        u_dir = u_dir / u_dir.norm()
        probe_net = UniversalRank1(qwen.d, bound=0.45, fixed_w=w_vec).to(qwen.device)
        with torch.no_grad():
            probe_net.u.copy_(0.35 * u_dir.to(qwen.device))

        hin_l, hout_l = [], []
        for st_i in range(0, len(arc_items), 16):
            chunk = arc_items[st_i:st_i + 16]
            prompts = [f"Question: {it['question']}\nAnswer:" for it in chunk]
            enc = [q_tok.encode(p, add_special_tokens=False)[-384:] for p in prompts]
            mx = max(len(x) for x in enc)
            ids = torch.full((len(enc), mx), q_pad, dtype=torch.long, device=qwen.device)
            attn = torch.zeros((len(enc), mx), dtype=torch.long, device=qwen.device)
            pos = []
            for b, seq in enumerate(enc):
                ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=qwen.device)
                attn[b, :len(seq)] = 1
                pos.append(len(seq) - 1)
            r_ix = torch.arange(len(enc), device=qwen.device)
            p_ix = torch.tensor(pos, device=qwen.device)

            hb = qwen.capture_boundary(ids, attn, hook_site=site)[r_ix, p_ix].float()
            dh_in = probe_net.delta(hb)
            h_nat = qwen.capture_boundary(ids, attn, hook_site="post_norm")[r_ix, p_ix].float()
            if site == "post_norm":
                h_ctl = h_nat + dh_in
            else:
                captured = {}
                hd = qwen.model.lm_head.register_forward_pre_hook(lambda _, args: captured.__setitem__("h", args[0].detach()))
                try:
                    with qwen.attach_controller(net=probe_net, hook_site=site):
                        qwen.model(input_ids=ids, attention_mask=attn, use_cache=False)
                finally:
                    hd.remove()
                h_ctl = captured["h"][r_ix, p_ix].float()
            hin_l.append(dh_in.cpu())
            hout_l.append((h_ctl - h_nat).cpu())

        Hin = torch.cat(hin_l, dim=0)
        Hout = torch.cat(hout_l, dim=0)
        rem_layers = 0 if site == "post_norm" else (28 - int(site.split("_")[1]))
        qwen_depth_rank[site] = {
            "remaining_layers": rem_layers,
            "sigma_mu_energy_frac": st_h["mu_energy_frac"],
            "sigma_stable_rank_uncent": st_h["stable_rank_uncent"],
            "delta_h_in": svd_rank_metrics(Hin),
            "delta_h_out": svd_rank_metrics(Hout),
            "delta_h_out_centered": svd_rank_metrics(Hout - Hout.mean(dim=0, keepdim=True)),
            "amplification_mean": float((Hout.norm(dim=-1) / Hin.norm(dim=-1).clamp_min(1e-9)).mean()),
        }
        print(
            f"  Qwen {site:9s} (rem={rem_layers:2d}L): in_eff={qwen_depth_rank[site]['delta_h_in']['effective_rank']:.2f} -> "
            f"out_eff={qwen_depth_rank[site]['delta_h_out']['effective_rank']:.2f} (cent={qwen_depth_rank[site]['delta_h_out_centered']['effective_rank']:.2f}, "
            f"r95={qwen_depth_rank[site]['delta_h_out']['rank_95pct']})",
            flush=True,
        )
    qwen.cleanup()

    res = {
        "ouro_1p4b": {
            "pre_final_loop": ouro_preloop,
            "post_norm": ouro_postnorm,
            "logit_lens_native": ll_native,
            "logit_lens_best_zerolabel": ll_best,
        },
        "qwen25_1p5b_depth_rank_expansion": qwen_depth_rank,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)
    return res


# ---------------------------------------------------------------------------
# EXP 2 (Prop 2): 5-Seed Low-Data Scaling Curve (FixW vs FullRank1 vs LoRA)
# ---------------------------------------------------------------------------
def run_exp2_sample_efficiency(ouro: OuroBackend, arc_train: list, mc_probs: list, mu_unit: torch.Tensor):
    out_path = RESULTS_DIR / "W1_EXP2_SAMPLE_EFFICIENCY_5SEED.json"
    if out_path.exists():
        print("[SKIP] W1_EXP2 already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ EXP 2 (PROP 2): 5-SEED LOW-DATA SCALING CURVE ================", flush=True)
    t0 = time.perf_counter()
    nat_dev = evaluate_fast_dev4(ouro, net=None, depth=4, fast_cap=300)
    nat_cache = {}
    nat_wiki = evaluate_wikitext_fidelity(ouro, net=None, depth=4, max_docs=32, batch_size=16, nat_cache=nat_cache)

    # All 24 Q/V target specs for LoRA_AllQV
    qv_specs = []
    for i, layer in enumerate(ouro.model.model.layers):
        for proj_name in ("q_proj", "v_proj"):
            mod = getattr(layer.self_attn, proj_name)
            qv_specs.append((f"model.layers.{i}.self_attn.{proj_name}", mod.in_features, mod.out_features))

    ns = [16, 32, 64, 128, 256, 512, 860]
    seeds = [26112801, 26112802, 26112803, 26112804, 26112805]
    results = {"native_dev4": nat_dev, "native_wiki": nat_wiki, "ns": ns, "seeds": seeds, "curves": {}}

    for method in ("FixW_MeanMu_2048", "Full_Rank1_4096", "LoRA_AllQV_197K"):
        results["curves"][method] = {}
        for N in ns:
            steps_n = min(360, max(48, N))  # prevents 90-epoch memorization at N=16 while matching 360 steps at N>=512
            seed_runs = []
            u_vecs_seed = []
            for s in seeds:
                rng = random.Random(f"sub/{N}/{s}")
                idxs = list(range(len(arc_train)))
                rng.shuffle(idxs)
                sel = idxs[:N]
                sub_items = [arc_train[i] for i in sel]
                sub_mc = [mc_probs[i] for i in sel]

                if method == "FixW_MeanMu_2048":
                    mod = UniversalRank1(ouro.d, bound=0.45, fixed_w=mu_unit)
                    is_ad, lr = False, 1e-3
                elif method == "Full_Rank1_4096":
                    mod = UniversalRank1(ouro.d, bound=0.45, fixed_w=None)
                    is_ad, lr = False, 1e-3
                else:
                    mod = LoRAAdapter(qv_specs, rank=2, lora_alpha=2.0)
                    is_ad, lr = True, 3e-4

                mod, tr = train_module(
                    ouro, sub_items, mod, is_adapter=is_ad, objective="hard_pseudo",
                    mc_probs=sub_mc, train_depths=[3, 4], steps=steps_n, batch_size=4,
                    lr=lr, wd=0.03, seed=s, tag=f"{method}_N{N}",
                )
                if not is_ad:
                    u_s, w_s = mod.get_u_w()
                    # Effective calibrated write vector aligned to boundary mean mu_unit: u_eff = (w^T mu_unit) * u
                    u_vecs_seed.append((float(w_s @ mu_unit) * u_s).clone())
                ev = evaluate_fast_dev4(ouro, net=None if is_ad else mod, adapter=mod if is_ad else None, depth=4, fast_cap=300)
                wk = evaluate_wikitext_fidelity(ouro, net=None if is_ad else mod, adapter=mod if is_ad else None, depth=4, max_docs=32, batch_size=16, nat_cache=nat_cache)
                seed_runs.append({
                    "seed": s, "steps": steps_n,
                    "macro4": ev["macro4"], "cloze3": ev["cloze3"], "mmlu_val": ev["mmlu_val"],
                    "delta_macro4_pp": (ev["macro4"] - nat_dev["macro4"]) * 100.0,
                    "delta_cloze3_pp": (ev["cloze3"] - nat_dev["cloze3"]) * 100.0,
                    "delta_mmlu_pp": (ev["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
                    "delta_nll": wk["delta_nll"],
                })
                del mod
                torch.cuda.empty_cache()

            dm4 = [r["delta_macro4_pp"] for r in seed_runs]
            dc3 = [r["delta_cloze3_pp"] for r in seed_runs]
            dmm = [r["delta_mmlu_pp"] for r in seed_runs]
            dn = [r["delta_nll"] for r in seed_runs]
            pair_cos = None
            op_var = None
            if len(u_vecs_seed) >= 2:
                U = torch.stack(u_vecs_seed, dim=0)
                op_var = float(((U - U.mean(0, keepdim=True)).square().sum(-1)).mean())
                cs = [float(F.cosine_similarity(U[i], U[j], dim=0)) for i in range(len(U)) for j in range(i + 1, len(U))]
                pair_cos = float(np.mean(cs))
            summary = {
                "n_train": N, "steps": steps_n,
                "delta_macro4_mean": float(np.mean(dm4)), "delta_macro4_std": float(np.std(dm4, ddof=1)),
                "delta_cloze3_mean": float(np.mean(dc3)), "delta_cloze3_std": float(np.std(dc3, ddof=1)),
                "delta_mmlu_mean": float(np.mean(dmm)), "delta_mmlu_std": float(np.std(dmm, ddof=1)),
                "delta_nll_mean": float(np.mean(dn)), "delta_nll_std": float(np.std(dn, ddof=1)),
                "cross_seed_mean_cos": pair_cos, "cross_seed_op_var": op_var,
                "runs": seed_runs,
            }
            results["curves"][method][str(N)] = summary
            print(
                f"  [{method:17s} N={N:3d} st={steps_n:3d}] dMac4={summary['delta_macro4_mean']:+.2f}+/-{summary['delta_macro4_std']:.2f} "
                f"dClz3={summary['delta_cloze3_mean']:+.2f} dMMLU={summary['delta_mmlu_mean']:+.2f} dNLL={summary['delta_nll_mean']:+.4f}"
                + (f" cos={pair_cos:.3f} var={op_var:.3f}" if pair_cos is not None else ""),
                flush=True,
            )

    results["seconds"] = time.perf_counter() - t0
    save_json(out_path, results)
    print(f"[SAVED] {out_path} in {results['seconds']:.1f}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# EXP 3 (Prop 3): Exact WikiText Empirical Fisher + Zero-Retraining Projection!
# ---------------------------------------------------------------------------
def run_exp3_orthogonal_fisher_subspace(ouro: OuroBackend):
    out_path = RESULTS_DIR / "W1_EXP3_ORTHOGONAL_FISHER_SUBSPACE.json"
    if out_path.exists():
        print("[SKIP] W1_EXP3 already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ EXP 3 (PROP 3): ORTHOGONAL WIKITEXT FISHER SUBSPACE ================", flush=True)
    t0 = time.perf_counter()
    best_net = load_sealed_rank1(WEIGHTS_DIR / "Best_ZeroLabel_4096.pt", device=ouro.device)
    pareto_net = load_sealed_rank1(WEIGHTS_DIR / "Pareto_ZeroNLL_4096.pt", device=ouro.device)
    fixw_net = load_sealed_rank1(WEIGHTS_DIR / "FixW_MeanMu_2048.pt", device=ouro.device)

    u0, w0 = best_net.get_u_w()
    up, wp = pareto_net.get_u_w()
    uf, wf = fixw_net.get_u_w()

    # Build M=384 64-token WikiText-fit segments to estimate exact 2048x2048 Empirical Fisher F_wiki wrt u!
    docs = load_dataset_cache("wikitext_fit")[:256]
    tok = ouro.tokenizer
    pad_id = tok.pad_token_id
    chunks = []
    for d_txt in docs:
        ids_d = tok.encode(d_txt, add_special_tokens=False)
        for off in range(0, min(len(ids_d) - 48, 192), 64):
            chunks.append(ids_d[off:off + 64])
            if len(chunks) >= 384:
                break
        if len(chunks) >= 384:
            break
    print(f"  Computing exact WikiText NLL Fisher gradients over M={len(chunks)} chunks (at u=0 AND midpoint u=0.5*u0)...", flush=True)

    # Probe module with w = w0 (normalized identically to Best_ZeroLabel)
    w0_norm = w0.norm()
    probe = UniversalRank1(ouro.d, bound=0.45, fixed_w=w0).to(ouro.device)
    # Note: Best_ZeroLabel applies u0 * (w0^T h) = (w0_norm * u0) * (w0_unit^T h)
    u0_eff = (u0 * w0_norm).to(ouro.device)

    grads_zero = []
    grads_mid = []
    for alpha_pt, store in [(0.0, grads_zero), (0.5, grads_mid)]:
        for seq in chunks:
            with torch.no_grad():
                probe.u.copy_(alpha_pt * u0_eff)
            probe.u.grad = None
            ids = torch.tensor([seq], dtype=torch.long, device=ouro.device)
            attn = torch.ones_like(ids)
            r_v = torch.zeros(len(seq) - 1, dtype=torch.long, device=ouro.device)
            p_v = torch.arange(len(seq) - 1, dtype=torch.long, device=ouro.device)
            y_v = ids[0, 1:]
            with torch.enable_grad():
                z = ouro.forward_logits(ids, attn, net=probe, depth=4, select_positions=(r_v, p_v))
                loss = F.cross_entropy(z, y_v)
                loss.backward()
            store.append(probe.u.grad.detach().float().cpu())

    G0 = torch.stack(grads_zero, dim=0).double()   # [M, 2048]
    Gm = torch.stack(grads_mid, dim=0).double()    # [M, 2048]
    # Also compute exact path-averaged Fisher (captures both 1st-order NLL drift g_bar and 2nd-order Fisher curvature!)
    F0 = (G0.T @ G0) / len(chunks)
    F_path = 0.5 * ((G0.T @ G0) + (Gm.T @ Gm)) / len(chunks)
    g0_mean = G0.mean(dim=0)
    gm_mean = Gm.mean(dim=0)

    eigvals, V = torch.linalg.eigh((F_path + F_path.T) * 0.5)
    eigvals = eigvals.clamp_min(0.0).flip(0)
    V = V.flip(1)  # columns are descending eigenvectors [2048, 2048]
    tr_F = float(eigvals.sum().clamp_min(1e-18))

    # Align u0, up, uf into unit-w coordinates for spectral comparison
    u0_d = (u0 * w0.norm()).double()
    up_d = (up * wp.norm()).double()
    uf_d = (uf * wf.norm()).double()

    def fisher_profile(vec: torch.Tensor):
        vn = vec.norm().clamp_min(1e-12)
        vu = vec / vn
        rq = float(vu @ (F_path @ vu))
        proj = V.T @ vu
        e_cum = torch.cumsum(proj ** 2, dim=0)
        return {
            "norm": float(vn),
            "rayleigh_F": rq,
            "abs_cos_g0_mean": float(abs(vu @ (g0_mean / g0_mean.norm().clamp_min(1e-12)))),
            "abs_cos_gm_mean": float(abs(vu @ (gm_mean / gm_mean.norm().clamp_min(1e-12)))),
            "energy_in_top1": float(e_cum[0]),
            "energy_in_top4": float(e_cum[3]),
            "energy_in_top16": float(e_cum[15]),
            "energy_in_top64": float(e_cum[63]),
            "energy_in_top128": float(e_cum[127]),
            "energy_in_top256": float(e_cum[255]),
        }

    prof_best = fisher_profile(u0_d)
    prof_pareto = fisher_profile(up_d)
    prof_fixw = fisher_profile(uf_d)
    print(
        f"  Fisher Rayleigh (u^T F u / ||u||^2): Best_ZeroLabel={prof_best['rayleigh_F']:.4e} vs "
        f"Pareto_ZeroNLL={prof_pareto['rayleigh_F']:.4e} (ratio={prof_best['rayleigh_F']/max(prof_pareto['rayleigh_F'],1e-12):.2f}x!)",
        flush=True,
    )
    print(
        f"  Top-16 Fisher Energy: Best={prof_best['energy_in_top16']*100:.1f}% vs Pareto={prof_pareto['energy_in_top16']*100:.1f}% | "
        f"Top-64: Best={prof_best['energy_in_top64']*100:.1f}% vs Pareto={prof_pareto['energy_in_top64']*100:.1f}%",
        flush=True,
    )
    print(
        f"  Cos(Best, Pareto) full={float(F.cosine_similarity(u0_d, up_d, dim=0)):.3f} | "
        f"in top-64={float(F.cosine_similarity(V[:,:64].T@u0_d, V[:,:64].T@up_d, dim=0)):.3f} | "
        f"in orth-64={float(F.cosine_similarity(u0_d - V[:,:64]@(V[:,:64].T@u0_d), up_d - V[:,:64]@(V[:,:64].T@up_d), dim=0)):.3f}",
        flush=True,
    )

    # Zero-Retraining Closed-Form Post-Hoc Orthogonal Projection Sweep: u_perp_k = (I - V_k V_k^T) u_0
    nat_dev = evaluate_fast_dev4(ouro, net=None, depth=4)
    nat_cache = {}
    nat_wiki = evaluate_wikitext_fidelity(ouro, net=None, depth=4, nat_cache=nat_cache)

    # Also evaluate Pareto_ZeroNLL_4096 on the EXACT SAME dev4 + wikitext_audit split for apples-to-apples comparison!
    ev_par = evaluate_fast_dev4(ouro, net=pareto_net, depth=4)
    wk_par = evaluate_wikitext_fidelity(ouro, net=pareto_net, depth=4, nat_cache=nat_cache)
    pareto_ref = {
        "macro4": ev_par["macro4"], "cloze3": ev_par["cloze3"], "mmlu_val": ev_par["mmlu_val"],
        "delta_macro4_pp": (ev_par["macro4"] - nat_dev["macro4"]) * 100.0,
        "delta_cloze3_pp": (ev_par["cloze3"] - nat_dev["cloze3"]) * 100.0,
        "delta_mmlu_pp": (ev_par["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
        "delta_nll": wk_par["delta_nll"], "kl_nat_to_ctrl": wk_par["kl_nat_to_ctrl"],
    }
    print(
        f"  [Online Pareto Ref ] dMac4={pareto_ref['delta_macro4_pp']:+.2f} dClz3={pareto_ref['delta_cloze3_pp']:+.2f} "
        f"dMMLU={pareto_ref['delta_mmlu_pp']:+.2f} | dNLL={pareto_ref['delta_nll']:+.4f} KL={pareto_ref['kl_nat_to_ctrl']:.4f}",
        flush=True,
    )

    proj_sweep = []
    best_proj_rec = None
    best_proj_u = None
    k4_u, k4_rec = None, None
    for k in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 384):
        if k == 0:
            u_k = u0_d.clone()
        else:
            Vk = V[:, :k]
            u_k = u0_d - Vk @ (Vk.T @ u0_d)
        net_k = UniversalRank1(ouro.d, bound=0.45, fixed_w=w0).to(ouro.device)
        with torch.no_grad():
            net_k.u.copy_(u_k.float().to(ouro.device))
        ev_k = evaluate_fast_dev4(ouro, net=net_k, depth=4)
        wk_k = evaluate_wikitext_fidelity(ouro, net=net_k, depth=4, nat_cache=nat_cache)
        rec = {
            "mode": "orth_proj", "k_removed": k,
            "norm_retained_frac": float(u_k.norm() / u0_d.norm()),
            "macro4": ev_k["macro4"], "cloze3": ev_k["cloze3"], "mmlu_val": ev_k["mmlu_val"],
            "delta_macro4_pp": (ev_k["macro4"] - nat_dev["macro4"]) * 100.0,
            "delta_cloze3_pp": (ev_k["cloze3"] - nat_dev["cloze3"]) * 100.0,
            "delta_mmlu_pp": (ev_k["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
            "delta_nll": wk_k["delta_nll"], "kl_nat_to_ctrl": wk_k["kl_nat_to_ctrl"],
        }
        proj_sweep.append(rec)
        print(
            f"  [PostHoc Orth k={k:3d}] ||u_k||/||u0||={rec['norm_retained_frac']:.3f} | "
            f"dMac4={rec['delta_macro4_pp']:+.2f} dClz3={rec['delta_cloze3_pp']:+.2f} dMMLU={rec['delta_mmlu_pp']:+.2f} | "
            f"dNLL={rec['delta_nll']:+.4f} KL={rec['kl_nat_to_ctrl']:.4f}",
            flush=True,
        )
        if k == 4:
            k4_u, k4_rec = u_k.clone(), rec
        if k > 0 and rec["delta_nll"] <= 0.04:
            if best_proj_rec is None or rec["delta_macro4_pp"] > best_proj_rec["delta_macro4_pp"]:
                best_proj_rec = rec
                best_proj_u = u_k.clone()

    # Also test closed-form Fisher Ridge Shrinkage: u_gamma = (I + gamma * F_norm)^{-1} u_0
    ridge_sweep = []
    for gamma in (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0):
        inv_eig = 1.0 / (1.0 + gamma * (eigvals / eigvals[0].clamp_min(1e-12)))
        u_g = V @ (inv_eig * (V.T @ u0_d))
        net_g = UniversalRank1(ouro.d, bound=0.45, fixed_w=w0).to(ouro.device)
        with torch.no_grad():
            net_g.u.copy_(u_g.float().to(ouro.device))
        ev_g = evaluate_fast_dev4(ouro, net=net_g, depth=4)
        wk_g = evaluate_wikitext_fidelity(ouro, net=net_g, depth=4, nat_cache=nat_cache)
        rec_g = {
            "mode": "fisher_ridge", "gamma": gamma,
            "norm_retained_frac": float(u_g.norm() / u0_d.norm()),
            "macro4": ev_g["macro4"], "cloze3": ev_g["cloze3"], "mmlu_val": ev_g["mmlu_val"],
            "delta_macro4_pp": (ev_g["macro4"] - nat_dev["macro4"]) * 100.0,
            "delta_cloze3_pp": (ev_g["cloze3"] - nat_dev["cloze3"]) * 100.0,
            "delta_mmlu_pp": (ev_g["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
            "delta_nll": wk_g["delta_nll"], "kl_nat_to_ctrl": wk_g["kl_nat_to_ctrl"],
        }
        ridge_sweep.append(rec_g)
        print(
            f"  [PostHoc Ridge g={gamma:6.1f}] ||u_g||/||u0||={rec_g['norm_retained_frac']:.3f} | "
            f"dMac4={rec_g['delta_macro4_pp']:+.2f} dClz3={rec_g['delta_cloze3_pp']:+.2f} dMMLU={rec_g['delta_mmlu_pp']:+.2f} | "
            f"dNLL={rec_g['delta_nll']:+.4f} KL={rec_g['kl_nat_to_ctrl']:.4f}",
            flush=True,
        )
        if rec_g["delta_nll"] <= 0.04:
            if best_proj_rec is None or rec_g["delta_macro4_pp"] > best_proj_rec["delta_macro4_pp"]:
                best_proj_rec = rec_g
                best_proj_u = u_g.clone()

    # Random-subspace control: remove k=64 RANDOM orthogonal directions (proves Fisher specificity!)
    g_rng = torch.Generator().manual_seed(26112899)
    Q_rand, _ = torch.linalg.qr(torch.randn(ouro.d, 64, generator=g_rng, dtype=torch.float64))
    u_rand64 = u0_d - Q_rand @ (Q_rand.T @ u0_d)
    net_r64 = UniversalRank1(ouro.d, bound=0.45, fixed_w=w0).to(ouro.device)
    with torch.no_grad():
        net_r64.u.copy_(u_rand64.float().to(ouro.device))
    ev_r64 = evaluate_fast_dev4(ouro, net=net_r64, depth=4)
    wk_r64 = evaluate_wikitext_fidelity(ouro, net=net_r64, depth=4, nat_cache=nat_cache)
    rand64_ctrl = {
        "k_removed": 64, "norm_retained_frac": float(u_rand64.norm() / u0_d.norm()),
        "delta_macro4_pp": (ev_r64["macro4"] - nat_dev["macro4"]) * 100.0,
        "delta_cloze3_pp": (ev_r64["cloze3"] - nat_dev["cloze3"]) * 100.0,
        "delta_mmlu_pp": (ev_r64["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
        "delta_nll": wk_r64["delta_nll"], "kl_nat_to_ctrl": wk_r64["kl_nat_to_ctrl"],
    }
    print(f"  [Random-64 Control ] dMac4={rand64_ctrl['delta_macro4_pp']:+.2f} dNLL={rand64_ctrl['delta_nll']:+.4f} KL={rand64_ctrl['kl_nat_to_ctrl']:.4f}", flush=True)

    # Full 31,737-question Official 7-Benchmark verification of BOTH Zero-Retraining Post-Hoc winners (k=4 & low-NLL)!
    off7_posthoc = None
    if best_proj_u is not None or k4_u is not None:
        print("  Running FULL 31,737-question Official-7 test on Zero-Retraining Post-Hoc winners...", flush=True)
        ev_nat7, hits_nat7 = evaluate_official7(ouro, net=None, depth=4, bs_cloze=48, bs_mc=96)
        ev_b7, hits_b7 = evaluate_official7(ouro, net=best_net, depth=4, bs_cloze=48, bs_mc=96)
        off7_posthoc = {
            "native_official7": ev_nat7,
            "best_zerolabel_official7": ev_b7,
            "posthoc_arms": {},
        }
        for label, u_vec, dev_rec, save_win in [
            ("PostHoc_Orth_k4", k4_u, k4_rec, False),
            ("PostHoc_LowNLL", best_proj_u, best_proj_rec, True),
        ]:
            if u_vec is None:
                continue
            net_win = UniversalRank1(ouro.d, bound=0.45, fixed_w=w0).to(ouro.device)
            with torch.no_grad():
                net_win.u.copy_(u_vec.float().to(ouro.device))
            if save_win:
                torch.save(
                    {"state": {"encode.weight": (w0 / w0.norm()).view(1, -1).cpu(), "out.weight": u_vec.float().view(-1, 1).cpu()}, "meta": dev_rec},
                    WEIGHTS_DIR / "PostHoc_FisherOrth_4096.pt",
                )
            elif label == "PostHoc_Orth_k4":
                torch.save(
                    {"state": {"encode.weight": (w0 / w0.norm()).view(1, -1).cpu(), "out.weight": u_vec.float().view(-1, 1).cpu()}, "meta": dev_rec},
                    WEIGHTS_DIR / "PostHoc_FisherOrth_k4_4096.pt",
                )
            ev_p7, hits_p7 = evaluate_official7(ouro, net=net_win, depth=4, bs_cloze=48, bs_mc=96)
            off7_posthoc["posthoc_arms"][label] = {
                "dev_rec": dev_rec,
                "official7": ev_p7,
                "paired_vs_native": {t: paired_mcnemar_bootstrap(hits_nat7[t], hits_p7[t]) for t in hits_nat7},
                "paired_vs_best_zerolabel": {t: paired_mcnemar_bootstrap(hits_b7[t], hits_p7[t]) for t in hits_b7},
            }
            print(
                f"  [OFFICIAL-7 31,737 Qs] {label:18s}: Mac7={ev_p7['accs']['macro7']*100:.2f}% "
                f"(Nat={ev_nat7['accs']['macro7']*100:.2f}%, BestZL={ev_b7['accs']['macro7']*100:.2f}%) | "
                f"MMLU={ev_p7['accs']['mmlu']*100:.2f}% (BestZL={ev_b7['accs']['mmlu']*100:.2f}%) | dNLL={dev_rec['delta_nll']:+.4f}",
                flush=True,
            )

    res = {
        "n_fisher_chunks": len(chunks),
        "fisher_spectrum": {
            "trace": tr_F,
            "top1_frac": float(eigvals[0] / tr_F),
            "top8_frac": float(eigvals[:8].sum() / tr_F),
            "top16_frac": float(eigvals[:16].sum() / tr_F),
            "top64_frac": float(eigvals[:64].sum() / tr_F),
            "top128_frac": float(eigvals[:128].sum() / tr_F),
            "stable_rank": float(tr_F / float(eigvals[0].clamp_min(1e-18))),
        },
        "profiles": {
            "Best_ZeroLabel_4096": prof_best,
            "Pareto_ZeroNLL_4096": prof_pareto,
            "FixW_MeanMu_2048": prof_fixw,
        },
        "cos_best_vs_pareto": {
            "full": float(F.cosine_similarity(u0_d, up_d, dim=0)),
            "in_top64_fisher": float(F.cosine_similarity(V[:, :64].T @ u0_d, V[:, :64].T @ up_d, dim=0)),
            "in_orth64_subspace": float(F.cosine_similarity(u0_d - V[:, :64] @ (V[:, :64].T @ u0_d), up_d - V[:, :64] @ (V[:, :64].T @ up_d), dim=0)),
        },
        "native_dev4": nat_dev,
        "native_wiki": nat_wiki,
        "online_pareto_ref": pareto_ref,
        "orth_proj_sweep": proj_sweep,
        "ridge_sweep": ridge_sweep,
        "random64_control": rand64_ctrl,
        "official7_verification": off7_posthoc,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)
    return res


# ---------------------------------------------------------------------------
# EXP 4 (Prop 4): Per-Sample Regime-I/II/III Gradient Geometry & Interference
# ---------------------------------------------------------------------------
def run_exp4_gradient_interference(ouro: OuroBackend, arc_train: list, arc_mc: list, mu_unit: torch.Tensor):
    out_path = RESULTS_DIR / "W1_EXP4_GRADIENT_INTERFERENCE.json"
    if out_path.exists():
        print("[SKIP] W1_EXP4 already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ EXP 4 (PROP 4): REGIME-I/II/III GRADIENT INTERFERENCE ================", flush=True)
    t0 = time.perf_counter()
    fixw_oracle = load_sealed_rank1(WEIGHTS_DIR / "FixW_MeanMu_2048.pt", device=ouro.device)
    u_star, w_star = fixw_oracle.get_u_w()
    # In gradient descent, -grad aligns with +u_star!
    u_star = u_star / u_star.norm().clamp_min(1e-12)

    med_items = load_dataset_cache("medmcqa_train")[:256]
    med_mc = score_mc_rotated(ouro, med_items, net=None, depth=4, batch_size=32)

    def analyze_source(src_name: str, items: list, mc_p: list):
        probe = UniversalRank1(ouro.d, bound=0.45, fixed_w=mu_unit).to(ouro.device)
        # First get native Cloze predictions
        clz_preds = []
        with torch.inference_mode():
            for st in range(0, len(items), 16):
                _, rn, _ = cloze_logits_batch(ouro, items[st:st + 16], net=None, depth=4)
                clz_preds.extend([int(r.argmax()) for r in rn])

        buckets = {r: {"g_gold": [], "g_pseudo": [], "confs": []} for r in ("R1", "R2", "R3")}
        for it, mp, cp in zip(items, mc_p, clz_preds):
            g = it["gold"]
            m = len(mp)
            plab = int(np.argmax(mp))
            mc_ok = int(plab == g)
            clz_ok = int(cp == g)
            reg = "R1" if (mc_ok == 1 and clz_ok == 1) else ("R3" if (mc_ok == 1 and clz_ok == 0) else "R2")
            sp = sorted(mp, reverse=True)
            conf = max(0.05, (sp[0] - 1.0 / m) / (1.0 - 1.0 / m))

            # Negative gradient (-dL/du) = update step direction!
            for label_idx, key in ((g, "g_gold"), (plab, "g_pseudo")):
                with torch.no_grad():
                    probe.u.zero_()
                probe.u.grad = None
                with torch.enable_grad():
                    sc, _, _ = cloze_logits_batch(ouro, [it], net=probe, depth=4)
                    loss = -F.log_softmax(sc[0], dim=0)[label_idx]
                    loss.backward()
                upd = (-probe.u.grad.detach().float().cpu())  # descent direction
                buckets[reg][key].append(upd)
            buckets[reg]["confs"].append(conf)

        # Summarize per-regime norms, oracle alignment, and cross-regime interference
        out_src = {"n": len(items), "regimes": {}}
        mean_vecs = {}
        for r in ("R1", "R2", "R3"):
            n_r = len(buckets[r]["confs"])
            if n_r == 0:
                continue
            G_gold = torch.stack(buckets[r]["g_gold"], dim=0)
            G_pseudo = torch.stack(buckets[r]["g_pseudo"], dim=0)
            confs = torch.tensor(buckets[r]["confs"], dtype=torch.float32)

            def stats_for(G):
                norms = G.norm(dim=-1)
                cos_oracle = F.cosine_similarity(G, u_star.unsqueeze(0), dim=-1)
                mean_v = G.mean(dim=0)
                w_mean_v = (G * confs.unsqueeze(-1)).sum(dim=0) / confs.sum().clamp_min(1e-9)
                return {
                    "mean_norm": float(norms.mean()),
                    "std_norm": float(norms.std()),
                    "mean_cos_oracle": float(cos_oracle.mean()),
                    "mean_vec_norm": float(mean_v.norm()),
                    "mean_vec_cos_oracle": float(F.cosine_similarity(mean_v, u_star, dim=0)),
                    "conf_weighted_vec_cos_oracle": float(F.cosine_similarity(w_mean_v, u_star, dim=0)),
                }, mean_v, w_mean_v

            sg, mg, wmg = stats_for(G_gold)
            sp_st, mp_v, wmp = stats_for(G_pseudo)
            mean_vecs[f"{r}_gold"] = mg
            mean_vecs[f"{r}_pseudo"] = mp_v
            out_src["regimes"][r] = {
                "count": n_r, "frac": n_r / len(items),
                "mean_conf": float(confs.mean()),
                "human_gold": sg,
                "hard_pseudo": sp_st,
            }

        # Aggregate source update alignment: HumanGold vs HardPseudo (uniform vs conf-weighted)
        all_gold = torch.cat([torch.stack(buckets[r]["g_gold"], dim=0) for r in ("R1", "R2", "R3") if buckets[r]["g_gold"]], dim=0)
        all_pseudo = torch.cat([torch.stack(buckets[r]["g_pseudo"], dim=0) for r in ("R1", "R2", "R3") if buckets[r]["g_pseudo"]], dim=0)
        all_conf = torch.cat([torch.tensor(buckets[r]["confs"]) for r in ("R1", "R2", "R3") if buckets[r]["confs"]], dim=0)
        w_pseudo = (all_pseudo * all_conf.unsqueeze(-1)).sum(dim=0) / all_conf.sum()
        out_src["aggregate_update_cos_oracle"] = {
            "human_gold_uniform": float(F.cosine_similarity(all_gold.mean(dim=0), u_star, dim=0)),
            "hard_pseudo_uniform": float(F.cosine_similarity(all_pseudo.mean(dim=0), u_star, dim=0)),
            "hard_pseudo_conf_weighted": float(F.cosine_similarity(w_pseudo, u_star, dim=0)),
        }
        if "R3_gold" in mean_vecs and "R2_gold" in mean_vecs:
            out_src["cross_regime_cos"] = {
                "R3_vs_R2_gold": float(F.cosine_similarity(mean_vecs["R3_gold"], mean_vecs["R2_gold"], dim=0)),
                "R3_vs_R2_pseudo": float(F.cosine_similarity(mean_vecs["R3_pseudo"], mean_vecs["R2_pseudo"], dim=0)),
                "R2_gold_vs_R2_pseudo": float(F.cosine_similarity(mean_vecs["R2_gold"], mean_vecs["R2_pseudo"], dim=0)),
            }
        print(f"  [{src_name}] counts={{R1:{out_src['regimes']['R1']['count']}, R3:{out_src['regimes']['R3']['count']}, R2:{out_src['regimes']['R2']['count']}}}", flush=True)
        for r in ("R1", "R3", "R2"):
            rr = out_src["regimes"][r]
            print(
                f"    {r} (frac={rr['frac']*100:4.1f}%, conf={rr['mean_conf']:.3f}): "
                f"Gold ||g||={rr['human_gold']['mean_norm']:.2f} cos(mean,u*)={rr['human_gold']['mean_vec_cos_oracle']:+.3f} | "
                f"Pseudo ||g||={rr['hard_pseudo']['mean_norm']:.2f} cos(mean,u*)={rr['hard_pseudo']['mean_vec_cos_oracle']:+.3f}",
                flush=True,
            )
        print(f"    Aggregate cos(u*): {out_src['aggregate_update_cos_oracle']} | Cross: {out_src.get('cross_regime_cos')}", flush=True)
        return out_src

    res = {
        "arc_challenge": analyze_source("arc_challenge", arc_train[:256], arc_mc[:256]),
        "medmcqa": analyze_source("medmcqa", med_items, med_mc),
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)
    return res


def main():
    t_all = time.perf_counter()
    ouro = OuroBackend("ByteDance/Ouro-1.4B", default_depth=4)
    print(f"Loaded Ouro-1.4B | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Precompute boundary mean mu_unit and ARC-train rotated MC pseudo-labels
    sig = measure_sigma_h(ouro, max_docs=96, depth=4, batch_size=8)
    mu_unit = sig["mu"] / sig["mu"].norm().clamp_min(1e-12)
    print(f"Ouro-1.4B Sigma_h: mu_frac={sig['mu_energy_frac']*100:.2f}%, sr_u={sig['stable_rank_uncent']:.2f}, sr_c={sig['stable_rank_cent']:.2f}", flush=True)

    arc_train = load_dataset_cache("arc_challenge_train")[:860]
    mc_cache = RESULTS_DIR / "CACHE_OURO14B_ARC_TRAIN_MC.json"
    if mc_cache.exists():
        arc_mc = json.loads(mc_cache.read_text(encoding="utf-8"))
    else:
        arc_mc = score_mc_rotated(ouro, arc_train, net=None, depth=4, batch_size=32)
        save_json(mc_cache, arc_mc)

    run_exp1_jacobian_and_logit_lens(ouro)
    run_exp3_orthogonal_fisher_subspace(ouro)
    run_exp4_gradient_interference(ouro, arc_train, arc_mc, mu_unit)
    run_exp2_sample_efficiency(ouro, arc_train, arc_mc, mu_unit)

    print(f"\nALL_WAVE1_THEORY_COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
