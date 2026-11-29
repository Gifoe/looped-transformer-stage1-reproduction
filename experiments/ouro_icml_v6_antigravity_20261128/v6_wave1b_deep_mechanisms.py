"""V6 Wave 1B: Deep Mechanistic & Layer-by-Layer Theoretical Proofs (Propositions 1D & 5) on 96GB Blackwell.
Exp 1D (Prop 1 Deepening): Exact layer-by-layer perturbation rank trajectory across ALL 24 layers inside Ouro-1.4B's
                           final recurrent loop (starting at exact Rank 1.00 at loop-4 boundary entry -> layer 0..23 -> post-norm),
                           PLUS Attention-block vs MLP-block incremental rank expansion decomposition!
Exp 5  (Prop 5 Mechanistic Anatomy of Write Vector u*):
  (5a) Token-Position Causal Ablation on ARC-C (1,172) & HellaSwag (1,500): First-token-only vs Continuation-only vs All-tokens!
  (5b) Implicit Prior-Debiasing & Margin Dynamics: Correlation of Delta_logP(o|Q) with Unconditional Prior logP(o|empty) & option length!
  (5c) Unembedding Vocabulary Projection (W_U Delta_h_out): Exact Top-25 most boosted & Top-25 most suppressed tokens at 'Answer:'!
  (5d) Cross-Domain Internal Agreement Law: KL(q^MC || p^Cloze), Spearman rank correlation, and MC-Cloze agreement before vs after
       Best_ZeroLabel_4096 across 8 diverse benchmarks (ARC-C, ARC-E, SciQ, OBQA, CSQA, LogiQA, TruthfulQA-MC1, AQuA-RAT)!
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, "/root/autodl-tmp/icml_v6")
from v6_core import (
    RESULTS_DIR,
    WEIGHTS_DIR,
    OuroBackend,
    cloze_logits_batch,
    evaluate_cloze_task,
    load_dataset_cache,
    load_sealed_rank1,
    save_json,
    score_mc_rotated,
)


def svd_rank_summary(M: torch.Tensor):
    X = M.double()
    s = torch.linalg.svdvals(X)
    s2 = (s ** 2).clamp_min(0.0)
    tot = float(s2.sum().clamp_min(1e-18))
    p = s2 / tot
    ent = float(-(p[p > 1e-18] * p[p > 1e-18].log()).sum())
    cum = torch.cumsum(p, dim=0)
    return {
        "effective_rank": math.exp(ent),
        "stable_rank": float(tot / float(s2[0].clamp_min(1e-18))),
        "top1_energy": float(p[0]),
        "top4_energy": float(p[:4].sum()),
        "top16_energy": float(p[:16].sum()),
        "rank_90pct": int((cum < 0.90).sum().item()) + 1,
        "rank_95pct": int((cum < 0.95).sum().item()) + 1,
        "frobenius_norm": float(X.norm()),
    }


# ---------------------------------------------------------------------------
# EXP 1D: Layer-by-Layer Rank Expansion Trajectory Inside Final Recurrent Loop
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_exp1d_layerwise_rank_trajectory(ouro: OuroBackend, best_net):
    out_path = RESULTS_DIR / "W1B_EXP1D_LAYERWISE_RANK_TRAJECTORY.json"
    if out_path.exists():
        print("[SKIP] W1B_EXP1D already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ EXP 1D: LAYER-BY-LAYER RANK TRAJECTORY (LOOP 4, 24 LAYERS) ================", flush=True)
    t0 = time.perf_counter()
    arc_items = load_dataset_cache("arc_challenge_test")[:256]
    tok = ouro.tokenizer
    pad_id = tok.pad_token_id
    n_layers = len(ouro.model.model.layers)
    probe_layers = [0, 1, 2, 3, 5, 7, 11, 15, 19, 23]

    def capture_loop4_trace(net=None):
        """Capture boundary input + layer outputs + attn/mlp residual deltas during Loop 4 (the 4th pass!)."""
        core = ouro.model.model
        stores = {f"L{l:02d}_out": [] for l in probe_layers}
        stores["L00_in"] = []
        stores["post_norm"] = []
        attn_stores = {f"L{l:02d}_attn": [] for l in (0, 3, 7, 11, 15, 23)}
        mlp_stores = {f"L{l:02d}_mlp": [] for l in (0, 3, 7, 11, 15, 23)}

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

            # Track pass count per layer (each layer runs 4 times: pass 4 == Loop 4!)
            pass_cnt = {l: 0 for l in range(n_layers)}
            attn_cnt = {l: 0 for l in (0, 3, 7, 11, 15, 23)}
            mlp_cnt = {l: 0 for l in (0, 3, 7, 11, 15, 23)}
            norm_cnt = [0]
            handles = []

            # Capture L00 input on pass 4 (after loop-3 norm + optional net injection!)
            def pre_l0(_, args):
                if pass_cnt[0] == 3:  # 0-indexed: about to run 4th pass (Loop 4)!
                    stores["L00_in"].append(args[0][r_ix, p_ix].float().cpu())
            handles.append(core.layers[0].register_forward_pre_hook(pre_l0))

            for l in range(n_layers):
                def make_post(li):
                    def post_l(_, _inp, out):
                        pass_cnt[li] += 1
                        if pass_cnt[li] == 4 and li in probe_layers:
                            h_o = out[0] if isinstance(out, tuple) else out
                            stores[f"L{li:02d}_out"].append(h_o[r_ix, p_ix].float().cpu())
                    return post_l
                handles.append(core.layers[l].register_forward_hook(make_post(l)))

            for l in (0, 3, 7, 11, 15, 23):
                def make_attn_h(li):
                    def ah(_, _inp, out):
                        attn_cnt[li] += 1
                        if attn_cnt[li] == 4:
                            h_o = out[0] if isinstance(out, tuple) else out
                            attn_stores[f"L{li:02d}_attn"].append(h_o[r_ix, p_ix].float().cpu())
                    return ah
                def make_mlp_h(li):
                    def mh(_, _inp, out):
                        mlp_cnt[li] += 1
                        if mlp_cnt[li] == 4:
                            h_o = out[0] if isinstance(out, tuple) else out
                            mlp_stores[f"L{li:02d}_mlp"].append(h_o[r_ix, p_ix].float().cpu())
                    return mh
                handles.append(core.layers[l].self_attn.register_forward_hook(make_attn_h(l)))
                handles.append(core.layers[l].mlp.register_forward_hook(make_mlp_h(l)))

            def post_norm(_, _inp, out):
                norm_cnt[0] += 1
                if norm_cnt[0] == 4:
                    stores["post_norm"].append(out[r_ix, p_ix].float().cpu())
            handles.append(core.norm.register_forward_hook(post_norm))

            try:
                with ouro.attach_controller(net=net, depth=4):
                    core(input_ids=ids, attention_mask=attn, use_cache=False)
            finally:
                for hd in handles:
                    hd.remove()

        merged = {k: torch.cat(v, dim=0) for k, v in stores.items()}
        merged.update({k: torch.cat(v, dim=0) for k, v in attn_stores.items()})
        merged.update({k: torch.cat(v, dim=0) for k, v in mlp_stores.items()})
        return merged

    nat_t = capture_loop4_trace(net=None)
    ctl_t = capture_loop4_trace(net=best_net)

    traj = {}
    for k in ["L00_in"] + [f"L{l:02d}_out" for l in probe_layers] + ["post_norm"]:
        dh = ctl_t[k] - nat_t[k]
        st = svd_rank_summary(dh)
        st_c = svd_rank_summary(dh - dh.mean(dim=0, keepdim=True))
        traj[k] = {"uncentered": st, "centered": st_c}
        print(
            f"  [{k:9s}] eff_rank={st['effective_rank']:6.2f} (cent={st_c['effective_rank']:6.2f}) | "
            f"stable={st['stable_rank']:5.2f} top1={st['top1_energy']*100:5.1f}% r95={st['rank_95pct']:3d} ||dh||={st['frobenius_norm']:.2f}",
            flush=True,
        )

    subblock = {}
    for l in (0, 3, 7, 11, 15, 23):
        da = ctl_t[f"L{l:02d}_attn"] - nat_t[f"L{l:02d}_attn"]
        dm = ctl_t[f"L{l:02d}_mlp"] - nat_t[f"L{l:02d}_mlp"]
        subblock[f"L{l:02d}"] = {
            "attn_delta": svd_rank_summary(da),
            "mlp_delta": svd_rank_summary(dm),
            "mlp_to_attn_norm_ratio": float(dm.norm() / da.norm().clamp_min(1e-9)),
        }
        print(
            f"  [SubBlock L{l:02d}] Attn eff_rank={subblock[f'L{l:02d}']['attn_delta']['effective_rank']:5.2f} (||d||={da.norm():.2f}) | "
            f"MLP eff_rank={subblock[f'L{l:02d}']['mlp_delta']['effective_rank']:5.2f} (||d||={dm.norm():.2f}) | "
            f"MLP/Attn={subblock[f'L{l:02d}']['mlp_to_attn_norm_ratio']:.2f}x",
            flush=True,
        )

    res = {"trajectory": traj, "attn_vs_mlp": subblock, "n_prompts": len(arc_items), "seconds": time.perf_counter() - t0}
    save_json(out_path, res)
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)
    return res


# ---------------------------------------------------------------------------
# EXP 5 (Prop 5): Mechanistic Anatomy of Write Vector u*
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_exp5_mechanistic_anatomy(ouro: OuroBackend, best_net, pareto_net):
    out_path = RESULTS_DIR / "W1B_EXP5_MECHANISTIC_ANATOMY.json"
    if out_path.exists():
        print("[SKIP] W1B_EXP5 already exists", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ EXP 5 (PROP 5): MECHANISTIC ANATOMY OF WRITE VECTOR u* ================", flush=True)
    t0 = time.perf_counter()
    tok = ouro.tokenizer
    pad_id = tok.pad_token_id

    # 5A. Token-Position Causal Ablation (First-token-only vs Continuation-only vs All-tokens)
    def eval_cloze_pos_ablation(items, mode_str, pos_mode="all"):
        hits = 0
        for st in range(0, len(items), 24):
            chunk = items[st:st + 24]
            all_seqs, all_spans, all_chars, sizes = [], [], [], []
            for it in chunk:
                pref_str = f"Question: {it['question']}\nAnswer:" if mode_str == "qa" else it["question"]
                p_ids = tok.encode(pref_str, add_special_tokens=False)[-384:]
                for opt in it["options"]:
                    opt_c = opt.strip()
                    f_ids = tok.encode(f"{pref_str} {opt_c}", add_special_tokens=False)
                    seq = f_ids if (len(f_ids) > len(p_ids) and len(f_ids) <= 512) else (p_ids + (tok.encode(" " + opt_c, add_special_tokens=False)[:96] or [tok.eos_token_id]))
                    all_seqs.append(seq)
                    all_spans.append((len(p_ids), len(seq)))
                    all_chars.append(max(len(opt_c), 1))
                sizes.append(len(it["options"]))
            B = len(all_seqs)
            mx = max(len(s) for s in all_seqs)
            ids = torch.full((B, mx), pad_id, dtype=torch.long, device=ouro.device)
            attn = torch.zeros((B, mx), dtype=torch.long, device=ouro.device)
            tmask = torch.zeros((B, mx), dtype=torch.bool, device=ouro.device)
            rows_ix, pos_ix, targets = [], [], []
            for b, (seq, (s0, s1)) in enumerate(zip(all_seqs, all_spans)):
                ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=ouro.device)
                attn[b, :len(seq)] = 1
                for p in range(s0, s1):
                    rows_ix.append(b)
                    pos_ix.append(p - 1)
                    targets.append(seq[p])
                    if pos_mode == "all":
                        tmask[b, p - 1] = True
                    elif pos_mode == "first_only" and p == s0:
                        tmask[b, p - 1] = True
                    elif pos_mode == "cont_only" and p > s0:
                        tmask[b, p - 1] = True
                    elif pos_mode == "prompt_only":
                        pass
                if pos_mode == "prompt_only":
                    tmask[b, :s0 - 1] = True
            r_t = torch.tensor(rows_ix, dtype=torch.long, device=ouro.device)
            p_t = torch.tensor(pos_ix, dtype=torch.long, device=ouro.device)
            y_t = torch.tensor(targets, dtype=torch.long, device=ouro.device)
            net_use = None if pos_mode == "native" else best_net
            z = ouro.forward_logits(ids, attn, net=net_use, token_mask=tmask if net_use is not None else None, depth=4, select_positions=(r_t, p_t))
            tlp = -F.cross_entropy(z, y_t, reduction="none")
            sums = tlp.new_zeros(B).index_add_(0, r_t, tlp)
            rn = (sums / sums.new_tensor(all_chars)).split(sizes)
            for it, sc in zip(chunk, rn):
                hits += int(int(sc.argmax()) == it["gold"])
        return hits / len(items)

    arc_test = load_dataset_cache("arc_challenge_test")
    hs_sub = load_dataset_cache("hellaswag_validation")[:1500]
    pos_ablation = {}
    for pm in ("native", "prompt_only", "first_only", "cont_only", "all"):
        a_arc = eval_cloze_pos_ablation(arc_test, "qa", pm)
        a_hs = eval_cloze_pos_ablation(hs_sub, "raw_ctx", pm)
        pos_ablation[pm] = {"arc_c": a_arc, "hellaswag_1500": a_hs}
        print(f"  [PosAblation {pm:12s}] ARC-C={a_arc*100:5.2f}% | HellaSwag-1500={a_hs*100:5.2f}%", flush=True)

    # 5B. Implicit Prior-Debiasing & Margin Correlation on ARC-Challenge Test (1,172 Qs, ~4,600 options)
    # Compare Delta_logP(o|Q) = logP_ctrl(o|Q) - logP_nat(o|Q) vs Unconditional Prior logP_nat(o | "Question:\nAnswer:") & char length!
    flat_opts = [o for it in arc_test for o in it["options"]]
    p_pref = "Question:\nAnswer:"
    p_ids = tok.encode(p_pref, add_special_tokens=False)
    prior_lps = []
    for st in range(0, len(flat_opts), 64):
        sub = flat_opts[st:st + 64]
        seqs, spans = [], []
        for opt in sub:
            f_ids = tok.encode(f"{p_pref} {opt.strip()}", add_special_tokens=False)
            seq = f_ids if len(f_ids) > len(p_ids) else (p_ids + (tok.encode(" " + opt.strip(), add_special_tokens=False) or [tok.eos_token_id]))
            seqs.append(seq); spans.append((len(p_ids), len(seq)))
        mx = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), mx), pad_id, dtype=torch.long, device=ouro.device)
        attn = torch.zeros((len(seqs), mx), dtype=torch.long, device=ouro.device)
        r_ix, p_ix, y_ix = [], [], []
        for b, (seq, (s0, s1)) in enumerate(zip(seqs, spans)):
            ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=ouro.device)
            attn[b, :len(seq)] = 1
            for p in range(s0, s1):
                r_ix.append(b); p_ix.append(p - 1); y_ix.append(seq[p])
        r_t, p_t, y_t = torch.tensor(r_ix, device=ouro.device), torch.tensor(p_ix, device=ouro.device), torch.tensor(y_ix, device=ouro.device)
        z = ouro.forward_logits(ids, attn, net=None, depth=4, select_positions=(r_t, p_t))
        tlp = -F.cross_entropy(z, y_t, reduction="none")
        sums = tlp.new_zeros(len(seqs)).index_add_(0, r_t, tlp)
        prior_lps.extend(sums.cpu().tolist())

    # Conditional native & controlled log-probs
    deltas_sum, deltas_norm, priors_norm, char_lens, is_gold = [], [], [], [], []
    gold_margins_nat, gold_margins_ctl = [], []
    off = 0
    for st in range(0, len(arc_test), 24):
        chunk = arc_test[st:st + 24]
        _, rn_n, rs_n = cloze_logits_batch(ouro, chunk, net=None, depth=4)
        _, rn_c, rs_c = cloze_logits_batch(ouro, chunk, net=best_net, depth=4)
        for it, r_nn, r_ns, r_cn, r_cs in zip(chunk, rn_n, rs_n, rn_c, rs_c):
            m = len(it["options"])
            g = it["gold"]
            # Margin = gold_score - max_distractor_score
            d_n = [float(r_nn[j]) for j in range(m) if j != g]
            d_c = [float(r_cn[j]) for j in range(m) if j != g]
            gold_margins_nat.append(float(r_nn[g]) - max(d_n))
            gold_margins_ctl.append(float(r_cn[g]) - max(d_c))
            for j, opt in enumerate(it["options"]):
                cl = max(len(opt.strip()), 1)
                deltas_sum.append(float(r_cs[j] - r_ns[j]))
                deltas_norm.append(float(r_cn[j] - r_nn[j]))
                priors_norm.append(prior_lps[off + j] / cl)
                char_lens.append(cl)
                is_gold.append(int(j == g))
            off += m

    is_gold_arr = np.asarray(is_gold)
    dn_arr = np.asarray(deltas_norm)
    pn_arr = np.asarray(priors_norm)
    cl_arr = np.asarray(char_lens)
    prior_debias = {
        "n_options": len(dn_arr),
        "pearson_delta_norm_vs_prior_norm": float(pearsonr(dn_arr, pn_arr)[0]),
        "spearman_delta_norm_vs_prior_norm": float(spearmanr(dn_arr, pn_arr)[0]),
        "spearman_delta_sum_vs_char_len": float(spearmanr(deltas_sum, cl_arr)[0]),
        "mean_delta_norm_gold": float(dn_arr[is_gold_arr == 1].mean()),
        "mean_delta_norm_distractor": float(dn_arr[is_gold_arr == 0].mean()),
        "mean_gold_margin_nat": float(np.mean(gold_margins_nat)),
        "mean_gold_margin_ctl": float(np.mean(gold_margins_ctl)),
        "margin_gain_ratio": float(np.mean(gold_margins_ctl) - np.mean(gold_margins_nat)),
    }
    print(f"  [PriorDebias] r(Delta_lp, Prior_lp)={prior_debias['pearson_delta_norm_vs_prior_norm']:+.3f} (rho={prior_debias['spearman_delta_norm_vs_prior_norm']:+.3f}) | "
          f"Delta_gold={prior_debias['mean_delta_norm_gold']:+.4f} vs Delta_dist={prior_debias['mean_delta_norm_distractor']:+.4f} | "
          f"Margin: {prior_debias['mean_gold_margin_nat']:+.4f} -> {prior_debias['mean_gold_margin_ctl']:+.4f}", flush=True)

    # 5C. Vocabulary Unembedding Projection at "Answer:" position (N=256 ARC-C questions)
    dz_sum = torch.zeros(ouro.model.lm_head.out_features, dtype=torch.float64, device=ouro.device)
    ent_nat_l, ent_ctl_l = [], []
    sub_q = arc_test[:256]
    for st in range(0, len(sub_q), 16):
        chunk = sub_q[st:st + 16]
        prompts = [f"Question: {it['question']}\nAnswer:" for it in chunk]
        enc = [tok.encode(p, add_special_tokens=False)[-384:] for p in prompts]
        mx = max(len(x) for x in enc)
        ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=ouro.device)
        attn = torch.zeros((len(enc), mx), dtype=torch.long, device=ouro.device)
        pos = []
        for b, s in enumerate(enc):
            ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=ouro.device)
            attn[b, :len(s)] = 1
            pos.append(len(s) - 1)
        r_ix = torch.arange(len(enc), device=ouro.device)
        p_ix = torch.tensor(pos, device=ouro.device)
        z0 = ouro.forward_logits(ids, attn, net=None, depth=4, select_positions=(r_ix, p_ix))
        z1 = ouro.forward_logits(ids, attn, net=best_net, depth=4, select_positions=(r_ix, p_ix))
        # Measure log-prob shift (invariant to additive logit constant!)
        lp0 = F.log_softmax(z0, dim=-1)
        lp1 = F.log_softmax(z1, dim=-1)
        dz_sum.add_((lp1 - lp0).double().sum(dim=0))
        ent_nat_l.extend((-(lp0.exp() * lp0).sum(dim=-1)).cpu().tolist())
        ent_ctl_l.extend((-(lp1.exp() * lp1).sum(dim=-1)).cpu().tolist())

    mean_dlp = (dz_sum / len(sub_q)).cpu()
    top_boost_v, top_boost_i = torch.topk(mean_dlp, 25)
    top_supp_v, top_supp_i = torch.topk(-mean_dlp, 25)
    vocab_anatomy = {
        "entropy_answer_pos_nat": float(np.mean(ent_nat_l)),
        "entropy_answer_pos_ctl": float(np.mean(ent_ctl_l)),
        "top25_boosted": [{"token": tok.decode([int(i)]), "id": int(i), "delta_logp": float(v)} for v, i in zip(top_boost_v, top_boost_i)],
        "top25_suppressed": [{"token": tok.decode([int(i)]), "id": int(i), "delta_logp": float(-v)} for v, i in zip(top_supp_v, top_supp_i)],
    }
    print(f"  [VocabAnatomy] Answer-pos Entropy: {vocab_anatomy['entropy_answer_pos_nat']:.3f} -> {vocab_anatomy['entropy_answer_pos_ctl']:.3f}", flush=True)
    print("    Top-10 Boosted   :", [(x["token"], round(x["delta_logp"], 2)) for x in vocab_anatomy["top25_boosted"][:10]], flush=True)
    print("    Top-10 Suppressed:", [(x["token"], round(x["delta_logp"], 2)) for x in vocab_anatomy["top25_suppressed"][:10]], flush=True)

    # 5D. Cross-Domain Internal Agreement Law: KL(q^MC || p^Cloze) & MC-Cloze Agreement across 8 Diverse Benchmarks!
    agree_tasks = [
        ("arc_challenge", "arc_challenge_test", 500),
        ("arc_easy", "arc_easy_test", 500),
        ("sciq", "sciq_test", 500),
        ("obqa", "obqa_test", 500),
        ("csqa", "csqa_validation", 500),
        ("logiqa", "logiqa_test", 500),
        ("truthfulqa_mc1", "truthfulqa_mc1_validation", 500),
        ("aqua_rat", "aqua_rat_test", 254),
    ]
    internal_agreement = {}
    for tname, cname, cap in agree_tasks:
        p_file = Path("/root/autodl-tmp/icml_v6/data_cache") / f"{cname}.json"
        if not p_file.exists():
            continue
        items = load_dataset_cache(cname)[:cap]
        q_mc = score_mc_rotated(ouro, items, net=None, depth=4, batch_size=32)

        def eval_agree(net):
            kl_list, agree_list, acc_list = [], [], []
            for st in range(0, len(items), 24):
                chunk = items[st:st + 24]
                sc, rn, _ = cloze_logits_batch(ouro, chunk, net=net, depth=4)
                for idx_c, (it, s_lg, r_n) in enumerate(zip(chunk, sc, rn)):
                    qm = q_mc[st + idx_c]
                    pc = torch.softmax(s_lg.float(), dim=0).cpu().tolist()
                    kl = sum(q * math.log(max(q, 1e-9) / max(p, 1e-9)) for q, p in zip(qm, pc))
                    kl_list.append(kl)
                    mc_pred = int(np.argmax(qm))
                    clz_pred = int(r_n.argmax())
                    agree_list.append(int(mc_pred == clz_pred))
                    acc_list.append(int(clz_pred == it["gold"]))
            return {
                "cloze_acc": float(np.mean(acc_list)),
                "mc_cloze_agree": float(np.mean(agree_list)),
                "mean_kl_mc_to_clz": float(np.mean(kl_list)),
            }

        nat_a = eval_agree(None)
        zl_a = eval_agree(best_net)
        par_a = eval_agree(pareto_net)
        mc_acc = float(np.mean([int(int(np.argmax(q)) == it["gold"]) for q, it in zip(q_mc, items)]))
        internal_agreement[tname] = {
            "n": len(items), "native_mc_acc": mc_acc,
            "native": nat_a, "best_zerolabel": zl_a, "pareto_zeronll": par_a,
        }
        print(
            f"  [Agree {tname:14s}] MC={mc_acc*100:5.1f}% | Clz: {nat_a['cloze_acc']*100:5.1f}%->{zl_a['cloze_acc']*100:5.1f}% | "
            f"Agree: {nat_a['mc_cloze_agree']*100:4.1f}%->{zl_a['mc_cloze_agree']*100:4.1f}% | "
            f"KL: {nat_a['mean_kl_mc_to_clz']:.3f}->{zl_a['mean_kl_mc_to_clz']:.3f}",
            flush=True,
        )

    res = {
        "position_ablation": pos_ablation,
        "prior_debiasing": prior_debias,
        "vocab_anatomy": vocab_anatomy,
        "cross_domain_internal_agreement": internal_agreement,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)
    return res


def main():
    ouro = OuroBackend("ByteDance/Ouro-1.4B", default_depth=4)
    best_net = load_sealed_rank1(WEIGHTS_DIR / "Best_ZeroLabel_4096.pt", device=ouro.device)
    pareto_net = load_sealed_rank1(WEIGHTS_DIR / "Pareto_ZeroNLL_4096.pt", device=ouro.device)
    run_exp1d_layerwise_rank_trajectory(ouro, best_net)
    run_exp5_mechanistic_anatomy(ouro, best_net, pareto_net)
    print("ALL_WAVE1B_DEEP_MECHANISMS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
