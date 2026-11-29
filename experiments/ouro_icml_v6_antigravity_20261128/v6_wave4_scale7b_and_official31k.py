"""V6 Wave 4: Full 31,737-Question Official 7-Benchmark Cross-Architecture + 7B-8B Scaling Suite on 96GB Blackwell.
Part 4A: Qwen2.5-1.5B (28L, d=1536, 3,072/1,536 params) — 3-seed dev + FULL 33,458-Q Official 9-Benchmarks!
Part 4B: Ouro-2.6B (48L Looped, d=2048, 4,096/2,048 params) — FULL 33,458-Q Official 9-Benchmarks for:
         Native K=4 vs Half-Compute K=2 + ZeroLabel 4K vs K=4 + ZeroLabel 4K vs K=4 + Pareto 4K vs K=4 + FixW_MeanMu 2K!
Part 4C: Qwen2.5-7B (7.6B, 28L, d=3584, 7,168/3,584 = 0.00009% params!) — Anisotropy, Depth Sweep (L07/L14/L21/PostNorm),
         Prop 1 Jacobian Rank Expansion, MedMCQA Regime-II check, AND FULL 33,458-Q Official 9-Benchmarks!
Part 4D: Llama-3.1-8B (8.0B, 32L, d=4096, 8,192/4,096 = 0.00010% params!, 2nd non-recurrent family!) —
         Anisotropy, Depth Sweep (L08/L16/L24/PostNorm), Prop 1 Jacobian Rank Expansion, MedMCQA check, AND FULL 33,458-Q Official 9-Benchmarks!
Clears /dev/shm/hf_cache between large models so 55GB RAM disk stays well within limits!
"""
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/icml_v6")
from v6_core import (
    RESULTS_DIR,
    CausalLMBackend,
    OuroBackend,
    UniversalRank1,
    build_trust_seqs,
    cloze_logits_batch,
    evaluate_fast_dev4,
    evaluate_official7,
    evaluate_wikitext_fidelity,
    load_dataset_cache,
    measure_sigma_h,
    paired_mcnemar_bootstrap,
    save_json,
    score_mc_rotated,
    train_module,
)


def clear_hf_model_cache(repo_substring: str):
    hub = Path("/dev/shm/hf_cache/hub")
    if not hub.exists():
        return
    for p in hub.iterdir():
        if repo_substring.lower() in p.name.lower():
            shutil.rmtree(p, ignore_errors=True)
            print(f"  [CLEANED CACHE] {p}", flush=True)


def svd_eff_rank(M: torch.Tensor):
    s = torch.linalg.svdvals(M.double())
    s2 = (s ** 2).clamp_min(0.0)
    p = s2 / s2.sum().clamp_min(1e-18)
    ent = float(-(p[p > 1e-18] * p[p > 1e-18].log()).sum())
    return {
        "effective_rank": math.exp(ent),
        "stable_rank": float(s2.sum() / s2[0].clamp_min(1e-18)),
        "top1_energy": float(p[0]),
        "rank_95pct": int((torch.cumsum(p, 0) < 0.95).sum().item()) + 1,
    }


@torch.inference_mode()
def profile_cfit_quick(backend, items, depth=None, bs=24):
    mc_p = score_mc_rotated(backend, items, net=None, depth=depth, batch_size=bs)
    clz_hits, mc_hits, r3, r2 = 0, 0, 0, 0
    for st in range(0, len(items), bs):
        chunk = items[st:st + bs]
        _, rn, _ = cloze_logits_batch(backend, chunk, net=None, depth=depth)
        for it, mp, r in zip(chunk, mc_p[st:st + bs], rn):
            mo = int(int(np.argmax(mp)) == it["gold"])
            co = int(int(r.argmax()) == it["gold"])
            mc_hits += mo
            clz_hits += co
            r3 += int(mo == 1 and co == 0)
            r2 += int(mo == 0)
    n = len(items)
    return {
        "n": n, "mc_acc": mc_hits / n, "cloze_acc": clz_hits / n,
        "mc_minus_cloze_pp": (mc_hits - clz_hits) / n * 100.0,
        "regime3_frac": r3 / n, "regime2_frac": r2 / n,
    }, mc_p


@torch.inference_mode()
def measure_causal_jacobian_rank(backend: CausalLMBackend, site: str, mu_unit: torch.Tensor, arc_items: list):
    tok = backend.tokenizer
    pad_id = tok.pad_token_id
    g = torch.Generator().manual_seed(26112801)
    u_dir = torch.randn(backend.d, generator=g)
    u_dir = u_dir / u_dir.norm()
    probe = UniversalRank1(backend.d, bound=0.45, fixed_w=mu_unit).to(backend.device)
    with torch.no_grad():
        probe.u.copy_(0.35 * u_dir.to(backend.device))
    hin_l, hout_l = [], []
    for st in range(0, min(len(arc_items), 192), 16):
        chunk = arc_items[st:st + 16]
        prompts = [f"Question: {it['question']}\nAnswer:" for it in chunk]
        enc = [tok.encode(p, add_special_tokens=False)[-384:] for p in prompts]
        mx = max(len(x) for x in enc)
        ids = torch.full((len(enc), mx), pad_id, dtype=torch.long, device=backend.device)
        attn = torch.zeros((len(enc), mx), dtype=torch.long, device=backend.device)
        pos = []
        for b, s in enumerate(enc):
            ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=backend.device)
            attn[b, :len(s)] = 1
            pos.append(len(s) - 1)
        r_ix = torch.arange(len(enc), device=backend.device)
        p_ix = torch.tensor(pos, device=backend.device)
        hb = backend.capture_boundary(ids, attn, hook_site=site)[r_ix, p_ix].float()
        dh_in = probe.delta(hb)
        h_nat = backend.capture_boundary(ids, attn, hook_site="post_norm")[r_ix, p_ix].float()
        if site == "post_norm":
            h_ctl = h_nat + dh_in
        else:
            cap = {}
            hd = backend.model.lm_head.register_forward_pre_hook(lambda _, args: cap.__setitem__("h", args[0].detach()))
            try:
                with backend.attach_controller(net=probe, hook_site=site):
                    backend.model(input_ids=ids, attention_mask=attn, use_cache=False)
            finally:
                hd.remove()
            h_ctl = cap["h"][r_ix, p_ix].float()
        hin_l.append(dh_in.cpu())
        hout_l.append((h_ctl - h_nat).cpu())
    return {
        "in": svd_eff_rank(torch.cat(hin_l, 0)),
        "out": svd_eff_rank(torch.cat(hout_l, 0)),
    }


# ---------------------------------------------------------------------------
# PART 4A: Qwen2.5-1.5B Full 33,458-Q Official 9-Benchmark + 3-Seed Dev
# ---------------------------------------------------------------------------
def run_part4a_qwen15b():
    out_path = RESULTS_DIR / "W4A_QWEN25_1P5B_OFFICIAL9.json"
    if out_path.exists():
        print("[SKIP] W4A_QWEN25_1P5B already exists", flush=True)
        return
    print("\n================ PART 4A: QWEN2.5-1.5B FULL 33,458-Q OFFICIAL SUITE ================", flush=True)
    t0 = time.perf_counter()
    qwen = CausalLMBackend("Qwen/Qwen2.5-1.5B", default_site="layer_14")
    arc_train = load_dataset_cache("arc_challenge_train")[:860]
    trust_seqs = build_trust_seqs(qwen.tokenizer, max_docs=128)
    nat_cache = {}
    nat_dev = evaluate_fast_dev4(qwen, net=None)
    nat_wiki = evaluate_wikitext_fidelity(qwen, net=None, nat_cache=nat_cache)
    sig = measure_sigma_h(qwen, max_docs=96, hook_site="layer_14", batch_size=8)
    mu_unit = sig["mu"] / sig["mu"].norm().clamp_min(1e-12)
    cfit_arc, arc_mc = profile_cfit_quick(qwen, arc_train, bs=32)

    # 3-seed stability on L14 for ZeroLabel, Pareto (lam=1.0), and FixW_MeanMu (1,536 params!)
    seeds = (26112801, 26112802, 26112803)
    dev_runs = {}
    best_nets = {}
    for arm, fw, lam in [
        ("L14_ZeroLabel_3072", None, 0.0),
        ("L14_Pareto_3072", None, 1.0),
        ("L14_FixW_MeanMu_1536", mu_unit, 0.0),
        ("L14_Pareto_FixW_1536", mu_unit, 1.0),
    ]:
        runs = []
        best_score, best_sd = -1e9, None
        for s in seeds:
            net = UniversalRank1(qwen.d, bound=0.45, fixed_w=fw)
            net, tr = train_module(
                qwen, arc_train, net, objective="hard_pseudo", mc_probs=arc_mc,
                hook_site="layer_14", steps=560, batch_size=4, lr=1e-3, wd=0.03,
                trust_lam=lam, trust_seqs=trust_seqs, seed=s, tag=arm,
            )
            ev = evaluate_fast_dev4(qwen, net=net, hook_site="layer_14")
            wk = evaluate_wikitext_fidelity(qwen, net=net, hook_site="layer_14", nat_cache=nat_cache)
            rec = {
                "seed": s, "n_params": tr["n_params"], "macro4": ev["macro4"], "cloze3": ev["cloze3"], "mmlu_val": ev["mmlu_val"],
                "delta_macro4_pp": (ev["macro4"] - nat_dev["macro4"]) * 100.0,
                "delta_cloze3_pp": (ev["cloze3"] - nat_dev["cloze3"]) * 100.0,
                "delta_mmlu_pp": (ev["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
                "delta_nll": wk["delta_nll"],
            }
            runs.append(rec)
            if rec["delta_macro4_pp"] > best_score:
                best_score = rec["delta_macro4_pp"]
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        dev_runs[arm] = {
            "n_params": runs[0]["n_params"],
            "delta_macro4_mean": float(np.mean([r["delta_macro4_pp"] for r in runs])),
            "delta_macro4_std": float(np.std([r["delta_macro4_pp"] for r in runs], ddof=1)),
            "delta_cloze3_mean": float(np.mean([r["delta_cloze3_pp"] for r in runs])),
            "delta_mmlu_mean": float(np.mean([r["delta_mmlu_pp"] for r in runs])),
            "delta_nll_mean": float(np.mean([r["delta_nll"] for r in runs])),
            "runs": runs,
        }
        best_nets[arm] = (fw, best_sd)
        print(
            f"  [Qwen1.5B {arm:22s}] 3-seed dMac4={dev_runs[arm]['delta_macro4_mean']:+.2f}+/-{dev_runs[arm]['delta_macro4_std']:.2f} "
            f"dClz3={dev_runs[arm]['delta_cloze3_mean']:+.2f} dMMLU={dev_runs[arm]['delta_mmlu_mean']:+.2f} dNLL={dev_runs[arm]['delta_nll_mean']:+.4f}",
            flush=True,
        )

    # Full 33,458-question Official 9-Benchmark test!
    ev_nat, hits_nat = evaluate_official7(qwen, net=None, include_extra=True, bs_cloze=32, bs_mc=48)
    off9 = {"Native": ev_nat}
    paired = {}
    for arm in ("L14_ZeroLabel_3072", "L14_Pareto_3072", "L14_FixW_MeanMu_1536"):
        fw, sd = best_nets[arm]
        net = UniversalRank1(qwen.d, bound=0.45, fixed_w=fw).to(qwen.device)
        net.load_state_dict(sd)
        net.eval()
        ev, hts = evaluate_official7(qwen, net=net, hook_site="layer_14", include_extra=True, bs_cloze=32, bs_mc=48)
        off9[arm] = ev
        paired[arm] = {t: paired_mcnemar_bootstrap(hits_nat[t], hts[t]) for t in hits_nat}
        print(
            f"  [Qwen1.5B OFFICIAL-9] {arm:22s}: Mac7={ev['accs']['macro7']*100:5.2f}% (Nat={ev_nat['accs']['macro7']*100:5.2f}%) "
            f"Mac9={ev['accs']['macro9']*100:5.2f}% | ARC-C={ev['accs']['arc_challenge']*100:5.2f} MMLU={ev['accs']['mmlu']*100:5.2f} HS={ev['accs']['hellaswag']*100:5.2f}",
            flush=True,
        )

    res = {
        "model": "Qwen/Qwen2.5-1.5B", "d": qwen.d, "cfit_arc": cfit_arc,
        "sigma_l14": {k: v for k, v in sig.items() if not isinstance(v, torch.Tensor)},
        "native_dev4": nat_dev, "native_wiki": nat_wiki,
        "dev_3seed": dev_runs, "official9": off9, "paired_vs_native": paired,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    qwen.cleanup()
    clear_hf_model_cache("Qwen2.5-1.5B")
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# PART 4B: Ouro-2.6B Full 33,458-Q Official 9-Benchmark (Including Half-Compute K=2!)
# ---------------------------------------------------------------------------
def run_part4b_ouro26b():
    out_path = RESULTS_DIR / "W4B_OURO_2P6B_OFFICIAL9.json"
    if out_path.exists():
        print("[SKIP] W4B_OURO_2P6B already exists", flush=True)
        return
    print("\n================ PART 4B: OURO-2.6B FULL 33,458-Q OFFICIAL SUITE ================", flush=True)
    t0 = time.perf_counter()
    ouro26 = OuroBackend("ByteDance/Ouro-2.6B", default_depth=4)
    arc_train = load_dataset_cache("arc_challenge_train")[:860]
    trust_seqs = build_trust_seqs(ouro26.tokenizer, max_docs=128)
    nat_cache = {}

    sig_k4 = measure_sigma_h(ouro26, max_docs=96, depth=4, batch_size=8)
    mu_k4 = sig_k4["mu"] / sig_k4["mu"].norm().clamp_min(1e-12)
    cfit_k4, mc_k4 = profile_cfit_quick(ouro26, arc_train, depth=4, bs=24)
    cfit_k2, mc_k2 = profile_cfit_quick(ouro26, arc_train, depth=2, bs=24)

    # Train 4 key controllers on Ouro-2.6B (zero human labels!):
    # 1. K=2 Half-Compute ZeroLabel 4K (trained at K=2!)
    # 2. K=4 ZeroLabel 4K (trained at K in {3, 4})
    # 3. K=4 Pareto ZeroNLL 4K (lam=2.0)
    # 4. K=4 FixW_MeanMu 2K (ONLY 2,048 params!)
    trained = {}
    for arm, d_train, d_eval, mc_src, fw, lam in [
        ("K2_ZeroLabel_4096",    [2],    2, mc_k2, None,  0.0),
        ("K4_ZeroLabel_4096",    [3, 4], 4, mc_k4, None,  0.0),
        ("K4_Pareto_4096",       [3, 4], 4, mc_k4, None,  2.0),
        ("K4_FixW_MeanMu_2048",  [3, 4], 4, mc_k4, mu_k4, 0.0),
    ]:
        net = UniversalRank1(ouro26.d, bound=0.45, fixed_w=fw)
        net, tr = train_module(
            ouro26, arc_train, net, objective="hard_pseudo", mc_probs=mc_src,
            train_depths=d_train, steps=560, batch_size=4, lr=1e-3, wd=0.03,
            trust_lam=lam, trust_seqs=trust_seqs, seed=26112801, tag=arm,
        )
        wk = evaluate_wikitext_fidelity(ouro26, net=net, depth=d_eval, nat_cache=nat_cache)
        trained[arm] = (net, d_eval, wk, tr)

    ev_nat_k2, hits_nat_k2 = evaluate_official7(ouro26, net=None, depth=2, include_extra=True, bs_cloze=24, bs_mc=32)
    ev_nat_k4, hits_nat_k4 = evaluate_official7(ouro26, net=None, depth=4, include_extra=True, bs_cloze=20, bs_mc=32)
    off9 = {"Native_K2": ev_nat_k2, "Native_K4": ev_nat_k4}
    paired_vs_k4 = {"Native_K2": {t: paired_mcnemar_bootstrap(hits_nat_k4[t], hits_nat_k2[t]) for t in hits_nat_k4}}
    wikitext_res = {}

    for arm, (net, d_eval, wk, tr) in trained.items():
        ev, hts = evaluate_official7(ouro26, net=net, depth=d_eval, include_extra=True, bs_cloze=20, bs_mc=32)
        off9[arm] = ev
        wikitext_res[arm] = wk
        paired_vs_k4[arm] = {t: paired_mcnemar_bootstrap(hits_nat_k4[t], hts[t]) for t in hits_nat_k4}
        print(
            f"  [Ouro-2.6B OFFICIAL-9] {arm:20s} (K={d_eval}): Mac7={ev['accs']['macro7']*100:5.2f}% "
            f"(vs NatK4={ev_nat_k4['accs']['macro7']*100:5.2f}%, d={(ev['accs']['macro7']-ev_nat_k4['accs']['macro7'])*100:+.2f} pp) | "
            f"ARC-C={ev['accs']['arc_challenge']*100:5.2f} MMLU={ev['accs']['mmlu']*100:5.2f} HS={ev['accs']['hellaswag']*100:5.2f} dNLL={wk['delta_nll']:+.4f}",
            flush=True,
        )

    res = {
        "model": "ByteDance/Ouro-2.6B", "d": ouro26.d,
        "cfit_k4": cfit_k4, "cfit_k2": cfit_k2,
        "sigma_k4": {k: v for k, v in sig_k4.items() if not isinstance(v, torch.Tensor)},
        "official9": off9, "wikitext": wikitext_res, "paired_vs_native_k4": paired_vs_k4,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    ouro26.cleanup()
    clear_hf_model_cache("Ouro-2.6B")
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# PART 4C & 4D: Generic 7B / 8B Non-Recurrent Scale Suite (Qwen2.5-7B & Llama-3.1-8B!)
# ---------------------------------------------------------------------------
def run_large_causal_suite(repo_id: str, out_name: str, sites: list, mid_site: str, bs_cloze: int = 16, bs_mc: int = 24):
    out_path = RESULTS_DIR / out_name
    if out_path.exists():
        print(f"[SKIP] {out_name} already exists", flush=True)
        return
    print(f"\n================ LARGE-SCALE SUITE: {repo_id} (mid={mid_site}) ================", flush=True)
    t0 = time.perf_counter()
    try:
        backend = CausalLMBackend(repo_id, default_site=mid_site)
    except Exception as e:
        print(f"  [SKIP {repo_id}] failed to load: {e}", flush=True)
        save_json(out_path, {"repo_id": repo_id, "error": str(e)})
        return

    print(f"  Loaded {repo_id} | d={backend.d} | L={backend.n_layers} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    arc_train = load_dataset_cache("arc_challenge_train")[:860]
    arc_test = load_dataset_cache("arc_challenge_test")
    med_train = load_dataset_cache("medmcqa_train")[:512]
    trust_seqs = build_trust_seqs(backend.tokenizer, max_docs=128)
    nat_cache = {}

    nat_dev = evaluate_fast_dev4(backend, net=None, bs_cloze=bs_cloze, bs_mc=bs_mc)
    nat_wiki = evaluate_wikitext_fidelity(backend, net=None, max_docs=64, batch_size=4, nat_cache=nat_cache)
    cfit_arc, arc_mc = profile_cfit_quick(backend, arc_train, bs=bs_mc)
    cfit_med, med_mc = profile_cfit_quick(backend, med_train, bs=bs_mc)
    print(
        f"  [{repo_id}] Native Dev4={nat_dev['macro4']*100:.2f}% (Clz3={nat_dev['cloze3']*100:.2f}%, MMLU={nat_dev['mmlu_val']*100:.2f}%) | "
        f"ARC MC-Clz={cfit_arc['mc_minus_cloze_pp']:+.2f}pp (R3={cfit_arc['regime3_frac']*100:.1f}%, R2={cfit_arc['regime2_frac']*100:.1f}%) | "
        f"MedMCQA R2={cfit_med['regime2_frac']*100:.1f}%",
        flush=True,
    )

    # 1. Layer Depth Sweep: Anisotropy + Prop 1 Jacobian Rank Expansion + ZeroLabel Training
    depth_sweep = {}
    mu_by_site = {}
    for site in sites:
        sig = measure_sigma_h(backend, max_docs=64, hook_site=site, batch_size=4)
        mu_u = sig["mu"] / sig["mu"].norm().clamp_min(1e-12)
        mu_by_site[site] = mu_u
        jac = measure_causal_jacobian_rank(backend, site, mu_u, arc_test)
        net = UniversalRank1(backend.d, bound=0.45, fixed_w=None)
        net, tr = train_module(
            backend, arc_train, net, objective="hard_pseudo", mc_probs=arc_mc,
            hook_site=site, steps=480, batch_size=4, lr=1e-3, wd=0.03, seed=26112801, tag=f"{site}_ZL",
        )
        ev = evaluate_fast_dev4(backend, net=net, hook_site=site, bs_cloze=bs_cloze, bs_mc=bs_mc)
        wk = evaluate_wikitext_fidelity(backend, net=net, hook_site=site, max_docs=64, batch_size=4, nat_cache=nat_cache)
        depth_sweep[site] = {
            "sigma": {k: v for k, v in sig.items() if not isinstance(v, torch.Tensor)},
            "jacobian_rank": jac,
            "n_params": tr["n_params"],
            "dev4": ev,
            "delta_macro4_pp": (ev["macro4"] - nat_dev["macro4"]) * 100.0,
            "delta_cloze3_pp": (ev["cloze3"] - nat_dev["cloze3"]) * 100.0,
            "delta_mmlu_pp": (ev["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
            "wikitext": wk,
        }
        print(
            f"  [Depth {site:9s}] mu_E={sig['mu_energy_frac']*100:4.1f}% JacEffRank={jac['out']['effective_rank']:5.1f} | "
            f"dMac4={depth_sweep[site]['delta_macro4_pp']:+.2f} dClz3={depth_sweep[site]['delta_cloze3_pp']:+.2f} "
            f"dMMLU={depth_sweep[site]['delta_mmlu_pp']:+.2f} dNLL={wk['delta_nll']:+.4f}",
            flush=True,
        )
        if site == mid_site:
            mid_zl_net = net
        else:
            del net
            torch.cuda.empty_cache()

    # 2. Controlled Mechanism Arms at mid_site: Pareto (lam=1.0), FixW_MeanMu (d params!), HumanGold, MedMCQA Regime-II check
    mu_mid = mu_by_site[mid_site]
    mech_arms = {}
    official_candidates = {"Mid_ZeroLabel": mid_zl_net}
    for arm, src_items, src_mc, obj, fw, lam in [
        ("Mid_Pareto_lam1",    arc_train, arc_mc, "hard_pseudo", None,   1.0),
        ("Mid_FixW_MeanMu",    arc_train, arc_mc, "hard_pseudo", mu_mid, 0.0),
        ("Mid_HumanGold",      arc_train, arc_mc, "human_gold",  None,   0.0),
        ("MedMCQA_HumanGold",  med_train, med_mc, "human_gold",  None,   0.0),
        ("MedMCQA_ZeroLabel",  med_train, med_mc, "hard_pseudo", None,   0.0),
    ]:
        net = UniversalRank1(backend.d, bound=0.45, fixed_w=fw)
        net, tr = train_module(
            backend, src_items, net, objective=obj, mc_probs=src_mc,
            hook_site=mid_site, steps=480, batch_size=4, lr=1e-3, wd=0.03,
            trust_lam=lam, trust_seqs=trust_seqs, seed=26112801, tag=arm,
        )
        ev = evaluate_fast_dev4(backend, net=net, hook_site=mid_site, bs_cloze=bs_cloze, bs_mc=bs_mc)
        wk = evaluate_wikitext_fidelity(backend, net=net, hook_site=mid_site, max_docs=64, batch_size=4, nat_cache=nat_cache)
        mech_arms[arm] = {
            "n_params": tr["n_params"], "dev4": ev,
            "delta_macro4_pp": (ev["macro4"] - nat_dev["macro4"]) * 100.0,
            "delta_cloze3_pp": (ev["cloze3"] - nat_dev["cloze3"]) * 100.0,
            "delta_mmlu_pp": (ev["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
            "wikitext": wk,
        }
        print(
            f"  [Arm {arm:18s}] p={tr['n_params']:4d} | dMac4={mech_arms[arm]['delta_macro4_pp']:+.2f} "
            f"dClz3={mech_arms[arm]['delta_cloze3_pp']:+.2f} dMMLU={mech_arms[arm]['delta_mmlu_pp']:+.2f} dNLL={wk['delta_nll']:+.4f}",
            flush=True,
        )
        if arm in ("Mid_Pareto_lam1", "Mid_FixW_MeanMu"):
            official_candidates[arm] = net
        else:
            del net
            torch.cuda.empty_cache()

    # 2B. Prop 3 at 7B/8B Scale: Zero-Retraining Closed-Form Post-Hoc Fisher Orthogonal Projection on Mid_ZeroLabel!
    print(f"  Running Prop 3 Zero-Retraining Fisher Orthogonal Projection on {repo_id} ({mid_site})...", flush=True)
    u0, w0 = mid_zl_net.get_u_w()
    u0_eff = (u0 * w0.norm()).to(backend.device)
    probe_f = UniversalRank1(backend.d, bound=0.45, fixed_w=w0).to(backend.device)
    f_docs = load_dataset_cache("wikitext_fit")[:96]
    f_chunks = []
    for dt in f_docs:
        ids_d = backend.tokenizer.encode(dt, add_special_tokens=False)
        for off in range(0, min(len(ids_d) - 48, 128), 64):
            f_chunks.append(ids_d[off:off + 64])
            if len(f_chunks) >= 160:
                break
        if len(f_chunks) >= 160:
            break
    g_list = []
    for alpha_pt in (0.0, 0.5):
        for seq in f_chunks:
            with torch.no_grad():
                probe_f.u.copy_(alpha_pt * u0_eff)
            probe_f.u.grad = None
            ids = torch.tensor([seq], dtype=torch.long, device=backend.device)
            attn = torch.ones_like(ids)
            r_v = torch.zeros(len(seq) - 1, dtype=torch.long, device=backend.device)
            p_v = torch.arange(len(seq) - 1, dtype=torch.long, device=backend.device)
            y_v = ids[0, 1:]
            with torch.enable_grad():
                z = backend.forward_logits(ids, attn, net=probe_f, hook_site=mid_site, select_positions=(r_v, p_v))
                loss = torch.nn.functional.cross_entropy(z, y_v)
                loss.backward()
            g_list.append(probe_f.u.grad.detach().float().cpu())
    G_f = torch.stack(g_list, dim=0).double()
    F_mat = (G_f.T @ G_f) / len(g_list)
    ev_f, V_f = torch.linalg.eigh((F_mat + F_mat.T) * 0.5)
    ev_f = ev_f.clamp_min(0.0).flip(0)
    V_f = V_f.flip(1)
    u0_d = (u0 * w0.norm()).double()
    posthoc_7b = []
    best_ph_u, best_ph_score = None, -1e9
    for k_rm in (0, 8, 32, 64, 128):
        u_k = u0_d.clone() if k_rm == 0 else (u0_d - V_f[:, :k_rm] @ (V_f[:, :k_rm].T @ u0_d))
        nk = UniversalRank1(backend.d, bound=0.45, fixed_w=w0).to(backend.device)
        with torch.no_grad():
            nk.u.copy_(u_k.float().to(backend.device))
        ev_k = evaluate_fast_dev4(backend, net=nk, hook_site=mid_site, bs_cloze=bs_cloze, bs_mc=bs_mc)
        wk_k = evaluate_wikitext_fidelity(backend, net=nk, hook_site=mid_site, max_docs=64, batch_size=4, nat_cache=nat_cache)
        rk = {
            "k_removed": k_rm, "norm_retained": float(u_k.norm() / u0_d.norm()),
            "delta_macro4_pp": (ev_k["macro4"] - nat_dev["macro4"]) * 100.0,
            "delta_cloze3_pp": (ev_k["cloze3"] - nat_dev["cloze3"]) * 100.0,
            "delta_mmlu_pp": (ev_k["mmlu_val"] - nat_dev["mmlu_val"]) * 100.0,
            "delta_nll": wk_k["delta_nll"],
        }
        posthoc_7b.append(rk)
        print(f"  [7B PostHoc k={k_rm:3d}] dMac4={rk['delta_macro4_pp']:+.2f} dClz3={rk['delta_cloze3_pp']:+.2f} dMMLU={rk['delta_mmlu_pp']:+.2f} dNLL={rk['delta_nll']:+.4f}", flush=True)
        if k_rm > 0 and rk["delta_nll"] <= 0.015 and rk["delta_macro4_pp"] > best_ph_score:
            best_ph_score = rk["delta_macro4_pp"]
            best_ph_u = u_k.clone()
    if best_ph_u is not None:
        n_ph = UniversalRank1(backend.d, bound=0.45, fixed_w=w0).to(backend.device)
        with torch.no_grad():
            n_ph.u.copy_(best_ph_u.float().to(backend.device))
        official_candidates["Mid_PostHoc_FisherOrth"] = n_ph

    # 3. FULL 33,458-Question Official 9-Benchmark Verification at 7B/8B scale!
    print(f"  Running FULL 33,458-Q Official 9-Benchmark Suite on {repo_id}...", flush=True)
    ev_nat, hits_nat = evaluate_official7(backend, net=None, include_extra=True, bs_cloze=bs_cloze, bs_mc=bs_mc)
    off9 = {"Native": ev_nat}
    paired = {}
    for arm, net in official_candidates.items():
        ev, hts = evaluate_official7(backend, net=net, hook_site=mid_site, include_extra=True, bs_cloze=bs_cloze, bs_mc=bs_mc)
        off9[arm] = ev
        paired[arm] = {t: paired_mcnemar_bootstrap(hits_nat[t], hts[t]) for t in hits_nat}
        print(
            f"  [{repo_id} OFFICIAL-9] {arm:16s}: Mac7={ev['accs']['macro7']*100:5.2f}% "
            f"(Nat={ev_nat['accs']['macro7']*100:5.2f}%, d={(ev['accs']['macro7']-ev_nat['accs']['macro7'])*100:+.2f} pp) | "
            f"Mac9={ev['accs']['macro9']*100:5.2f}% | ARC-C={ev['accs']['arc_challenge']*100:5.2f} "
            f"MMLU={ev['accs']['mmlu']*100:5.2f} HS={ev['accs']['hellaswag']*100:5.2f}",
            flush=True,
        )

    res = {
        "repo_id": repo_id, "d": backend.d, "n_layers": backend.n_layers, "mid_site": mid_site,
        "param_fraction_2d": (2 * backend.d) / sum(p.numel() for p in backend.model.parameters()),
        "cfit_arc": cfit_arc, "cfit_medmcqa": cfit_med,
        "native_dev4": nat_dev, "native_wiki": nat_wiki,
        "depth_sweep": depth_sweep, "mech_arms": mech_arms,
        "posthoc_fisher_7b": posthoc_7b,
        "official9": off9, "paired_vs_native": paired,
        "seconds": time.perf_counter() - t0,
    }
    save_json(out_path, res)
    backend.cleanup()
    clear_hf_model_cache(repo_id.split("/")[-1])
    print(f"[SAVED] {out_path} in {res['seconds']:.1f}s", flush=True)


def main():
    t_all = time.perf_counter()
    run_part4a_qwen15b()
    run_part4b_ouro26b()
    run_large_causal_suite(
        "Qwen/Qwen2.5-7B", "W4C_QWEN25_7B_OFFICIAL9.json",
        sites=["layer_07", "layer_14", "layer_21", "post_norm"], mid_site="layer_14",
        bs_cloze=16, bs_mc=24,
    )
    run_large_causal_suite(
        "NousResearch/Meta-Llama-3.1-8B", "W4D_LLAMA31_8B_OFFICIAL9.json",
        sites=["layer_08", "layer_16", "layer_24", "post_norm"], mid_site="layer_16",
        bs_cloze=16, bs_mc=24,
    )
    print(f"\nALL_WAVE4_SCALING_COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
