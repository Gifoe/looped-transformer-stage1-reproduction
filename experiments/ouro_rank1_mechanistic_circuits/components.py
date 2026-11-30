"""Identify and causally replace exact native MLP neurons and query heads."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from circuits import BEST, PARETO, SEED, BatchRun, describe, margins, objective, packed, read, reuse_batch, save, status
from temporal import Ouro, controls


KINDS = ("neuron", "head")
CLASSES = ("all", "rescued", "damaged", "stable_correct", "stable_wrong")
FIELDS = ("native_mean", "best_mean", "pareto_mean", "mean_abs_delta", "mean_output_norm",
          "mean_attribution", "mean_abs_attribution", "best_minus_pareto_abs")
SIZES = ((1, 1), (16, 4), (64, 16), (256, 32), (1024, 32))
CORE = ("arc_c", "csqa", "qasc", "mmlu_content", "wiki103")


class LateSuffix:
    """Replay the exact last native shared loop with the original input positions."""
    def __init__(self, model, pack, depth=4):
        self.basis = BatchRun(model, pack, depth)
        self.core = model.core
        self.model = model
        self.loop, self.depth = depth, depth
        self.head_width = self.basis.head_width
        self.eligible = self.basis.attention.bool().nonzero(as_tuple=True)

    def receiving_states(self, operators):
        captured = {}
        count = 0
        def record(_, args):
            nonlocal count
            count += 1
            if count == self.depth-1:
                captured["h"] = args[0]
        handle = self.core.norm.register_forward_pre_hook(record)
        try:
            native, _, _ = self.basis.run()
        finally:
            handle.remove()
        h = captured["h"]
        mask = self.basis.write_index
        with torch.no_grad():
            states = {"native": self.core.norm(h)}
            for name, op in operators.items():
                edited = (h[mask].float()+op.delta(h[mask])).to(h.dtype)
                states[name] = self.core.norm(h.index_put(mask, edited))
        return native, states, h

    def forward(self, state, visitor=None, component_taps=None, snapshot_layer=None, layer_edits=None):
        old = self.core.total_ut_steps
        self.core.total_ut_steps = 1
        def pre(layer, kind):
            def f(_, args):
                ans = visitor((layer,kind), args[0])
                if ans is not None:
                    return (ans,*args[1:])
            return f
        try:
            with ExitStack() as stack:
                def install(handle):
                    stack.callback(handle.remove)
                for lid, layer in enumerate(self.core.layers, 1):
                    if visitor is not None:
                        install(layer.self_attn.o_proj.register_forward_pre_hook(pre(lid, "head")))
                        install(layer.mlp.down_proj.register_forward_pre_hook(pre(lid, "neuron")))
                    if component_taps is not None and lid in component_taps:
                        tap = component_taps[lid]
                        install(layer.self_attn.register_forward_pre_hook(tap.begin, with_kwargs=True))
                        for key in ("q", "k", "v"):
                            install(getattr(layer.self_attn, f"{key}_proj").register_forward_hook(tap.project(key)))
                        install(layer.self_attn.o_proj.register_forward_pre_hook(tap.output))
                    if snapshot_layer is not None and lid in snapshot_layer:
                        def collect(_, args, output, layer_id=lid):
                            snapshot_layer[layer_id] = output.detach()
                        install(layer.register_forward_hook(collect))
                    if layer_edits is not None and lid in layer_edits:
                        def change(_, args, output, layer_id=lid):
                            return layer_edits[layer_id](output)
                        install(layer.register_forward_hook(change))
                final, states, _ = self.core(inputs_embeds=state, attention_mask=self.basis.attention, use_cache=False)
                if len(states) != 1:
                    raise ValueError("Ouro late suffix did not run exactly one shared loop")
                return self.model.model.lm_head(final.last_hidden_state[self.basis.reads]).float()
        finally:
            self.core.total_ut_steps = old


def capture(suffix, state, pack, rows, task, grad):
    acts, gradients = {}, {}
    def visit(key, value):
        acts[key] = value[suffix.eligible].detach()
        if grad:
            def retain(g):
                gradients[key] = g[suffix.eligible].detach()
            value.register_hook(retain)
    if not grad:
        with torch.no_grad():
            return suffix.forward(state, visit).detach(), acts, gradients, None
    with torch.enable_grad():
        state = state.detach().requires_grad_(True)
        z = suffix.forward(state, visit)
        scores, nll = objective(z, pack, rows, task)
        loss = nll.sum() if scores is None else margins(scores, rows).sum()
        loss.backward()
    grad_input = state.grad[suffix.basis.write_index].detach().float()
    return z.detach(), acts, gradients, grad_input


def output_norms(model):
    result = {}
    for layer, block in enumerate(model.core.layers, 1):
        result[layer,"neuron"] = block.mlp.down_proj.weight.detach().float().norm(dim=0)
        head_dim = block.self_attn.head_dim
        w = block.self_attn.o_proj.weight.detach().float().reshape(2048,-1,head_dim).permute(1,0,2)
        result[layer,"head"] = w.transpose(-1,-2) @ w
    return result


def matrix_rows(values, weight, kind):
    base, edited, pareto, g0, g1 = (v.float() for v in values)
    delta = edited - base
    attr = (g0 + g1) * .5 * delta
    if kind == "neuron":
        return torch.stack((base, edited, pareto, delta.abs(), delta.abs()*weight, attr, attr.abs(),
                            (edited-pareto).abs()))
    shape = (len(base), weight.shape[0], weight.shape[1])
    d = delta.reshape(shape)
    output = torch.einsum("bhi,hij,bhj->bh", d, weight, d).clamp_min(0.).sqrt()
    return torch.stack((base.reshape(shape).norm(dim=-1), edited.reshape(shape).norm(dim=-1),
                        pareto.reshape(shape).norm(dim=-1), d.norm(dim=-1), output,
                        attr.reshape(shape).sum(-1), attr.reshape(shape).sum(-1).abs(),
                        (edited-pareto).reshape(shape).norm(dim=-1)))


def token_to_item(pack, suffix, rows):
    if pack["groups"]:
        groups = pack["groups"]
    else:
        groups = [1]*len(rows)
    sequence_items = torch.repeat_interleave(
        torch.arange(len(rows), device=suffix.model.device), torch.tensor(groups, device=suffix.model.device))
    return sequence_items[suffix.eligible[0]]


def atomic_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    torch.save(value, temp)
    temp.replace(path)


def discover(args, model):
    limit = args.output/"m2"
    operators = controls(args.v6/"weights", model.device)
    norms = output_norms(model)
    for task in args.task:
        rows = read(args.output/"panels"/"discovery"/f"{task}.json")
        target = limit/task
        if (target/"ATLAS.pt").exists():
            continue
        sums, counts, measures, case_rows = {}, dict.fromkeys(CLASSES, 0), [], []
        for start in range(0,len(rows),args.batch):
            batch = rows[start:start+args.batch]
            pack = packed(model,batch,task,"full")
            suffix = LateSuffix(model,pack,depth=args.depth)
            zfull, states, h = suffix.receiving_states({BEST:operators[BEST],PARETO:operators[PARETO]})
            z0,a0,g0,j0 = capture(suffix,states["native"],pack,batch,task,grad=True)
            z1,a1,g1,j1 = capture(suffix,states[BEST],pack,batch,task,grad=True)
            zp,ap,_,_ = capture(suffix,states[PARETO],pack,batch,task,grad=False)
            parity = float((z0-zfull).abs().max())
            if parity != 0.:
                raise ValueError(f"Late-suffix logits differ from native unrolling at {task}/{start}: {parity:g}")
            b, a = describe(z0,pack,batch,task), describe(z1,pack,batch,task)
            p = describe(zp,pack,batch,task)
            groups = [status(x,y) for x,y in zip(b,a,strict=True)] if task != "wiki103" else ["all"]*len(batch)
            token_item = token_to_item(pack,suffix,batch)
            mask = {"all":torch.ones(len(token_item),device=model.device,dtype=torch.bool)}
            category_ids = torch.tensor([CLASSES.index(g) for g in groups],device=model.device)
            for cat in CLASSES[1:]:
                mask[cat] = category_ids[token_item] == CLASSES.index(cat)
            for cat, chosen in mask.items():
                counts[cat] += int(chosen.sum())
            for key in a0:
                matrix = matrix_rows((a0[key],a1[key],ap[key],g0[key],g1[key]), norms[key], key[1])
                # Rows are fixed physical components. Token positions are kept in
                # the representative token-level archive and not mixed across loops.
                total = torch.stack([matrix[:, chosen].sum(1) for chosen in mask.values()]).cpu()
                sums[key] = sums.get(key,torch.zeros_like(total))+total
            if start == 0:
                audit_index=torch.linspace(0,len(token_item)-1,steps=min(48,len(token_item)),
                                           device=model.device).long()
                observations = {"loop":args.depth,"layers":[4,8,12,16,20,24],
                                "token_ids":suffix.basis.ids[suffix.eligible][audit_index].cpu(),
                                "token_positions":suffix.eligible[1][audit_index].cpu(),
                                "example_index":token_item[audit_index].cpu(),
                                "sample_ids":[r["id"] for r in batch],
                                "data":{f"{l:02d}/{k}": {tag: v[l,k][audit_index].cpu() for tag,v in
                                        (("native",a0),("best",a1),("pareto",ap),("g_native",g0),("g_best",g1))}
                                        for l in (4,8,12,16,20,24) for k in KINDS}}
                atomic_torch(target/"TOKEN_ATLAS_REPRESENTATIVE.pt",observations)
            written = states[BEST][suffix.basis.write_index].float()-states["native"][suffix.basis.write_index].float()
            for w, di, dj in zip(written,j0,j1,strict=True):
                measures.append([float(w.norm()),float(di.norm()),float(dj.norm()),float(di@w),float(dj@w)])
            for native,best,pareto,group in zip(b,a,p,groups,strict=True):
                case_rows.append({"id":native["id"],"class":group,"native":native,"best":best,"pareto":pareto})
            if start%32==0:
                print("M2_PROGRESS",task,start+len(batch),len(rows),flush=True)
        denom = torch.tensor(list(counts.values()),dtype=torch.float32).clamp_min(1).view(-1,1,1)
        averaged = {f"{layer:02d}/{kind}":v/denom for (layer,kind),v in sums.items()}
        atomic_torch(target/"ATLAS.pt",{"model":args.model.name,"loop":args.depth,"fields":FIELDS,
                     "subgroups":CLASSES,"tokens_by_subgroup":counts,"components":averaged,
                     "position_scope":"all nonpadding activation positions"})
        save(target/"DISCOVERY_ROWS.json",{"rows":case_rows,"post_norm_full_task_gradients":measures})
        print("M2_ATLAS_COMPLETE",task,len(rows),flush=True)
    select(args)


def basis(source, kind):
    out = []
    for key, layers in source.items():
        layer, family = key.split("/")
        if family == kind:
            out.extend([[int(layer),ix] for ix in range(layers.shape[-1])])
    return out


def flatten_atlas(source, kind, fld, subgroup=0):
    index=FIELDS.index(fld)
    return np.concatenate([comp[subgroup,index].numpy() for key,comp in source.items() if key.endswith("/"+kind)])


def match_random(chosen, score, places, rng):
    blocked=set(chosen)
    by_layer={}
    for ix, (layer, _) in enumerate(places):
        by_layer.setdefault(layer, []).append(ix)
    picked=[]
    for index in chosen:
        layer=places[index][0]
        candidates=np.asarray([j for j in by_layer[layer] if j not in blocked])
        if not len(candidates):
            raise ValueError("Cannot pick matched same-layer random component")
        near=np.argsort(np.abs(np.log1p(score[candidates])-np.log1p(score[index])))[:min(16,len(candidates))]
        result=int(candidates[rng.choice(near)])
        blocked.add(result)
        picked.append(result)
    return picked


def select(args):
    root=args.output/"m2"
    atlases={task:torch.load(root/task/"ATLAS.pt",map_location="cpu",weights_only=True)["components"] for task in args.task}
    nonwiki=[t for t in args.task if t!="wiki103"]
    if not nonwiki or "wiki103" not in atlases:
        raise ValueError("Component selection requires both candidate tasks and WikiText")
    rng=np.random.default_rng(SEED)
    pools={}
    for kind in KINDS:
        placements=basis(atlases[nonwiki[0]],kind)
        vector=lambda name,field,group=0:flatten_atlas(atlases[name],kind,field,group)
        mag=np.mean([vector(t,"mean_abs_delta") for t in nonwiki],0)
        norm=np.mean([vector(t,"mean_output_norm") for t in nonwiki],0)
        effect=np.mean([vector(t,"mean_attribution") for t in nonwiki],0)
        rescue=np.mean([vector(t,"mean_attribution",CLASSES.index("rescued")) for t in nonwiki],0)
        damage=-np.mean([vector(t,"mean_attribution",CLASSES.index("damaged")) for t in nonwiki],0)
        wiki_harm=vector("wiki103","mean_attribution")
        maximum=max(a[0 if kind=="neuron" else 1] for a in SIZES)
        signs={"benefit":effect,"rescued":rescue,"damaged":damage,"wiki_harm":wiki_harm,"activation":mag,"output_norm":norm,
               "best_pareto":np.mean([vector(t,"best_minus_pareto_abs") for t in args.task],0)}
        top={key:np.argsort(-values,kind="stable")[:maximum].tolist() for key,values in signs.items()}
        if kind=="head":
            # Leave room for an equally sized disjoint control within each layer.
            available=sum(layer==1 for layer,_ in placements)//2
            candidate=[]
            by_layer={}
            for i in np.argsort(-effect,kind="stable"):
                layer=placements[i][0]
                count=by_layer.get(layer,0)
                if count<available:
                    candidate.append(int(i))
                    by_layer[layer]=count+1
                if len(candidate)==maximum:
                    break
            top["benefit_unrestricted"]=top["benefit"]
            top["benefit"]=candidate
        # Separate matched controls at each size so the comparison cannot inherit
        # a layer imbalance when the selected set grows.
        for pair in SIZES:
            n=pair[0 if kind=="neuron" else 1]
            top[f"matched_{n}"]=match_random(top["benefit"][:n],norm,placements,rng)
        pools[kind]={key:[{"layer":placements[i][0],"index":placements[i][1],
                           "task_attribution":float(effect[i]),"wiki_nll_attribution":float(wiki_harm[i]),
                           "output_delta_norm":float(norm[i])} for i in indices] for key,indices in top.items()}
    data={"status":"frozen_before_confirmation", "loop":args.depth,"depth":args.depth,
          "discovery_tasks":args.task,"cohorts":"COHORTS.json","sets":pools,"sizes":SIZES}
    lock=root/"COMPONENT_SELECTION_LOCK.json"
    if lock.exists() and read(lock)!=json_normalize(data):
        raise ValueError("The component selection already froze")
    save(lock,data)
    save(root/"BENEFICIAL_COMPONENTS.json", {k:v["benefit"] for k,v in pools.items()})
    save(root/"HARMFUL_COMPONENTS.json", {k:{name:v[name] for name in ("damaged","wiki_harm")} for k,v in pools.items()})
    save(root/"BEST_PARETO_COMPONENT_DIFFERENCE.json", {k:v["best_pareto"] for k,v in pools.items()})


def json_normalize(value):
    import json
    return json.loads(json.dumps(value))


def chosen_arms(selection):
    sets=selection["sets"]
    def join(name,n,h):
        return [(kind, z["layer"], z["index"]) for kind, count in zip(KINDS,(n,h),strict=True)
                for z in sets[kind][name if name!="matched" else f"matched_{count}"][:count]]
    out={}
    for n,h in SIZES:
        out[f"benefit_n{n}_h{h}"]=join("benefit",n,h)
        out[f"matched_n{n}_h{h}"]=join("matched",n,h)
    for name in ("activation","output_norm","rescued","damaged","wiki_harm","best_pareto"):
        out[f"{name}_n64_h16"]=join(name,64,16)
    out["benefit_neuron_1"]=join("benefit",1,0)
    out["benefit_head_1"]=join("benefit",0,1)
    out["benefit_neurons_64"]=join("benefit",64,0)
    out["benefit_heads_16"]=join("benefit",0,16)
    return out


def donor_capture(suffix,state):
    donors={}
    def visit(key,tensor):
        donors[key]=tensor[suffix.eligible].detach()
    result=suffix.forward(state,visit)
    return result,donors


def replace_visitor(suffix,group,donors):
    sites={}
    for kind,layer,index in group:
        cols=(range(index*suffix.head_width,(index+1)*suffix.head_width) if kind=="head" else [index])
        sites.setdefault((layer,kind),[]).extend(cols)
    sites={key:torch.tensor(indices,device=suffix.model.device) for key,indices in sites.items()}
    p,q=suffix.eligible
    def visitor(key,value):
        if key not in sites:
            return None
        idx=sites[key]
        donor=donors[key].index_select(-1,idx)
        return value.index_put((p[:,None],q[:,None],idx[None,:]),donor)
    return visitor


@torch.inference_mode()
def patch(args,model):
    lock=read(args.output/"m2"/"COMPONENT_SELECTION_LOCK.json")
    if lock["depth"]!=args.depth:
        raise ValueError("Confirm frozen components at the registered depth")
    groups=chosen_arms(lock)
    op=controls(args.v6/"weights",model.device)[BEST]
    folder_name="m3_full" if args.confirmation=="full_confirmation" else "m3"
    for task in args.task:
        rows=read(args.output/"panels"/args.confirmation/f"{task}.json")
        for start in range(0,len(rows),args.batch):
            out=args.output/folder_name/task/f"batch_{start:06d}.json"
            batch=rows[start:start+args.batch]
            if out.exists():
                if read(out)["ids"]!=[r["id"] for r in batch]:
                    raise ValueError("M3 confirmation identity changed")
                continue
            if args.confirmation=="full_confirmation" and start<256 and reuse_batch(
                    args.output/"m3"/task/out.name,out,batch):
                continue
            pack=packed(model,batch,task,"full")
            suffix=LateSuffix(model,pack,depth=args.depth)
            zfull, states, _=suffix.receiving_states({BEST:op})
            zb,db=donor_capture(suffix,states["native"])
            za,da=donor_capture(suffix,states[BEST])
            if not torch.equal(zb,zfull):
                raise ValueError(f"M3 Native suffix mismatch at {task}/{start}")
            logp=zb.log_softmax(-1) if task=="wiki103" else None
            native=describe(zb,pack,batch,task,logp)
            best=describe(za,pack,batch,task,logp)
            results={}
            for name,cells in groups.items():
                rb=suffix.forward(states["native"],replace_visitor(suffix,cells,da))
                ra=suffix.forward(states[BEST],replace_visitor(suffix,cells,db))
                results[name]={"sufficiency":describe(rb,pack,batch,task,logp),
                               "necessity":describe(ra,pack,batch,task,logp)}
            save(out,{"ids":[r["id"] for r in batch],"native":native,"best":best,"arms":results})
        print("M3_CONFIRMATION_COMPLETE",task,len(rows),flush=True)


def run(args):
    torch.manual_seed(SEED)
    gpu_start = time.perf_counter()
    model=Ouro(args.model)
    (discover if args.phase=="discover" else patch)(args,model)
    phase="m2" if args.phase=="discover" else ("m3_full" if args.confirmation=="full_confirmation" else "m3")
    save(args.output/phase/"GPU_RUN.json",
         {"phase":args.phase,"wall_gpu_reserved_seconds":time.perf_counter()-gpu_start,
          "gpu":torch.cuda.get_device_name(),"tasks":args.task,"depth":args.depth,"batch":args.batch})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",choices=("discover","patch"),required=True)
    for name in ("model","v6","previous","output"):
        ap.add_argument(f"--{name}",type=Path,required=True)
    ap.add_argument("--task",action="append")
    ap.add_argument("--depth",type=int,default=4)
    ap.add_argument("--confirmation",choices=("confirmation","full_confirmation"),default="confirmation")
    ap.add_argument("--batch",type=int,default=4)
    args=ap.parse_args()
    args.task=args.task or list(CORE)
    run(args)
