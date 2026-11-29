"""Measure projected Jacobian products along the actual Ouro residual trajectory."""
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from e1_atlas import TASKS, atomic, by_seq, json_read, make_pack, write_dose


READOUTS=("utility","fisher_projection","hidden_projection")
DOSES=(.0625,.125)


def signs(n,device,seed):
    g=torch.Generator(device=device).manual_seed(seed)
    return torch.randint(0,2,(n,),generator=g,device=device,dtype=torch.float32)*2.-1.


def utility(z,pack,item,task):
    if task=="mmlu":
        options=z[0,pack["letters"][:len(item["options"])]]
        return F.log_softmax(options,-1)[item["gold"]]
    lp=F.log_softmax(z,-1).gather(-1,pack["targets"][:,None]).squeeze(-1)
    if task=="wiki":
        return lp.mean()
    options=16.*by_seq(lp,pack["observed_rows"],pack["n_sequences"])/pack["chars"]
    return F.log_softmax(options,-1)[item["gold"]]


def comparison(model,task,item,k,sites,op):
    pack=make_pack([item],task,model)
    with torch.enable_grad():
        alpha=torch.zeros(len(sites),device=model.device,requires_grad=True)
        schedule={site:alpha[i] for i,site in enumerate(sites)}
        base,hidden,_=model.forward(*pack["input"],k,schedule,op,return_hidden=True)
        p=F.softmax(base.detach(),dim=-1)
        xi=signs(base.shape[-1],model.device,42)/(base.shape[-1]**.5)
        fisher=p.sqrt()*xi
        fisher=fisher-p*fisher.sum(-1,keepdim=True)
        axis=signs(hidden.shape[-1],model.device,43)/(hidden.shape[-1]**.5)

        def values(z,h):
            return torch.stack((utility(z,pack,item,task),(fisher*z).sum(-1).mean(),(h.float()@axis).mean()))

        origin=values(base,hidden)
        jac=torch.stack([torch.autograd.grad(origin[i],alpha,retain_graph=i!=len(READOUTS)-1)[0]
                         for i in range(len(READOUTS))])
        anchor=origin.detach()
    del origin,base,hidden
    cases=[]
    with torch.no_grad():
        z0,h0,_=model.forward(*pack["input"],k,return_hidden=True)
        native=values(z0,h0)
        anchor_gap=(native-anchor).abs().tolist()
        del z0,h0
        for dose in DOSES:
            for sign in (1.,-1.):
                terminal={sites[0]:dose,sites[1]:sign*dose}
                a=jac.new_tensor([terminal.get(s,0.) for s in sites])
                z,h,receipts=model.forward(*pack["input"],k,terminal,op,return_hidden=True)
                observed=values(z,h)-native
                estimate=jac@a
                measured,_=write_dose(sum(r["ratio"] for r in receipts.values()),pack)
                cases.append({"alpha":terminal,"actual_dose":float(measured[0]),
                              "predicted":estimate.tolist(),"observed":observed.tolist(),
                              "absolute_error":(observed-estimate).abs().tolist()})
    return {"id":item["id"],"observations":int(pack["observed_rows"].numel()),
            "autograd_jacobian_products":jac.tolist(),"native_gradient_mode_anchor_abs_gap":anchor_gap,"cases":cases}


def run(output,model,data,e1,config,operators):
    destination=Path(output)/"jacobian_products"
    destination.mkdir(parents=True,exist_ok=True)
    packet={"status":"E4_PROJECTED_JACOBIAN_PRODUCTS_COMPLETE","readouts":READOUTS,"depths":{}}
    for k,available in operators.items():
        roles=e1[str(k)]
        sites=roles["up_to_four_response_sites"]
        if len(sites)<2 or sites[:2]!=roles["primary_sites"]:
            raise ValueError("E4 Jacobian stations differ from the frozen E1 pair")
        packet["depths"][k]={}
        for arm,op,weight_identity in available:
            records={}
            for task in TASKS:
                sample=data[task][:4 if task=="wiki" else 8]
                ids=[r["id"] for r in sample]
                lock={"K":k,"arm":arm,"task":task,"sites":sites,"ids":ids,"doses":list(DOSES),
                      "checkpoint_sha256":weight_identity,"seed":42,"inputs":config}
                path=destination/f"k{k}_{arm}_{task}.json"
                if path.exists():
                    saved=json_read(path)
                    if saved["lock"]!=lock or [r["id"] for r in saved["rows"]]!=ids:
                        raise ValueError(f"E4 Jacobian resume changed for {path}")
                    rows=saved["rows"]
                else:
                    rows=[comparison(model,task,r,k,sites,op) for r in sample]
                    atomic(path,{"lock":lock,"rows":rows})
                    print("E4_JACOBIAN",k,arm,task,len(rows),flush=True)
                stats=[]
                for i,template in enumerate(rows[0]["cases"]):
                    stats.append({"alpha":template["alpha"],"actual_dose_median":median(r["cases"][i]["actual_dose"] for r in rows),
                                  "readouts":{key:{"absolute_error_median":median(r["cases"][i]["absolute_error"][j] for r in rows),
                                                   "observed_abs_median":median(abs(r["cases"][i]["observed"][j]) for r in rows)}
                                              for j,key in enumerate(READOUTS)}})
                records[task]={"n":len(rows),"cases":stats,"max_zero_pulse_anchor_gap":{
                    key:max(r["native_gradient_mode_anchor_abs_gap"][j] for r in rows) for j,key in enumerate(READOUTS)}}
            packet["depths"][k][arm]=records
    atomic(Path(output)/"E4_JACOBIAN_PRODUCTS.json",packet)
