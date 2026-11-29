"""Render independently reduced E2 spectra, finite-dose errors, and echo outcomes."""
import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from e1_atlas import TASKS, atomic, json_read
from e2_summary import launch_summary


LABELS={"arc":"ARC-Challenge","csqa":"CommonsenseQA","mmlu":"MMLU","wiki":"WikiText"}
LEARNED="Best_ZeroLabel_4096"
METHODS={LEARNED:("Learned read/write","#0F4D92","o","-"),
         "FixW_MeanMu_2048":("Fixed read","#42949E","s","--"),
         "fixed_amplitude":("Fixed amplitude","#9A4D8E","D","-."),
         "random_norm_matched":("Norm-matched random write","#B64342","^",":")}
DOSE_KEYS=("norm_response","norm_error","relative_to_response")
DOSE_LABELS=("Fisher response norm","Fisher residual norm","Residual / response")


def style():
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                         "font.size":11,"axes.linewidth":1.35,"axes.spines.top":False,
                         "axes.spines.right":False,"legend.frameon":False,"pdf.fonttype":42})


def save(fig,out,name,ncol):
    handles,labels=fig.axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=ncol,loc="lower center",bbox_to_anchor=(.5,.012),fontsize=10)
    fig.tight_layout(rect=(0,.08,1,.94),pad=1.1)
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=300,facecolor="white")
    plt.close(fig)


def rank_figure(summary,out):
    tasks=list(summary)
    fig,axes=plt.subplots(2,len(tasks),squeeze=False,sharex=True,sharey=True,
                         figsize=(3.7*len(tasks)+.55,6.1))
    fig.suptitle("Within-input logit response dimension")
    for col,task in enumerate(tasks):
        ks=summary[task]
        depths=sorted(map(int,ks))
        for ridx,kind in enumerate(("raw","column_normalized")):
            ax=axes[ridx,col]
            if ridx==0:
                ax.set_title(f"{LABELS[task]}  (n = {ks[str(depths[0])]['n']})",fontsize=11)
            for method,(label,color,marker,line) in METHODS.items():
                q=[]
                for k in depths:
                    row=next(r for r in ks[str(k)]["spectra"] if (r["method"],r["metric"],r["scale"],r["stat"])==(
                        method,"fisher_logits",kind,"effective_rank"))
                    q.append(row["q05_q50_q95"])
                q=np.asarray(q)
                if method==LEARNED:
                    ax.fill_between(depths,q[:,0],q[:,2],color=color,alpha=.11,linewidth=0)
                ax.plot(depths,q[:,1],color=color,marker=marker,linestyle=line,markeredgewidth=.6,
                        linewidth=1.55,markersize=4.8,label=label)
            ax.set_ylim(.85,4.15)
            ax.set_xticks(depths)
            if col==0:
                ax.set_ylabel("Raw Fisher effective rank" if ridx==0 else "Column-normalized rank")
            if ridx==1:
                ax.set_xlabel("Native loop count")
    save(fig,out,"E2_response_spectrum",4)


def finite_outputs(args,summary):
    table={}
    for task in summary:
        table[task]={}
        for k,cell in summary[task].items():
            records=defaultdict(lambda:defaultdict(list))
            ids=[]
            for shard in sorted(args.results.glob(f"{task}_k{k}_*.json")):
                row=json_read(shard)
                ids.extend(row["items"])
                for arm,detail in row["arms"].items():
                    for finite in detail.get("finite_dose",()):
                        coefficients=tuple(sorted((int(p),v) for p,v in finite["coefficients"].items()))
                        bucket=records[arm,coefficients]
                        bucket["dose"].extend(r["dose"] for r in finite["rows"])
                        for space in ("logits","hidden"):
                            for metric in DOSE_KEYS:
                                bucket[f"{space}_{metric}"].extend(finite[space][metric])
            if len(ids)!=cell["n"] or len(ids)!=len(set(ids)):
                raise ValueError(f"E2 figure population mismatch for {task}/K{k}")
            out=[]
            for (arm,coefficients),record in sorted(records.items()):
                if any(len(v)!=len(ids) for v in record.values()):
                    raise ValueError(f"Incomplete finite-dose vector for {task}/K{k}")
                out.append({"arm":arm,"schedule":dict(coefficients),"n":len(ids),
                            "sign_pattern":"opposite" if any(v<0. for _,v in coefficients) else "positive",
                            "mean_dose":float(np.mean(record["dose"])),
                            "quantiles":{k:np.quantile(v,[.05,.5,.95]).tolist() for k,v in record.items()}})
            table[task][k]=out
    return table


def finite_figure(table,out):
    tasks=list(table)
    fig,axes=plt.subplots(3,len(tasks),squeeze=False,sharex="col",
                         figsize=(3.5*len(tasks)+.55,8.2))
    fig.suptitle("Finite-dose response and linear-prediction error at K8")
    for col,task in enumerate(tasks):
        rows=[r for r in table[task]["8"] if r["arm"]==LEARNED]
        for ridx,metric in enumerate(DOSE_KEYS):
            ax=axes[ridx,col]
            if ridx==0:
                ax.set_title(f"{LABELS[task]}  (n = {rows[0]['n']})",fontsize=11)
            for kind,color,marker,lbl in (("positive","#0F4D92","o","Positive pulses"),
                                          ("opposite","#B64342","D","Opposite-signed pulses")):
                selected=sorted((r for r in rows if r["sign_pattern"]==kind),key=lambda r:r["mean_dose"])
                doses=[r["mean_dose"] for r in selected]
                q=[r["quantiles"][f"logits_{metric}"][1] for r in selected]
                ax.plot(doses,q,color=color,marker=marker,linewidth=1.65,markersize=5,label=lbl,
                        linestyle="-" if kind=="positive" else "--")
            if ridx==2:
                ax.set_xlabel("Mean realized write dose")
            if col==0:
                ax.set_ylabel(DOSE_LABELS[ridx])
            ax.set_ylim(bottom=0)
    save(fig,out,"E2_finite_dose",2)


def echo_figure(summary,out):
    tasks=list(summary)
    fig,axes=plt.subplots(2,len(tasks),squeeze=False,sharex=True,
                         figsize=(3.6*len(tasks)+.7,6.2))
    fig.suptitle("Cached echo and reread feedback at K8")
    arms={"cached_echo":("Cached echo","#0F4D92","o","-"),
          "feedback_signed":("Reread feedback","#B64342","s","--"),
          "same_boundary_exact_cancel":("Same-boundary addition/subtraction","#767676","^",":")}
    for col,task in enumerate(tasks):
        echo=summary[task]["8"]["echo_by_gap"]
        gaps=sorted(map(int,echo))
        kind="nll" if task=="wiki" else "mean_option_loss"
        for ridx in range(2):
            ax=axes[ridx,col]
            for key,(label,color,marker,line) in arms.items():
                values=[]
                for gap in gaps:
                    metric=echo[str(gap)]["metrics"]
                    if ridx==0:
                        values.append(metric[key][kind]-metric["native"][kind])
                    else:
                        name="token_weighted_kl" if task=="wiki" else "mean_input_kl"
                        values.append(metric[key][name])
                ax.plot(gaps,values,color=color,marker=marker,linestyle=line,
                        linewidth=1.55,markersize=4.8,label=label)
            ax.axhline(0,color="#A0A0A0",linewidth=.8,zorder=0)
            ax.set_xticks(gaps)
            if ridx==0:
                ax.set_title(LABELS[task],fontsize=11)
                ax.set_ylabel("Δ next-token NLL" if task=="wiki" else "Δ option loss")
            else:
                ax.set_ylabel("Token-weighted KL" if task=="wiki" else "Mean per-input KL")
                ax.set_xlabel("Intervening native loops")
    save(fig,out,"E2_echo_readout",3)


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    source=args.output/"E2_RENDER_SOURCE.json"
    launch_summary(SimpleNamespace(atlas=args.atlas,results=args.results,output=source,tasks=args.tasks))
    summary=json_read(source)["cells"]
    table=finite_outputs(args,summary)
    atomic(args.output/"E2_FINITE_DOSE_QUANTILES.json",table)
    style()
    rank_figure(summary,args.output)
    finite_figure(table,args.output)
    echo_figure(summary,args.output)
    print("E2_FIGURES_RENDERED",args.tasks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("atlas","results","output"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    run(p.parse_args())
