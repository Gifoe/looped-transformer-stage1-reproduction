"""Render the E4 trained K8 grid and the paired rank-time substitutions."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

from e2_figures import style


RANKS=(1,2,4,8)
SITES=(1,2,3,4)


def heatmap(fig,ax,cells,field,title,bar_label,cmap):
    values=np.asarray([[cells[(r,q)][field] for q in SITES] for r in RANKS])
    lo,hi=values.min(),values.max()
    if lo==hi:
        lo,hi=lo-1e-6,hi+1e-6
    image=ax.imshow(values,cmap=cmap,norm=Normalize(lo,hi),interpolation="nearest")
    ax.set(title=title,xlabel="Temporal sites",ylabel="Spatial rank")
    ax.set_xticks(range(len(SITES)),SITES)
    ax.set_yticks(range(len(RANKS)),RANKS)
    for i,r in enumerate(RANKS):
        for j,q in enumerate(SITES):
            v=values[i,j]
            color=image.cmap(image.norm(v))
            ink="white" if np.dot(color[:3],[.299,.587,.114])<.47 else "#161616"
            if not cells[(r,q)]["calibration_dose_matched"]:
                ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,facecolor="none",edgecolor=ink,
                                       linewidth=1.0,linestyle="--"))
            ax.text(j,i,f"{v:+.3f}",ha="center",va="center",color=ink,fontsize=10)
    fig.colorbar(image,ax=ax,fraction=.052,pad=.04,label=bar_label)


def plot(rows,contrasts,directory):
    style()
    cells={(row["rank"],row["sites"]):row for row in rows if
           (row["stage"],row["form"],row["K"])==("trained","matched",8)}
    if set(cells)!={(r,q) for r in RANKS for q in SITES}:
        raise ValueError("The E4 figure requires the full trained K8 rank-time grid")
    fig,(gain,wiki,paired)=plt.subplots(1,3,figsize=(13.8,4.2),layout="constrained",
                                       gridspec_kw={"width_ratios":[1,1,1.24]})
    heatmap(fig,gain,cells,"utility_gain","A   Task gain", "Mean negative-loss gain", "cividis")
    heatmap(fig,wiki,cells,"wiki_delta_nll","B   WikiText fidelity", "ΔNLL (nats per token)", "viridis")
    paired.axvline(0,color="#7d8590",linestyle="--",linewidth=1.1)
    for i,q in enumerate((2,4)):
        cell=contrasts[f"r1q{q}_minus_r{q}q1"]
        v=cell["delta_gain"]
        lo,hi=cell["paired_ci95"]
        matched=cell["both_meet_calibration_dose_tolerance"] and cell["within_held_development_dose_tolerance"]
        color="#0F4D92" if matched else "#75839a"
        paired.hlines(i,lo,hi,color=color,linewidth=2.3)
        paired.scatter(v,i,s=61,color=color,zorder=3)
    paired.set_yticks([0,1],["Rank 1, 2 sites\nvs rank 2, 1 site","Rank 1, 4 sites\nvs rank 4, 1 site"])
    paired.set(title="C   Paired substitutions",xlabel="Task gain difference (95% paired interval)",ylim=(1.55,-.55))
    paired.grid(axis="x",alpha=.20,linewidth=.6)
    paired.text(.98,.025,"Gray marks a dose mismatch",transform=paired.transAxes,color="#586477",
                ha="right",va="bottom",fontsize=9)
    fig.suptitle("Ouro-1.4B at K8 on the matched-dose development comparison")
    for suffix in ("pdf","png"):
        fig.savefig(directory/f"E4_RANK_TIME.{suffix}",dpi=300,facecolor="white")
    plt.close(fig)
