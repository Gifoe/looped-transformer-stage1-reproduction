from pathlib import Path
import io
import argparse
import json
import math
from hashlib import sha256
from itertools import combinations
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
from PIL import Image

parser=argparse.ArgumentParser(description="Render Appendix Figure A7 from the released receipts.")
parser.add_argument("--release-root",type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument("--output",type=Path)
args=parser.parse_args()
bridge=args.release_root
out=args.output or bridge/"figures_and_proofs"

out.mkdir(parents=True, exist_ok=True)
stem = "fig_A7_cot_hinge_and_closedloop"
inputs = {}
SOURCE_MAP = {'stage3_cot_degree_calib/STEP0_BY_FAMILY.json': 'results/ablations/STEP0_BY_FAMILY.json', 'stage3_cot_degree_blind/d1/ouro-1.4b.json': 'results/ablations/d1/ouro-1.4b.json', 'stage3_cot_degree_blind/d1/ouro-1.4b-thinking.json': 'results/ablations/d1/ouro-1.4b-thinking.json', 'stage3_final_H_all8/ouro-1.4b/LOCKED.json': 'results/main_7models/ouro-1.4b/LOCKED.json', 'stage3_final_H_all8/ouro-1.4b-thinking/LOCKED.json': 'results/main_7models/ouro-1.4b-thinking/LOCKED.json', 'stage3_final_H_all8/ouro-2.6b/LOCKED.json': 'results/main_7models/ouro-2.6b/LOCKED.json', 'stage3_final_H_all8/ouro-2.6b-thinking/LOCKED.json': 'results/main_7models/ouro-2.6b-thinking/LOCKED.json', 'stage3_final_H_all8/qwen2.5-7b/LOCKED.json': 'results/main_7models/qwen2.5-7b/LOCKED.json', 'stage3_final_H_all8/llama-3.1-8b/LOCKED.json': 'results/main_7models/llama-3.1-8b/LOCKED.json', 'stage3_final_H_all8/huginn-0125/LOCKED.json': 'results/ablations/huginn_depth_ablation_step31/LOCKED.json', 'stage3_final_H_all8/huginn-0125_v2/step24/LOCKED.json': 'results/main_7models/huginn-0125_v2_step24/LOCKED.json', 'stage3_cot_degree_blind/h_closedloop/fits/ouro-1.4b/H/COT_TRACE.json': 'results/ablations/cot_traces/ouro-1.4b/COT_TRACE.json', 'stage3_cot_degree_blind/h_closedloop/fits/ouro-1.4b-thinking/H/COT_TRACE.json': 'results/ablations/cot_traces/ouro-1.4b-thinking/COT_TRACE.json', 'stage3_final_H_all8/huginn-0125/generation/prontoqa_6/TASK22_PAIRED.json': 'results/ablations/huginn_depth_ablation_step31/generation/prontoqa_6/TASK22_PAIRED.json', 'stage3_final_H_all8/huginn-0125/generation/prontoqa_8/TASK22_PAIRED.json': 'results/ablations/huginn_depth_ablation_step31/generation/prontoqa_8/TASK22_PAIRED.json', 'stage3_final_H_all8/huginn-0125/generation/prontoqa_12/TASK22_PAIRED.json': 'results/ablations/huginn_depth_ablation_step31/generation/prontoqa_12/TASK22_PAIRED.json', 'stage3_final_H_all8/huginn-0125_v2/step24/generation/prontoqa_6/TASK22_PAIRED.json': 'results/main_7models/huginn-0125_v2_step24/generation/prontoqa_6/TASK22_PAIRED.json', 'stage3_final_H_all8/huginn-0125_v2/step24/generation/prontoqa_8/TASK22_PAIRED.json': 'results/main_7models/huginn-0125_v2_step24/generation/prontoqa_8/TASK22_PAIRED.json', 'stage3_final_H_all8/huginn-0125_v2/step24/generation/prontoqa_12/TASK22_PAIRED.json': 'results/main_7models/huginn-0125_v2_step24/generation/prontoqa_12/TASK22_PAIRED.json'}

def read(relative):
    source = bridge / SOURCE_MAP[relative]
    contents = source.read_bytes()
    inputs[relative] = {"path": source.as_posix(), "sha256": sha256(contents).hexdigest()}
    return json.loads(contents)

base, thinking = "ouro-1.4b", "ouro-1.4b-thinking"
archetypes = ("arith_multistep", "algebra_symbolic", "logic_multihop", "code_trace")
step0 = read("stage3_cot_degree_calib/STEP0_BY_FAMILY.json")["results"]
dev = {
    model: read(f"stage3_cot_degree_blind/d1/{model}.json")["models"][model]["Z"]["kl_prose"]
    for model in (base, thinking)
}
cot_kl = {model: [step0[model]["family"][family]["KL"] for family in archetypes] for model in (base, thinking)}
ratios = np.divide(cot_kl[thinking], cot_kl[base])
for model in (base, thinking):
    assert all(step0[model]["family"][family]["n"] == 16 for family in archetypes)

lock_names = [
    ("Ouro-1.4B Base", base),
    ("Ouro-1.4B Thinking", thinking),
    ("Ouro-2.6B Base", "ouro-2.6b"),
    ("Ouro-2.6B Thinking", "ouro-2.6b-thinking"),
    ("Qwen2.5-7B", "qwen2.5-7b"),
    ("Llama-3.1-8B", "llama-3.1-8b"),
    ("Huginn step 31", "huginn-0125"),
    ("Huginn step 24", "huginn-0125_v2/step24"),
]
locks = {model: read(f"stage3_final_H_all8/{model}/LOCKED.json") for _, model in lock_names}
traces = {}
for model in (base, thinking):
    records = read(f"stage3_cot_degree_blind/h_closedloop/fits/{model}/H/COT_TRACE.json")
    step = np.array([r["step"] for r in records])
    value = np.array([r["K_batch"] for r in records])
    active = np.array([r["active"] for r in records])
    assert np.array_equal(step, np.arange(2, 841, 2))
    assert np.isfinite(value).all() and np.array_equal(active, value > 0.01490)
    traces[model] = (step, value, active)
assert [int(traces[m][2].sum()) for m in (base, thinking)] == [41,61]

prontoqa = {}
for model in ("huginn-0125", "huginn-0125_v2/step24"):
    prontoqa[model] = {}
    for hop in (6,8,12):
        receipt = read(f"stage3_final_H_all8/{model}/generation/prontoqa_{hop}/TASK22_PAIRED.json")
        assert receipt["n"] == 500
        prontoqa[model][hop] = receipt["generation_diagnostics"]["task22"]["parseable"]

threshold = 0.01639
for model, lock in locks.items():
    selected = lock["selected"]
    assert math.isclose(selected["KL_max"], max(selected["KL_prose"], selected["KL_CoT"]))
    assert lock["within_threshold"] == (selected["KL_max"] <= threshold)

old = locks["huginn-0125"]["selected"]
repaired = locks["huginn-0125_v2/step24"]["selected"]
qwen = locks["qwen2.5-7b"]
fold = old["KL_prose"]/repaired["KL_prose"]
qwen_prose = qwen["selected"]["KL_prose"]
old_parse = prontoqa["huginn-0125"].values()
restored_parse = prontoqa["huginn-0125_v2/step24"].values()
assert qwen["selected"]["round"] == 1 and not qwen["within_threshold"]
assert repaired["write_step"] == 24

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 8.2,
    "axes.facecolor": "white", "figure.facecolor": "white",
    "svg.fonttype": "none", "svg.hashsalt": "pareto_appendix_A7",
    "mathtext.fontset": "dejavusans",
})
blue, teal, red, grid, gray = "#0f4d92", "#287f78", "#b64342", "#e6e9ee", "#576273"
colors = {base: blue, thinking: teal}
fig = plt.figure(figsize=(14, 4.6), dpi=100)
gs = fig.add_gridspec(
    1, 3, left=.063, right=.983, bottom=.290, top=.886,
    wspace=.58, width_ratios=[1.05, 1.1, 1.35],
)
a, b, c = [fig.add_subplot(gs[0,i]) for i in range(3)]
for ax in (a,b,c):
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=.65)
    ax.spines[["bottom","left"]].set_color("#41464f")

# a. Each ratio is Thinking / Base on the same synthetic family.
a.set_title("a  CoT drift under prose-only fidelity", pad=11)
x = np.arange(len(archetypes))
a.bar(x-.18, cot_kl[base], width=.32, color=blue, alpha=.93)
a.bar(x+.18, cot_kl[thinking], width=.32, color=teal, alpha=.93)
for model, dash in ((base,(0,(4,2))), (thinking,(0,(1,2)))):
    a.axhline(dev[model], color=colors[model], linestyle=dash, linewidth=1.15, zorder=4)
for index, ratio in enumerate(ratios):
    peak = max(cot_kl[m][index] for m in (base, thinking))
    a.annotate(f"{ratio:.1f}×", (index, peak), xytext=(0,4.5),
               textcoords="offset points", ha="center", va="bottom", fontsize=8.7)
a.set_xticks(x, ("Multi-step\narithmetic", "Symbolic\nalgebra", "Multi-hop\nlogic", "Code\ntracing"))
a.set_ylim(0,.089)
a.set_ylabel("Exact KL (nats/token)")
a.yaxis.set_major_locator(FixedLocator(np.arange(0,.081,.02)))
a.yaxis.set_major_formatter(FormatStrFormatter("%.02f"))
a.grid(axis="y", color=grid, linewidth=.65)
a.legend(
    [Line2D([],[],color=blue,marker="s",linestyle="none",markersize=6),
     Line2D([],[],color=teal,marker="s",linestyle="none",markersize=6),
     Line2D([],[],color=blue,linestyle=(0,(4,2))),
     Line2D([],[],color=teal,linestyle=(0,(1,2)))],
    ["Base CoT", "Thinking CoT", f"Base D1 prose · {dev[base]:.5f}",
     f"Thinking D1 prose · {dev[thinking]:.5f}"],
    loc="upper center", bbox_to_anchor=(.5,-.21), ncols=2, frameon=False,
    handlelength=1.6, columnspacing=1.05, borderaxespad=0,
)
a.text(.5,-.374,"Ratios are Thinking / Base within family",
       transform=a.transAxes, ha="center", va="top", fontsize=8.2, color=gray)

# b. Display every penalized-eligible even update. Only threshold crossings get a marker.
b.set_title("b  Selective firing of the batch hinge", pad=11)
for model, marker in ((base,"o"),(thinking,"^")):
    step, value, active = traces[model]
    b.plot(step,value,color=colors[model],linewidth=.65,alpha=.52,zorder=2)
    b.scatter(step[active],value[active],color=colors[model],marker=marker,
              s=12,linewidths=.27,edgecolors="white",zorder=5)
b.axhline(.01490,color=gray,linestyle=(0,(4,2)),linewidth=.95,zorder=3)
b.set_xlim(0,850)
b.set_ylim(0,.031)
b.set_xticks([0,210,420,630,840])
b.set_ylabel(r"Batch $K_{\mathrm{batch}}$ (nats/token)")
b.set_xlabel("Training step · even steps only")
b.yaxis.set_major_locator(FixedLocator(np.arange(0,.031,.01)))
b.yaxis.set_major_formatter(FormatStrFormatter("%.02f"))
b.grid(axis="y",color=grid,linewidth=.65)
legend_handles = []
labels = []
for model,name,marker in ((base,"Base","o"),(thinking,"Thinking","^")):
    _, vals, active = traces[model]
    beta = locks[model]["selected"]["beta"]
    legend_handles.append(Line2D([],[],color=colors[model],marker=marker,linewidth=.65,markersize=4))
    labels.append(f"{name} (β={beta:.2f}) · {active.sum()}/{len(vals)} ({active.mean():.1%})")
legend_handles.append(Line2D([],[],color=gray,linestyle=(0,(4,2)),linewidth=.95))
labels.append(r"$\tau=\mathrm{KL}^{*}=0.01490$")
b.legend(legend_handles, labels, loc="upper center", bbox_to_anchor=(.5,-.205),
         frameon=False, handlelength=1.7, fontsize=8.2, borderaxespad=0)

# c. Each connector links estimates on two distinct held-out pools for one locked checkpoint.
c.set_title("c  Closed-loop calibration on two pools", pad=11)
ys = np.arange(len(lock_names))[::-1]
c.axvline(threshold, color=gray,linestyle=(0,(4,2)),linewidth=.95,zorder=3)
for y, (model_name,model) in zip(ys,lock_names):
    record=locks[model]["selected"]
    prose, cot = record["KL_prose"], record["KL_CoT"]
    c.plot(sorted([prose,cot]),[y,y],color="#c4ccd6",linewidth=1.15,zorder=2)
    color=blue if prose<=threshold else red
    c.scatter([prose],[y],color=color,marker="o",s=32,linewidths=.55,edgecolors="white",zorder=5)
    c.scatter([cot],[y],color=teal,marker="D",s=26,linewidths=.55,edgecolors="white",zorder=5)
    if model == "qwen2.5-7b":
        c.annotate(f"{qwen_prose:.5f}\nafter 1 refit", (prose,y), xytext=(5,0),
                   textcoords="offset points", va="center",ha="left",fontsize=8.0,color=red)
c.set_yticks(ys, [name if not model.startswith("huginn") else
                  f"{name} (β={locks[model]['selected']['beta']:.2f})"
                  for name,model in lock_names])
c.set_ylim(-.57,len(ys)-.43)
c.set_xlim(0,.0256)
c.set_xticks(np.arange(0,.021,.005))
c.xaxis.set_major_formatter(FormatStrFormatter("%.03f"))
c.set_xlabel("Exact KL (nats/token)")
c.grid(axis="x",color=grid,linewidth=.65)
c.legend(
    [Line2D([],[],color=blue,marker="o",linestyle="none",markersize=5),
     Line2D([],[],color=teal,marker="D",linestyle="none",markersize=4.6),
     Line2D([],[],color=gray,linestyle=(0,(4,2)),linewidth=.95)],
    ["Prose","CoT",r"Limit $=0.01639$"], loc="upper center",
    bbox_to_anchor=(.5,-.205),frameon=False,ncol=3,columnspacing=1.0,handlelength=1.35,borderaxespad=0,
)
c.text(.5,-.305,
       f"Huginn step 31 → 24: {fold:.1f}× lower prose KL\n"
       f"PrOntoQA parseable: {min(old_parse):.1%}–{max(old_parse):.1%} → {min(restored_parse):.1%}–{max(restored_parse):.1%}\n"
       "Ouro-1.4B pair uses D1; other locks use D0.",
       transform=c.transAxes,ha="center",va="top",fontsize=8.2,color=gray,linespacing=1.35)

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
def text_items():
    for item in fig.findobj(Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        box = item.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        yield item, box
visible_text = list(text_items())
for item, box in visible_text:
    assert box.x0 >= 4 and box.y0 >= 4 and box.x1 <= fig.bbox.x1-4 and box.y1 <= fig.bbox.y1-4, (item.get_text(), box.bounds)
overlaps = []
for (left, u),(right, v) in combinations(visible_text,2):
    w = min(u.x1,v.x1)-max(u.x0,v.x0)
    h = min(u.y1,v.y1)-max(u.y0,v.y0)
    if w > 2 and h > 2:
        overlaps.append((left.get_text(),right.get_text(),round(w,1),round(h,1)))
assert not overlaps, overlaps

svg_bytes = io.BytesIO()
fig.savefig(svg_bytes,format="svg",metadata={"Date":None})
svg = svg_bytes.getvalue()
tree = ET.fromstring(svg)
tags = {node.tag.split("}")[-1] for node in tree.iter()}
assert {"text","path"} <= tags and {"image","foreignObject"}.isdisjoint(tags)
assert b"data:image" not in svg
png_bytes = io.BytesIO()
fig.savefig(png_bytes,format="png",dpi=300)
png = png_bytes.getvalue()
with Image.open(io.BytesIO(png)) as im:
    dpi = im.info["dpi"]
    assert im.size == (4200,1380) and all(abs(d-300)<.01 for d in dpi)
    sample = np.asarray(im.convert("RGB"))
    yy,xx = np.where(np.any(sample<245,axis=2))
    margins = {"left":int(xx.min()),"top":int(yy.min()),"right":im.width-1-int(xx.max()),
               "bottom":im.height-1-int(yy.max())}
    assert min(margins.values())>=10, margins
for ext, blob in (("svg",svg),("png",png)):
    dest = out/f"{stem}.{ext}"
    tmp = dest.with_suffix(dest.suffix+".task29")
    tmp.write_bytes(blob)
    tmp.replace(dest)
plt.close(fig)

summary = {
    "sources": inputs,
    "plot_data": {
        "a": {"families":archetypes,"step0_exact_kl":cot_kl,"D1_Z_prose":dev,"thinking_over_base":ratios.tolist()},
        "b": {model:{"beta":locks[model]["selected"]["beta"],"active":int(traces[model][2].sum()),
                    "even_steps":len(traces[model][0]),"threshold":.01490} for model in (base,thinking)},
        "c": {"limit":threshold,"prose_KL_fold_decrease_huginn":fold,"prontoqa_parseable":prontoqa,
              "locks": {model:{**{k:lock["selected"][k] for k in ("beta","KL_prose","KL_CoT","KL_max","round","controller_sha256")},
                               "within_threshold": lock["within_threshold"],
                               "calibration_panel": "D1" if model in (base,thinking) else "D0"}
                        for model,lock in locks.items()}},
    },
    "checks":{"svg_xml_valid":True,"svg_raster_elements":0,"overlapping_visible_text_boxes":0,
              "text_boxes_checked":len(visible_text),"png_ink_margins_px":margins},
}
print(json.dumps(summary,ensure_ascii=False))
