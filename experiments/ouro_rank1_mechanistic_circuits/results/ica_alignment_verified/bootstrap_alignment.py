"""Conditional descriptive bootstrap of the frozen cross-ICA confirmation."""
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq

RESULTS = Path("results")
CROSS = RESULTS / "cross_ica"
BASE = "ouro-1.4b-base"
TASKS = ("arc_c","wiki103","prontoqa_6")
VIEWS = {k:("original","fact_flip","paraphrase") if k=="prontoqa_6" else ("original",) for k in TASKS}
N_RESAMPLES = 5000


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_text(value):
    return re.sub(r"[^\w]+","",unicodedata.normalize("NFKC",value).casefold())


def article_ids(rows):
    path=Path("inputs/wiki103_validation.parquet")
    paragraphs=pq.read_table(path,columns=["text"]).column(0).to_pylist()
    article=None
    ids={}
    for i,x in enumerate(paragraphs):
        if re.fullmatch(r"=\s+[^=].*?\s+=",x.strip()):
            article=i
        ids[i]=article
    positions=[int(row["id"].rsplit("/",1)[1]) for row in rows]
    assert all(paragraphs[i].strip()==row["text"] and ids[i] is not None
               for i,row in zip(positions,rows,strict=True))
    return [ids[i] for i in positions]


def effect_matrix(task, models, axes, official_ids):
    arrays=[]
    field="nll" if task=="wiki103" else "margin"
    direction=-1 if task=="wiki103" else 1
    for model in models:
        descriptors=[]
        for view in VIEWS[task]:
            folder=CROSS/model/"confirm"/task/view
            batches=[read(path) for path in sorted(folder.glob("batch_*.json"))]
            ids=[k for b in batches for k in b["ids"]]
            assert ids==official_ids
            native=np.asarray([r[field] for b in batches for r in b["outputs"]["native"]])
            intervention=np.asarray([[r[field] for b in batches
                                      for r in b["outputs"][axis]] for axis in axes[model]])
            assert intervention.shape==(8,len(ids))
            delta=direction*(intervention-native)
            descriptors.append(delta.T)
        arrays.append(np.stack(descriptors,axis=-1))
    return np.stack(arrays,axis=1)


def bootstrap(matrix, group_keys, seed):
    # Group weights preserve the released equal-row statistic when a cluster
    # contains multiple option versions or article paragraphs.
    _,group=np.unique(group_keys,return_inverse=True)
    raw=np.reshape(matrix,(len(group),-1))
    n_groups=int(group.max())+1
    sums=np.zeros((n_groups,raw.shape[1]),dtype=np.float64)
    np.add.at(sums,group,raw)
    sizes=np.bincount(group)
    rng=np.random.default_rng(seed)
    groups=[]
    for _ in range(N_RESAMPLES//100):
        index=rng.integers(0,n_groups,(100,n_groups))
        counts=np.stack([np.bincount(row,minlength=n_groups) for row in index])
        groups.append((counts@sums)/(counts@sizes)[:,None])
    return np.concatenate(groups).reshape(N_RESAMPLES,*matrix.shape[1:]),n_groups


def compare(summaries, models, axes, lock, actual):
    outs={}
    scale=np.asarray(lock["feature_scales"])
    for model,groups in lock["mapping"].items():
        x_idx=[axes[BASE].index(left) for left,_ in groups]
        y_idx=[axes[model].index(right) for _,right in groups]
        x=summaries[:,0,x_idx,:]/scale
        y=summaries[:,models.index(model),y_idx,:]/scale
        paired=np.abs(x-y).mean((-2,-1))
        control=np.mean([np.abs(x-np.roll(y,k,axis=1)).mean((-2,-1)) for k in range(1,8)],axis=0)
        contrasts=control-paired
        report=actual[model]
        point=report["mean_abs_distance_rotated"]-report["mean_abs_distance_matched"]
        outs[model]={"baseline_minus_match":float(point),
                     "pointwise_95_percent_interval":np.quantile(contrasts,[.025,.975]).tolist(),
                     "bonferroni_four_target_sensitivity_interval":np.quantile(contrasts,[.00625,.99375]).tolist()}
    return outs


def main():
    lock_path=CROSS/"FUNCTIONAL_ALIGNMENT_LOCK.json"
    audit_path=CROSS/"CROSS_MODEL_FUNCTIONAL_ALIGNMENT.json"
    lock,actual=map(read,(lock_path,audit_path))
    models=[BASE,*lock["mapping"]]
    axes={model:[f"component_{i}" for i in read(CROSS/model/"AXES.json")["indices"]] for model in models}
    cohorts=read(RESULTS/"FULL_COHORTS.json")
    seeds=np.random.SeedSequence(42).spawn(len(TASKS))
    point=[]
    paragraph=[]
    article=[]
    counts={}
    for t,seed in zip(TASKS,seeds,strict=True):
        rows=read(RESULTS/"panels"/"full_confirmation"/f"{t}.json")
        ids=[r["id"] for r in rows]
        assert ids==cohorts[t]["confirmation"]
        matrix=effect_matrix(t,models,axes,ids)
        point.append(matrix.mean(axis=0))
        nominal=[normalized_text(r["question"]) for r in rows] if t=="arc_c" else ids
        primary,n=bootstrap(matrix,nominal,seed)
        paragraph.append(primary)
        counts[t]={"official_rows":len(ids),"nominal_sampling_units":n}
        if t=="wiki103":
            grouped,ng=bootstrap(matrix,article_ids(rows),seed)
            article.append(grouped)
            counts[t]["article_sensitivity_units"]=ng
        else:
            article.append(primary)
    unbooted=np.concatenate(point,axis=-1)
    for j,model in enumerate(models):
        if model!=BASE:
            expected=[actual[model]["heldout_fingerprints"][axis] for axis in axes[model]]
            np.testing.assert_allclose(unbooted[j],expected,rtol=1e-12,atol=1e-12)
    for target,values in lock["mapping"].items():
        xx=np.asarray([unbooted[0,axes[BASE].index(left)] for left,_ in values])/lock["feature_scales"]
        yy=np.asarray([unbooted[models.index(target),axes[target].index(right)] for _,right in values])/lock["feature_scales"]
        assert abs(np.abs(xx-yy).mean()-actual[target]["mean_abs_distance_matched"])<1e-12
    out={
        "kind":"post-release descriptive conditional bootstrap; frozen discovery scales/mapping/axes; no refit",
        "discovery_lock_sha256":sha(lock_path),"confirmation_report_sha256":sha(audit_path),
        "resamples":N_RESAMPLES,"seed":42,"sampling_units":counts,
        "shared_within_draw":"same resampled parent/cluster indices across every model and component; three PrOntoQA views share parent indexes",
        "shared_within_sensitivity":"ARC-C and PrOntoQA exact same draws; only Wiki clustering differs",
        "contrast":"average of seven nonzero component-index cycle misassignments, minus frozen pairing, in normalized L1",
        "multiplicity":"pointwise 95% plus optional percentile sensitivity with Bonferroni alpha=.05/4; neither is a prespecified test",
        "parent_nominal":compare(np.concatenate(paragraph,axis=-1),models,axes,lock,actual),
        "wiki_article_sensitivity":compare(np.concatenate(article,axis=-1),models,axes,lock,actual),
    }
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
