"""Prospective input-specific predictions using only predeclared text features."""
from itertools import combinations
import re

import numpy as np


FEATURES=("log_prompt_chars","prompt_lexical_diversity","log_option_count","log_mean_option_chars",
          "relative_option_length_spread")
RIDGE=8.
WORD=re.compile(r"\w+",re.UNICODE)


def features(row):
    text=row.get("question",row.get("text",""))
    words=WORD.findall(text.casefold())
    lengths=np.asarray([len(v) for v in row.get("options",[])],dtype=float)
    length=float(lengths.mean()) if len(lengths) else 0.
    spread=float(lengths.std()/max(1.,length)) if len(lengths) else 0.
    return [float(np.log1p(len(text))),len(set(words))/max(1,len(words)),float(np.log1p(len(lengths))),
            float(np.log1p(length)),spread]


def freeze_predictions(development,banks,seen_depths,unseen_depths,arms,seen,generic):
    models={}
    predictions={name:{} for name in banks}
    for task,rows in development.items():
        ids=[r["id"] for r in rows]
        inputs=np.asarray([features(r) for r in rows])
        center,scale=inputs.mean(axis=0),np.maximum(inputs.std(axis=0),1e-6)
        x=np.clip((inputs-center)/scale,-4.,4.)
        normal=x.T@x+RIDGE*np.eye(len(FEATURES))
        models[task]={"center":center.tolist(),"scale":scale.tolist(),"coef_by_arm_and_seen_depth":{}}
        by_arm={}
        for arm in arms:
            beta=[]
            for k in seen_depths:
                estimand=seen[task][k][arm]["gain_by_id"]
                if list(estimand)!=ids:
                    raise ValueError("E5 prospective regression inputs differ from the seen-depth outcomes")
                y=np.asarray([estimand[i] for i in ids],dtype=float)
                beta.append(np.linalg.solve(normal,x.T@(y-y.mean())))
            by_arm[arm]=np.asarray(beta)
            models[task]["coef_by_arm_and_seen_depth"][arm]=by_arm[arm].tolist()
        for bank,cohorts in banks.items():
            a=np.asarray([features(r) for r in cohorts[task]])
            a=np.clip((a-center)/scale,-4.,4.)
            predictions[bank][task]={}
            for k in unseen_depths:
                arm_forecasts=[]
                for arm in arms:
                    mean_forecast=generic[task]["unseen"][k]["arms"][arm]["relative_boundary_response_forecast"]
                    beta=np.asarray([np.interp(k,seen_depths,column) for column in by_arm[arm].T])
                    arm_forecasts.append(mean_forecast+a@beta)
                points=[]
                names=cohorts[task]
                for row,gain in zip(names,np.asarray(arm_forecasts).T.tolist(),strict=True):
                    estimates=dict(zip(arms,gain,strict=True))
                    points.append({"id":row["id"],"gain":estimates,"predicted_failure":estimates["temporal"]<=0.,
                                   "predicted_top_arm":max(estimates,key=estimates.get)})
                predictions[bank][task][k]=points
    return {"protocol":"text_features_seen_depth_ridge_residual","feature_order":FEATURES,"ridge":RIDGE,
            "uses_reserve_labels":False,"uses_unseen_model_calls":False,"relative_coefficient_clip":4.,
            "models":models,"predictions":predictions}


def score_predictions(locked,generic,outcome,depths,arms):
    rng=np.random.default_rng(42)
    content=locked["predictions"]
    error={}
    pairs=[(arms.index(a),arms.index(b)) for a,b in combinations(arms,2)]
    main=arms.index("temporal")
    for bank,tasks in outcome.items():
        records=[]
        for task,ks in tasks.items():
            for k in depths:
                cell=ks[k]
                prior=content[bank][task][str(k)]
                ids=list(cell["temporal"]["gain_by_id"])
                if [r["id"] for r in prior]!=ids or any(list(cell[a]["gain_by_id"])!=ids for a in arms):
                    raise ValueError("E5 item forecast and measurement populations differ")
                guess=np.asarray([[r["gain"][a] for a in arms] for r in prior])
                true=np.asarray([[cell[a]["gain_by_id"][i] for a in arms] for i in ids])
                ref=np.asarray([generic[task]["unseen"][str(k)]["arms"][a]["relative_boundary_response_forecast"] for a in arms])
                gerr,berr=np.abs(guess-true).mean(1),np.abs(ref-true).mean(1)
                delta=berr-gerr
                boot=delta[rng.integers(0,len(ids),(10000,len(ids)))].mean(1)
                order=[(np.sign(true[:,i]-true[:,j]),np.sign(guess[:,i]-guess[:,j])) for i,j in pairs]
                eligible=sum(int((real!=0).sum()) for real,_ in order)
                hit=sum(int(((real!=0)&(real==pred)).sum()) for real,pred in order)
                labels=true[:,main]<=0.
                calls=guess[:,main]<=0.
                winners=true==true.max(axis=1,keepdims=True)
                strict=winners.sum(1)==1
                top=guess.argmax(1)
                records.append({"task":task,"K":k,"n":len(ids),"conditional_item_mae":float(gerr.mean()),
                                "task_constant_item_mae":float(berr.mean()),"mae_reduction":float(delta.mean()),
                                "same_item_mae_reduction_ci95":np.quantile(boot,[.025,.975]).tolist(),
                                "conditional_temporal_sign_hits":int((np.sign(guess[:,main])==np.sign(true[:,main])).sum()),
                                "constant_temporal_sign_hits":int((np.sign(ref[main])==np.sign(true[:,main])).sum()),
                                "strict_observed_arm_orders":eligible,"conditional_order_hits":hit,
                                "strict_observed_top_arm_n":int(strict.sum()),
                                "conditional_top_arm_hits":int((winners[np.arange(len(ids)),top]&strict).sum()),
                                "nonpositive_temporal_gain_confusion":{
                                    "predicted_nonpositive_and_measured_nonpositive":int((calls&labels).sum()),
                                    "predicted_positive_and_measured_nonpositive":int((~calls&labels).sum()),
                                    "predicted_nonpositive_and_measured_positive":int((calls&~labels).sum()),
                                    "predicted_positive_and_measured_positive":int((~calls&~labels).sum())}})
        error[bank]=records
    return error
