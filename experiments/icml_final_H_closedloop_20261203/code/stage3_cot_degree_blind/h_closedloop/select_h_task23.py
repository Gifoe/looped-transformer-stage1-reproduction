"""Accept the single authorized H follow-up only after both D1 gate receipts pass."""
from pathlib import Path
import math
import os

from task23_blind import digest,read,store

ROOT=Path(__file__).resolve().parent
BASE="ouro-1.4b"
THINKING="ouro-1.4b-thinking"


def select():
    protocol=read(ROOT/"H_CLOSEDLOOP_PROTOCOL.json")
    source=ROOT.parent/"BLIND_SELECTION_RECEIPT.json"
    before=read(source)
    assert digest(source)==protocol["parent_blind_selection_sha256"]
    assert before["selection"]["winner"]=="F"
    manifest=ROOT/"D1_MANIFEST.json"
    assert digest(manifest)==protocol["D1_manifest_sha256"]
    assert digest(ROOT/"task23_blind.py")==protocol["parent_signed_script_sha256"]
    assert digest(ROOT/"task23_h_closedloop.py")==protocol["h_followup_code_sha256"]
    fresh_path=ROOT/"d1"/(BASE+".json")
    fresh=read(fresh_path)
    assert fresh["model"]==BASE and fresh["manifest_sha256"]==protocol["D1_manifest_sha256"]
    assert set(fresh["models"][BASE])=={"H"}
    parent_d1=ROOT.parent/"d1"/(BASE+".json")
    assert digest(parent_d1)==before["selection"]["D1_metrics_sha256"][BASE]
    parent_detail=ROOT.parent/"d1"/(BASE+".detail.json")
    new_detail=ROOT/"d1"/(BASE+".detail.json")
    old=read(parent_detail)["Z"]
    new=read(new_detail)["H"]
    assert len(old["cot"])==len(new["cot"])==128
    assert len(old["prose"])==len(new["prose"])==256
    assert len(old["qa"])==len(new["qa"])==252
    for x,y in zip(old["cot"],new["cot"],strict=True):
        assert all(x[key]==y[key] for key in ("native_len","native_eos","tokens","non_eos")), "Native replay diverged"
    assert [r["tokens"] for r in old["prose"]]==[r["tokens"] for r in new["prose"]]
    beta={BASE:.42,THINKING:.45}
    weights={}
    details={}
    gates={}
    for m in (BASE,THINKING):
        fit=ROOT/"fits"/m/"H"
        receipt=read(fit/"FIT_COMPLETE.json")
        assert (receipt["model"],receipt["arm"],receipt["beta"],receipt["steps"])==(m,"H",beta[m],840)
        assert receipt["script_sha256"]==protocol["h_followup_code_sha256" if m==BASE else "parent_signed_script_sha256"]
        row=fresh["models"][BASE]["H"] if m==BASE else before["models"][m]["d1"]["H"]
        h=digest(fit/"s840.pt")
        assert h==receipt["checkpoint_sha256"]==row["checkpoint_sha256"]
        if m==THINKING:assert h==protocol["thinking_checkpoint_sha256"]
        assert all(math.isfinite(row[k]) for k in ("kl_prose","kl_cot","flip","eos","qa_loss"))
        assert min(row["kl_prose"],row["kl_cot"])>=0 and 0<=row["flip"]<=1 and 0<=row["eos"]<=1
        d1=before["models"][m]["d1"]
        z,s=d1["Z"],d1["S"]
        cap=z["flip"]-.5*max(0.,z["flip"]-s["flip"])
        limit=protocol["eligibility_cap"]
        gates[m]={"KL_prose":row["kl_prose"]<=limit,"KL_CoT":row["kl_cot"]<=limit,
                  "flip":row["flip"]<=cap,"EOS":row["eos"]<=z["eos"]}
        details[m]={"H":row,"Z":z,"S":s,"limits":{"KL":limit,"flip":cap,"eos":z["eos"]},
                    "H_origin":"recomputed on the existing D1" if m==BASE else "reused frozen D1 result"}
        weights[m]=h
    go=all(all(x.values()) for x in gates.values())
    evidence={"status":"WINNER_LOCKED" if go else "NO_GO","winner":"H" if go else None,
              "candidate":"H","weights":weights if go else {},"candidate_weights":weights,"beta":beta,
              "gates":gates,"d1":details,"manifest_sha256":digest(manifest),
              "base_d1_sha256":digest(fresh_path),
              "base_d1_native_replay":{"n":128,"checked":["native_len","native_eos","tokens","non_eos"],
                  "current_detail_sha256":digest(new_detail),"previous_detail_sha256":digest(parent_detail)},
              "code_sha256":digest(ROOT/"task23_h_closedloop.py"),
              "parent_signed_script_sha256":digest(ROOT/"task23_blind.py"),
              "selector_sha256":digest(__file__),"protocol_sha256":digest(ROOT/"H_CLOSEDLOOP_PROTOCOL.json"),
              "designation":protocol["designation"]}
    path=ROOT/"WINNER_LOCK.json"
    temp=ROOT/"H_SELECTION_PENDING.json"
    store(temp,evidence)
    try:
        try:os.link(temp,path)
        except FileExistsError:assert read(path)==evidence
    finally:
        temp.unlink()
    return evidence


if __name__=="__main__":
    select()
