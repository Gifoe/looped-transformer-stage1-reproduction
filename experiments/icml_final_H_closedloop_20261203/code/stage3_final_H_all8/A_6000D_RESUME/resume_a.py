"""Resume unfinished TASK-25 endpoints on the replacement RTX 6000D."""
import argparse
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
OLD=ROOT/"huginn-0125_v2"
GPU=os.environ["EXPECTED_GPU_UUID"]
HUG="huginn-0125"

import eval_final_h as e
S=e.signed

@contextmanager
def fresh_native(folder):
    original=e.ev.locked_references
    archive=e.expanded.materialize_mmlu_refs
    def no_archive(name,ref,subdir,n):
        # The standard evaluator falls back to a fresh Native archive when there is no eligible input archive.
        empty=folder/"no_historical_references"/subdir
        assert not empty.exists()
        return {"native":empty/"Native.jsonl.gz","beta045":empty/"Beta045.jsonl.gz"}
    e.ev.locked_references=no_archive
    e.expanded.materialize_mmlu_refs=lambda *args,**kwargs:{}
    try:
        yield
    finally:
        e.ev.locked_references=original
        e.expanded.materialize_mmlu_refs=archive

def setup(name):
    out=OUT/name
    out.mkdir(parents=True,exist_ok=True)
    device=torch.cuda.get_device_properties(0)
    assert str(device.uuid)==GPU and device.name=="NVIDIA RTX 6000D"
    e.merge(out/"DEVICE_LOCK.json",{"model":name,"gpu":"NVIDIA RTX 6000D","gpu_uuid":GPU,
                                    "unfinished_endpoint_pairing":"Native and H replayed locally on this GPU",
                                    "torch":torch.__version__,"torch_cuda":torch.version.cuda})
    e.p.input_path=e.expanded.local_input
    if name==HUG:
        sys.path.insert(0,str(OLD))
        import huginn_v2 as hv
        prior=OLD/"step24"
        lock=S.read(prior/"LOCKED.json")
        assert lock["selected"]["write_step"]==24
        assert lock["selected"]["controller_sha256"]=="c760d847313a3bf67203e36f4a53e5f7c4d003b66e16afa9557b05a7f1c2e005"
        backend,ref,_=hv.load()
        old=e.signed.read(prior/"GENERATION_COMPLETE.json")
        assert set(old["generation"])==set(e.LONG)
        e.merge(out/"GENERATION_COMPLETE.json",old)
        data=hv.model_data(backend,ref,out,lock)
        return data,hv.bind_site(backend,24)
    original=ROOT/name
    held=S.read(original/"COMPLETE.json")
    assert (out/"COMPLETE.json").is_file() is False or S.read(out/"COMPLETE.json")==held
    e.merge(out/"COMPLETE.json",held)
    data=e.verified_model(name)
    return (*data[:5],out,data[6]),nullcontext()

def run(name,wave):
    stem=OUT/name
    milestone={"wave1":"COMPLETE.json","wave2a":"WAVE2A_COMPLETE.json","wave2b":"WAVE2B_COMPLETE.json"}[wave]
    if (stem/milestone).is_file():
        return
    with torch.inference_mode():
        inputs,site=setup(name)
        with site,fresh_native(stem):
            if wave=="wave1":
                assert name==HUG
                e.wave1(name,inputs)
            elif wave=="wave2a":
                e.wave2a(name,inputs)
            else:
                backend,net,k,kind,ref,out,lock=inputs
                previous=S.read(out/"WAVE2A_COMPLETE.json")
                assert previous["model"]==name and previous["complete_benchmarks"]==19
                assert previous["controller_sha256"]==lock["selected"]["controller_sha256"]
                assert previous["inputs"]==e.expanded.audit_inputs()
                work=out/"wave2b"
                work.mkdir(exist_ok=True)
                scores=e.ev.generation(backend,net,name,ref,work,k,kind,tasks=("mmlu_pro",))
                assert scores["mmlu_pro"]["n"]==12032
                assert "native" in scores["mmlu_pro"]["accuracy"]
                S.store(out/"WAVE2B_COMPLETE.json",{"model":name,"complete_benchmarks":20,
                    "controller_sha256":previous["controller_sha256"],"inputs":previous["inputs"],"mmlu_pro_greedy":scores["mmlu_pro"]})
    assert (stem/milestone).is_file(),(name,wave)
    print("RTX6000D_RESUME_COMPLETE",name,wave,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=(HUG,"qwen2.5-7b","llama-3.1-8b"))
    parser.add_argument("wave",choices=("wave1","wave2a","wave2b"))
    args=parser.parse_args()
    run(args.model,args.wave)
