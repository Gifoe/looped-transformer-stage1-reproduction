"""Wait for M1–M6 closure, then release the primary benchmark by priority."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from protocol import BASE, BENCHMARKS, EXACT, HUGINN, MODELS, read, required_mechanism, write
from release_primary import release_phase


PRIORITY_MODELS=("ouro-1.4b-thinking","ouro-2.6b-thinking",HUGINN,BASE,"ouro-2.6b",
                 "qwen2.5-1.5b","qwen2.5-7b","llama-3.1-8b")


def tasks_for(priority):
    tasks=[name for name,t in BENCHMARKS.items() if t[-1]==priority]
    return tasks+["mmlu_content"] if "mmlu" in tasks else tasks


def gpu_available():
    running=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
    return not running.strip()


def update(path,status):
    if not path.is_file() or read(path)!=status:
        write(path,status)
        print("QUEUE_STATUS",status,flush=True)


def execute(args,model,script,extra):
    root=Path(__file__).resolve().parent
    entry=read(args.inventory)["models"][model]
    paths=[str(root),str(args.temporal/"code"),str(args.v6)]
    if entry["runtime"]:
        paths.insert(0,entry["runtime"])
    env={**os.environ,"PYTHONNOUSERSITE":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "PYTHONPATH":os.pathsep.join(paths),"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}
    cmd=[sys.executable,"-u",str(root/script),"--model",model]
    for key in ("v6","temporal","inventory","output","mechanistic"):
        cmd.extend((f"--{key}",str(getattr(args,key))))
    return subprocess.run([*cmd,*extra],env=env,check=False).returncode


def run(args):
    status_path=args.output/"PRIMARY_QUEUE_STATUS.json"
    while pending:=required_mechanism(args.mechanistic):
        update(status_path,{"status":"waiting_for_m1_m6","pending":pending,"gpu_started":False})
        time.sleep(60)
    for priority in range(3):
        done=set()
        while len(done)<len(MODELS):
            waiting=[]
            for model in PRIORITY_MODELS:
                if model in done:
                    continue
                depth=MODELS[model][2]
                output=args.output/"primary"/model/f"k{depth}"
                if all((output/task/"COMPLETE.json").is_file() for task in tasks_for(priority)):
                    release_phase(args.output,model,priority,tasks_for(priority))
                    done.add(model)
                    continue
                ready=model in EXACT or (args.output/"controllers"/model/"WEIGHT_LOCK.json").is_file()
                recovery=args.output/"recovery_records"/f"{model}.json"
                if not ready and not recovery.is_file():
                    waiting.append(model)
                    continue
                while not gpu_available():
                    update(status_path,{"status":"waiting_for_idle_gpu","priority":priority,"next_model":model})
                    time.sleep(60)
                update(status_path,{"status":"running_primary" if ready else "rebuilding_unrecoverable_weight",
                                    "priority":priority,"model":model})
                if not ready:
                    code=execute(args,model,"refit.py",["--recovery-record",str(recovery)])
                    if code:
                        update(status_path,{"status":"failed_refit","model":model,"exit_code":code})
                        raise SystemExit(code)
                code=execute(args,model,"run_primary.py",["--priority",str(priority)])
                if code:
                    update(status_path,{"status":"failed_primary","model":model,"priority":priority,"exit_code":code})
                    raise SystemExit(code)
                release_phase(args.output,model,priority,tasks_for(priority))
                done.add(model)
            if waiting:
                update(status_path,{"status":"waiting_for_checkpoint_recovery","priority":priority,"pending":waiting})
                time.sleep(60)
    update(status_path,{"status":"primary_complete","model_task_cells":len(MODELS)*len(BENCHMARKS)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("v6","temporal","inventory","output","mechanistic"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    run(parser.parse_args())
