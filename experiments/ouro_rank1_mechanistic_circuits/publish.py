"""Publish sealed experiment milestones using the authorized SSH bridge."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PurePosixPath
import subprocess
import time


BRANCH="research/rank1-mechanistic-circuits"
EXPERIMENT=Path(__file__).resolve().parent
PHASES=("m1_core","m2","m3_components","m1_full_core","m3_full_core","m3_routing","m4_state",
        "selectivity","ica_basis","ica_basis_polar","ica_causal","m3_full_all","m1_full_all","m3_semantic",
        "m1_generation","m5_geometry","ica_alignment","selectivity_arc_c_k2","selectivity_arc_c_k4",
        "selectivity_polarity","m5_protocol","selectivity_arc_full","matched_response","ica_recovery")


def git(*args):
    return subprocess.check_output(["git","-c","gc.auto=0",*args],cwd=EXPERIMENT,text=True).strip()


def git_network(*args):
    command=["git","-c","gc.auto=0",*args]
    transient=("ssl/tls connection failed","failed to receive handshake","failed to connect",
               "could not resolve host","connection reset","operation timed out","early eof")
    for attempt in range(4):
        result=subprocess.run(command,cwd=EXPERIMENT,text=True,capture_output=True,check=False)
        if result.returncode==0:
            return result.stdout.strip()
        if attempt==3 or not any(marker in result.stderr.lower() for marker in transient):
            raise RuntimeError(f"git {args[0]} failed: {result.stderr.strip()}")
        time.sleep(2**attempt)


def publish(remote, root, phase):
    directory=root/"results"/"releases"/phase
    try:
        with remote.open(str(directory/"RELEASE.json"),"rb") as stream:
            manifest=stream.read()
    except FileNotFoundError:
        return False
    record=json.loads(manifest)
    if record["phase"]!=phase or not record["artifacts"]:
        raise ValueError(f"Unsealed result directory for {phase}")
    local=EXPERIMENT/"results"/phase
    local.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name in record["artifacts"]:
        rel=PurePosixPath(name)
        if rel.name!=name or not name or chr(92) in name:
            raise ValueError("Invalid published artifact filename")
        source=str(directory/name)
        target=local/name
        if target.is_file() and target.stat().st_size==remote.stat(source).st_size:
            paths.append(target)
            continue
        temporary=target.with_name(f".{name}.transfer")
        remote.get(source,str(temporary))
        temporary.replace(target)
        paths.append(target)
    (local/"RELEASE.json").write_bytes(manifest)
    paths.append(local/"RELEASE.json")
    names=[p.relative_to(EXPERIMENT).as_posix() for p in paths]
    git("add","--",*names)
    if git("diff","--cached","--name-only","--",*names):
        git("commit","--only","-m",f"Publish {phase} Rank-1 mechanism evidence","--",*names)
    revision=git("rev-parse","HEAD")
    ref="refs/heads/"+BRANCH
    git_network("push","origin","HEAD:"+BRANCH)
    remote_ref=git_network("ls-remote","origin",ref).split()
    if not remote_ref or remote_ref[0]!=revision:
        raise RuntimeError(f"Remote revision changed during publication of {phase}")
    print("PUBLISHED",phase,revision,len(paths),flush=True)
    return True


def run(args):
    if git("branch","--show-current")!=BRANCH or "Gifoe/looped-transformer-stage1-reproduction" not in git("remote","get-url","origin"):
        raise ValueError("Publication target differs from the experimental branch")
    spec=spec_from_file_location("private_ssh",args.transport)
    bridge=module_from_spec(spec)
    spec.loader.exec_module(bridge)
    remaining=list(args.phase or PHASES)
    while remaining:
        try:
            with bridge.connect() as ssh, ssh.open_sftp() as remote:
                for item in remaining.copy():
                    if publish(remote,args.remote_root,item):
                        remaining.remove(item)
        except (TimeoutError,ConnectionError) as exc:
            if args.once:
                raise
            print("NETWORK_RETRY",type(exc).__name__,flush=True)
        if args.once:
            break
        if remaining:
            time.sleep(30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport",type=Path,required=True)
    parser.add_argument("--remote-root",type=PurePosixPath,required=True)
    parser.add_argument("--phase",action="append",choices=PHASES)
    parser.add_argument("--once",action="store_true")
    run(parser.parse_args())
