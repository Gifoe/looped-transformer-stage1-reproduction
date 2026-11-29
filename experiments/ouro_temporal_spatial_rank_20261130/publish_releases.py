"""Publish finished GPU release bundles to the experiment's GitHub branch."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath
import subprocess
import time


BRANCH="research/temporal-spatial-rank-20261130"
STAGES=("e4","e6","e5","e7","e8")
REPOSITORY="Gifoe/looped-transformer-stage1-reproduction"
EXPERIMENT=Path(__file__).resolve().parent


def git(*arguments):
    return subprocess.check_output(["git","-c","gc.auto=0",*arguments],cwd=EXPERIMENT)


def signature(stream):
    hashed=sha256()
    size=0
    for block in iter(lambda:stream.read(1<<20),b""):
        size+=len(block)
        hashed.update(block)
    return {"bytes":size,"sha256":hashed.hexdigest()}


def matches(path,expected):
    if not path.is_file() or path.stat().st_size!=expected["bytes"]:
        return False
    with path.open("rb") as source:
        return signature(source)==expected


def local_manifest(stage):
    return EXPERIMENT/"results"/stage/f"{stage.upper()}_RELEASE.json"


def remote_manifest(remote,root,stage):
    directory=root/"releases"/stage
    try:
        with remote.open(str(directory/local_manifest(stage).name),"rb") as source:
            data=source.read()
    except FileNotFoundError:
        return None
    manifest=json.loads(data)
    if manifest.get("status")!=f"COMPLETE_{stage.upper()}" or not manifest.get("files"):
        raise ValueError(f"The server did not seal {stage}")
    return directory,data,manifest["files"]


def materialize(remote,directory,stage,data,files):
    manifest=local_manifest(stage)
    result=[]
    for name,expected in files.items():
        rel=PurePosixPath(name)
        if rel.is_absolute() or not rel.parts or ".." in rel.parts or "\\" in name:
            raise ValueError(f"Invalid release path {name}")
        target=manifest.parent.joinpath(*rel.parts)
        if not matches(target,expected):
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_name(f".{target.name}.transfer")
            remote.get(str(directory/rel),str(tmp),prefetch=True)
            if not matches(tmp,expected):
                raise ValueError(f"Transferred bytes differ from the release manifest at {name}")
            tmp.replace(target)
        result.append(target)
    if not manifest.exists() or manifest.read_bytes()!=data:
        tmp=manifest.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.replace(manifest)
    return [manifest,*result]


def publish(stage,paths):
    relative=[p.relative_to(EXPERIMENT).as_posix() for p in paths]
    git("add","--",*relative)
    if git("diff","--cached","--name-only","--",*relative).strip():
        git("commit","--only","-m",f"Publish completed {stage.upper()} research evidence","--",*relative)
    revision=git("rev-parse","HEAD").decode().strip()
    for path in paths:
        top=git("rev-parse","--show-prefix").decode().strip()
        object_path=f"{revision}:{top}{path.relative_to(EXPERIMENT).as_posix()}"
        with subprocess.Popen(["git","show",object_path],cwd=EXPERIMENT,stdout=subprocess.PIPE) as process:
            actual=signature(process.stdout)
            if process.wait() or not matches(path,actual):
                raise ValueError(f"Local release and Git object differ for {path.name}")
    ref=f"refs/heads/{BRANCH}"
    observed=git("ls-remote","origin",ref).decode().split()
    if not observed or observed[0]!=revision:
        git("push","origin",f"HEAD:{BRANCH}")
        observed=git("ls-remote","origin",ref).decode().split()
        if not observed or observed[0]!=revision:
            raise RuntimeError(f"Could not verify the pushed evidence for {stage}")
    print("RELEASE_GITHUB_VERIFIED",stage.upper(),revision,len(paths),flush=True)


def run(args):
    if git("branch","--show-current").decode().strip()!=BRANCH or REPOSITORY not in git("remote","get-url","origin").decode():
        raise ValueError("Publication requires the authorized experiment branch and origin")
    spec=importlib.util.spec_from_file_location("private_release_transport",args.transport)
    access=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(access)
    pending=list(args.stage or STAGES)
    while pending:
        try:
            with access.connect() as connection, connection.open_sftp() as remote:
                for stage in pending.copy():
                    finished=remote_manifest(remote,args.remote_root,stage)
                    if finished is None:
                        continue
                    paths=materialize(remote,finished[0],stage,finished[1],finished[2])
                    publish(stage,paths)
                    pending.remove(stage)
        except (ConnectionError,TimeoutError) as error:
            if args.once:
                raise
            print("RELEASE_NETWORK_RETRY",type(error).__name__,flush=True)
        if args.once:
            if pending:
                print("RELEASE_PENDING",*pending,flush=True)
            return
        if pending:
            time.sleep(30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport",type=Path,required=True)
    parser.add_argument("--remote-root",type=PurePosixPath,required=True)
    parser.add_argument("--stage",action="append",choices=("e3",*STAGES))
    parser.add_argument("--once",action="store_true")
    run(parser.parse_args())
