"""Stage pinned historical E8 snapshots while the preceding GPU jobs run."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from e8_archive import BACKBONES


PINS=("ouro-1.4b-thinking","ouro-2.6b-thinking","qwen2.5-1.5b","qwen2.5-7b","llama-3.1-8b")
REVISIONS=("3aaa2224253a92ca45cf2e3d427c360e1ef9c93d","f1edd81e7ac41355db670500ceaf204e0f73af68",
           "8faed761d45a263340a0528343f099c05c9a4323","d149729398750b98c0af14eb82c78cfe92750796",
           "1f47e50cdbe801ad8a5174156ec3a0655108fb9f")
LARGE={"qwen2.5-7b","llama-3.1-8b"}
PATTERNS=("*.safetensors","*.json","*.py","tokenizer*","vocab*","merges*","*.model")


def atomic_write(path,data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(data,encoding="utf-8")
    tmp.replace(path)


def run(args):
    api=HfApi()
    entries={row.split("\t",1)[0]:row for row in args.inventory.read_text().splitlines() if row}
    receipt=args.inventory.with_name("E8_FETCHED_SNAPSHOTS.json")
    saved=json.loads(receipt.read_bytes()) if receipt.exists() else {}
    for key,rev in zip(PINS,REVISIONS,strict=True):
        repo=BACKBONES[key][0]
        cache=args.large if key in LARGE else args.cache
        cache.mkdir(parents=True,exist_ok=True)
        info=api.model_info(repo,revision=rev,files_metadata=True,token=False,timeout=30)
        if info.sha!=rev:
            raise ValueError(f"Requested {repo} revision changed")
        shards={file.rfilename:file.size for file in info.siblings if file.rfilename.endswith(".safetensors")}
        if not shards or any(not size for size in shards.values()):
            raise ValueError(f"Missing official weight size for {repo}")
        snapshot=Path(snapshot_download(repo_id=repo,revision=rev,allow_patterns=PATTERNS,
                                        cache_dir=cache,max_workers=4,token=False))
        if snapshot.name!=rev or not (snapshot/"config.json").is_file() or any(
                not (snapshot/file).is_file() or (snapshot/file).stat().st_size!=size for file,size in shards.items()):
            raise ValueError(f"Incomplete immutable checkpoint for {repo}")
        entries[key]="\t".join((key,str(snapshot),rev,""))
        saved[key]={"repository":repo,"revision":rev,"weight_bytes":sum(shards.values()),"shards":shards}
        atomic_write(receipt,json.dumps(saved,indent=2)+"\n")
        atomic_write(args.inventory,"\n".join(entries.values())+"\n")
        print("E8_SNAPSHOT_READY",key,rev,sum(shards.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("inventory","cache","large"):
        p.add_argument(f"--{arg}",type=Path,required=True)
    run(p.parse_args())
