"""Bind the official full WikiText validation split to the archived V6 prefix."""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from e1_atlas import atomic, json_read


REPO="Salesforce/wikitext"
REVISION="b08601e04326c79dfdd32d625aee71d232d685c3"
FILE="wikitext-2-raw-v1/validation-00000-of-00001.parquet"


def prepare(args):
    path=hf_hub_download(REPO,FILE,repo_type="dataset",revision=REVISION,token=False)
    source=pq.read_table(path,columns=["text"])["text"].to_pylist()
    filtered=[s.strip() for s in source if len(s.strip())>=220 and not s.strip().startswith("=")]
    old=json_read(args.v6_cache)
    if len(old)!=1024 or filtered[:1024]!=old:
        raise ValueError("The pinned WikiText split does not reproduce the V6 filtered prefix")
    rows=[{"id":f"v6_wiki/audit/{i}","text":doc} for i,doc in enumerate(filtered)]
    document={"dataset":REPO,"revision":REVISION,"parquet":FILE,"n_source":len(source),"n_eligible":len(rows),
              "filter":"V6; strip, at least 220 characters, exclude headings", "max_tokens_per_row":192,"rows":rows}
    atomic(args.output,document)
    print("E7_WIKI_VALIDATION_READY",len(source),len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v6-cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    prepare(p.parse_args())
