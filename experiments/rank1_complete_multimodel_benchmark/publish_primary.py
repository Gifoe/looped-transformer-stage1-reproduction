"""Publish every sealed primary model-stage through the existing SSH publisher."""
import argparse
import importlib.util
from pathlib import Path, PurePosixPath

from protocol import MODELS


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publisher",type=Path,required=True)
    parser.add_argument("--transport",type=Path,required=True)
    parser.add_argument("--remote-root",type=PurePosixPath,required=True)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location("rank1_publisher",args.publisher)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BRANCH="research/rank1-complete-multimodel-benchmark"
    module.EXPERIMENT=Path(__file__).resolve().parent
    args.phase=[f"p{p}-{model}" for p in range(3) for model in MODELS]
    module.run(args)
