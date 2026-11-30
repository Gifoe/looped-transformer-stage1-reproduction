"""Deliver successive N2–N4 result bundles to the authorized branch."""
import argparse
from pathlib import Path, PurePosixPath

from publish_releases import run


PHASES = ("n2", "n3", "n4")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--remote-root", type=PurePosixPath, required=True)
    parser.add_argument("--stage", action="append", choices=(*PHASES, "n4_official7"))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    args.stage = args.stage or PHASES
    run(args)
