"""Search the bounded, available fit history for MCScript and IMDb family aliases."""

from argparse import ArgumentParser
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "approval_packet"))
import trace_prior_fits as base
from story_witnesses import rules


def main(args):
    base.PATTERNS = {
        "mcscript_native_family": r"\bmc[-_ ]?script(?:[-_ ]?[12](?:[.]0)?)?\b",
        "imdb_native_family": r"\b(?:acl[-_ ]?)?imdb(?:[-_ ]?reviews?)?\b|\blarge movie review dataset\b",
        "sentiment_relatives": r"\b(?:sst[-_ ]?[25]?|rotten[-_ ]?tomatoes|stanford sentiment treebank|rt[-_ ]?polarity|amazon[-_ ]?polarity|yelp[-_ ]?(?:polarity|review))\b",
    }
    metadata = base.actual_archive_metadata(args.repository)
    scanned = {version: base.scan_code(args.repository, version) for version in ("V3", "V4", "V5")}
    prior = base.earlier_local()
    queue = base.v6_records(args.v6)
    families = set(metadata["V3"]["complete_named_locked_source_families"]) | set(metadata["V4"]["complete_named_T4_training_frame"]) | (
        metadata["V4"]["T5_locked_sources"].keys() | metadata["V5"]["track_B_named_full_pool_sizes"].keys())
    data = {"status": "BOUNDED_PRIOR_FIT_EVIDENCE_ONLY", "approval": False, "archive_coverage": metadata,
            "candidate_family_names_in_declared_training_frames": sorted(families & {"mcscript", "mcscript2", "imdb", "aclImdb"}),
            "code_archives": scanned, "earlier_local_code": prior, "local_v6_queue_code": queue,
            "scope": "Named actual fit metadata and scoped code aliases. Publication and preparation references are classified separately from proof of actual fit. Private old hosts' per-job reads and training subsets are unavailable, and model pretraining exposure is unknown.",
            "source_or_target_gold_and_outcomes_opened": False}
    rules.dump(args.out, data)
    print(rules.sha(args.out), {v: list(row["alias_hits"]) for v, row in scanned.items()}, data["candidate_family_names_in_declared_training_frames"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--repository", type=Path, required=True)
    cli.add_argument("--v6", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
