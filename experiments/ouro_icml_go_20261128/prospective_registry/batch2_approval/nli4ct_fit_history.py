"""Build the scoped prior-fit inventory for NLI4CT and Evidence Inference aliases."""

import argparse
import sys
from pathlib import Path


REGISTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGISTRY / 'approval_packet'))
import trace_prior_fits as archive


def main(args):
    archive.PATTERNS = {
        'nli4ct_family': r'\bnli[-_ ]?4[-_ ]?(?:ct|clinical[-_ ]?trials)(?:[-_ ]?p)?\b|\bmulti[-_ ]evidence natural language inference\b|\bsafe biomedical natural language inference\b',
        'evidence_inference_family': r'\bevidence[-_ ]inference(?:[-_ ][12](?:\.0)?)?\b|\binferring which medical treatments work\b',
        'clinicaltrials_registry': r'\bclinicaltrials\.gov\b|\bclinical[-_ ]trials?[-_ ](reports?|registry|data)\b',
    }
    metadata = archive.actual_archive_metadata(args.repository)
    for version, rows in (('V3', metadata['V3']['complete_named_locked_source_families']),
                          ('V4_T4', metadata['V4']['complete_named_T4_training_frame']),
                          ('V4_T5', metadata['V4']['T5_locked_sources']),
                          ('V5_B', metadata['V5']['track_B_named_full_pool_sizes']),
                          ('V5_A', metadata['V5']['track_A_unused_pool_sizes'])):
        metadata.setdefault('candidate_name_matches', {})[version] = sorted(
            token for token in rows if any(matches for matches in archive.match([token], token).values()))
    code = {version: archive.scan_code(args.repository, version) for version in ('V3', 'V4', 'V5')}
    earlier = archive.earlier_local()
    wave6 = archive.v6_records(args.v6)
    result = {'status': 'BOUNDED_PRIOR_FIT_EVIDENCE_NOT_ROLE_APPROVAL', 'archive_execution_frames': metadata,
              'archived_code': code, 'earlier_local': earlier, 'v6_own_documented_scope': wave6,
              'limits': ['A checked declared frame establishes its named populations. Candidate preparation or a code match would not establish execution.',
                         'Exact private historical row reads and out-of-tree or unpublished fit ledgers remain unavailable.',
                         'Base-model pretraining exposure is unknown.'],
              'project_labels_or_outcomes_read': False}
    archive.rules.dump(args.out, result)
    print(archive.rules.sha(args.out), {v: list(row['alias_hits']) for v, row in code.items()}, metadata['candidate_name_matches'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repository', type=Path, required=True)
    cli.add_argument('--v6', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    main(cli.parse_args())
