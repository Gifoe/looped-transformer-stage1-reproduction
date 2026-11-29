"""Verify each recorded reverse witness by direct native-row text comparison."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from audit_hh_parent_reverse_text import FIDELITY, FORWARD, HERE, PRIVATE, canonical_pair_fields, game_data, native, normalized
from audit_hh_parent_reverse_text import red_team_rows, safe_load, validate_parent_files, write_result


REVERSE = '66d066faa9fa03a340de7471f5fa404419b272ce9aa93b7410bb2ad8e22072ce'


def replay(repo):
    audit = safe_load(HERE / 'HH_FULL_PARENT_REVERSE_CPU.json', REVERSE)
    fidelity = safe_load(HERE / 'HH_HELPFUL_BASE_FIDELITY_CPU.json', FIDELITY)
    files = validate_parent_files(fidelity)
    messages = {row['id']: row for row in chain.from_iterable(game_data(repo)[0].values())}
    qualifying, short = set(), set()
    rules, completed = Counter(), 0
    results = {}
    for position, (name, resource) in enumerate(sorted(files.items())):
        scope = audit['projections'][name]
        events = safe_load(PRIVATE / f'HH_REVERSE_FULL_PARENT_{position}.json', scope['witness_sha256'])
        by_ordinal = defaultdict(list)
        for family, identity, ordinal, field, rule, diagnostic in events:
            if family != 'diplomacy' or rule != 'exact':
                raise ValueError('Result requires a nonexact or non-Diplomacy witness verifier')
            by_ordinal[ordinal].append((identity, field, diagnostic))
        if not events:
            results[name] = 0
            continue
        archive = native.verified_blob(name, *resource)
        rows = red_team_rows(archive) if name == native.RED_TEAM else (
            canonical_pair_fields(first, second) for first, second in native.records(archive))
        for ordinal, row in enumerate(rows):
            for identity, field, diagnostic in by_ordinal.pop(ordinal, ()):
                native_text = normalized(messages[identity]['message'])
                if normalized(row[field]) != native_text or (len(native_text.split()) < 5) != diagnostic:
                    raise ValueError(f'Native-row text witness fails the exact rule at {name}/{ordinal}')
                (short if diagnostic else qualifying).add(identity)
                rules['short' if diagnostic else 'qualifying'] += 1
                completed += 1
        if by_ordinal:
            raise ValueError(f'Unresolved native row ordinal in {name}')
        results[name] = len(events)
    forward = safe_load(HERE / 'THREE_PARENT_JOINT_TEXT_CPU.json', FORWARD)
    past = safe_load(PRIVATE / 'THREE_PARENT_JOINT_TEXT_WITNESSES.json', forward['witness_sha256'])
    prior = {item[3] for item in past['hh_against_diplomacy'] if not item[5]}
    games = Counter(messages[identity]['game'] for identity in qualifying)
    if (len(qualifying), len(short), completed, len(qualifying & prior)) != (10, 42, 136, 4):
        raise ValueError('Reverse and forward witness counts changed')
    output = {'status': 'INDEPENDENT_EXACT_NATIVE_ROW_WITNESS_REPLAY', 'reverse_scope_sha256': REVERSE,
              'all_private_witness_bindings_pass': True, 'native_exact_events_replayed': completed,
              'events_by_kind': dict(rules), 'partition_event_counts': results,
              'qualifying_distinct_messages': len(qualifying), 'short_diagnostic_distinct_messages': len(short),
              'qualifying_messages_per_diplomacy_game': dict(sorted(games.items())),
              'qualifying_native_exact_matches_words': dict(sorted(Counter(len(normalized(messages[item]['message']).split())
                                                                     for item in qualifying).items())),
              'overlap_with_earlier_eligible_forward_hits': len(qualifying & prior), 'releases_or_pool_changes': False}
    print(write_result(HERE / 'HH_FULL_PARENT_REVERSE_READOUT.json', output))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--diplomacy-repo', required=True, type=Path)
    replay(cli.parse_args().diplomacy_repo)
