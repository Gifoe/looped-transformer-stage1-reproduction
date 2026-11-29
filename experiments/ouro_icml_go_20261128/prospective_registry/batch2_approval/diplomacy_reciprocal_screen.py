"""Compare Diplomacy against pinned reference inputs and the inherited fidelity frame."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

from audit_diplomacy_sender_parent import PROJECT, eligibility, game_data, normalized
from civilcomments_wilds_joint_screen import (
    ARTICLE_FILE, BINDINGS, CATALOG, CATALOG_SHA, FROZEN, HISTORICAL_FIELDS, HISTORY, HISTORY_SHA,
    JOINT_SHA, MCSCRIPT_SHA, MEMBERSHIP_SHA, PARENT_NAMES, REG, ROLE, TARGET,
    Comparator, catalog_rows, checked_rows, frozen_sources, history_rows, quail_rows, safe_load, source_pool,
)
from civilcomments_wilds_held_overlap import sha_path
from prospective_fidelity.build_fidelity import Protection, history, read_reference_catalog
from prospective_fidelity.check_quail_voa_frame import articles_and_bank


HERE = Path(__file__).resolve().parent
PRIVATE = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/Diplomacy-20261128'
SIGNED = '6f2eb8bfeb946f2662b107eefe194e1283f9083f68aa717b8a39f8b29daccb10'
NATIVE = 'c62808a9ead43643904427e733a79e1e447acfe1f425d76daee6aba9db8a8d26'


def write_result(path, value):
    body = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    if path.exists():
        sha_path(path, sha256(body).hexdigest())
    else:
        with path.open('xb') as target:
            target.write(body)
    return sha256(body).hexdigest()


class Screen:
    def __init__(self, candidates):
        self.rows = candidates
        self.lookup = Comparator([{'text': row['message']} for row in candidates])
        self.words16 = defaultdict(set)
        self.anchor = set()
        for idx, row in enumerate(candidates):
            for phrase in history.grams(history.norm(row['message']), 16):
                self.words16[phrase].add(idx)
                self.anchor.add(phrase[:3])
        self.by_scope = {}
        self.direct = set()

    def events(self, text):
        for idx, rule in self.lookup.match(normalized(text)):
            for row in self.lookup.row_indices[idx]:
                yield row, rule
        words = history.norm(text)
        if len(words) < 16 or not self.anchor:
            return
        shared = set()
        for pos in range(len(words) - 15):
            if words[pos:pos + 3] in self.anchor:
                shared.update(self.words16.get(words[pos:pos + 16], ()))
        for row in sorted(shared):
            yield row, 'same_contiguous_16_words'

    def scan(self, scope, source, count, binding):
        lines = 0
        witnesses = set()
        for identity, group, fields, diagnostic in source:
            lines += 1
            for field, value in fields:
                for index, rule in self.events(value):
                    witnesses.add((index, str(identity), group, field, rule, field in diagnostic))
        if count is not None and lines != count:
            raise ValueError(f'Expected {count} rows for {scope}, saw {lines}')
        direct = {event[0] for event in witnesses if not event[5]}
        self.direct.update(direct)
        self.by_scope[scope] = {
            'rows': lines, 'reference_sha256': binding,
            'candidate_message_witnesses': len(direct),
            'counterpart_rows': len({event[1] for event in witnesses if not event[5]}),
            'counterpart_groups_when_available': len({event[2] for event in witnesses if event[2] is not None and not event[5]}),
            'events_by_rule': dict(Counter(event[4] for event in witnesses)),
            'witness_sha256': write_result(PRIVATE / f'{scope}.json', [
                (self.rows[i]['id'], identity, group, field, rule, diagnostic)
                for i, identity, group, field, rule, diagnostic in sorted(witnesses, key=repr)]),
        }
        print(f'{scope}: {lines} input rows, {len(direct)} matching messages', flush=True)


def pool_rows(pool):
    for row in pool:
        texts = [('stem', row['question']), ('passage', row['context'])]
        texts.extend(('option', value) for value in row['options'])
        yield row['id'], row['doc_group'], texts, frozenset({'option'})


def fidelity(candidates):
    articles, excluded, selected = articles_and_bank()
    matcher = Protection(sorted(articles), articles)
    for row in candidates:
        matcher.protect('diplomacy_message', row['id'], (), (row['message'],), (), (), (), ())
    hits = {item: matcher.all_matches(item) for item in articles if matcher.all_matches(item)}
    witnesses = [{'article': item, 'rules': [[kind, ref] for (_, kind), ref in sorted(rules.items())]}
                 for item, rules in sorted(hits.items())]
    return {
        'starting_articles': len(articles), 'v5_selected_articles': len(selected),
        'matched_articles': len(hits), 'affected_v5_selected_articles': len(hits.keys() & selected),
        'additional_matches_outside_original_v5_exclusions': len(hits.keys() - excluded),
        'articles_with_16_word_witness': len(matcher.sixteen),
        'private_witness_sha256': write_result(PRIVATE / 'fidelity_article_witnesses.json', witnesses),
    }


def run(repo):
    sha_path(PROJECT / 'PROSPECTIVE_DIPLOMACY_HH_AND_V6_MASK_DECISION.md', SIGNED)
    base = safe_load(HERE / 'DIPLOMACY_SENDER_NATIVE_CPU.json', NATIVE)
    partitions, _ = game_data(repo)
    candidates, _ = eligibility(partitions)
    if len(candidates) != base['scoped_survivors']:
        raise ValueError('Native scoped survivor replay differs')
    PRIVATE.mkdir(exist_ok=True)
    screen = Screen(candidates)
    sha_path(CATALOG, CATALOG_SHA)
    _, catalog = read_reference_catalog(CATALOG)
    targets = safe_load(REG / 'target_roles_cpu/TARGET_ROLE_INVENTORY.json', TARGET)['role_assignments']
    for name, spec in catalog.items():
        screen.scan(name, catalog_rows(spec, (PARENT_NAMES | ROLE).get(name, name), targets.get(name)),
                    spec['rows'], spec['sha256'])
    four = safe_load(REG / 'JOINT_ROLE_OVERLAP_4_SOURCE_DRAFT.json', JOINT_SHA)
    mcscript = safe_load(HERE / 'MCSCRIPT2_JOINT_QUARANTINE_RECEIPT.json', MCSCRIPT_SHA)
    for family in ('snips', 'convabuse', 'mcscript'):
        pool, _, digest = source_pool(family, family, PRIVATE.parent, four, mcscript)
        screen.scan(f'eligible_{family}', pool_rows(pool), len(pool), digest)

    membership = safe_load(HERE / 'QUAIL_VOA_MEMBERSHIP_FREEZE.json', MEMBERSHIP_SHA)
    quail_digest = membership['custody_only_payloads'][ARTICLE_FILE]
    quail = checked_rows(FROZEN / ARTICLE_FILE, quail_digest)
    screen.scan('quail_voa_88_article_parent', quail_rows(quail), 1672, quail_digest)
    civil = frozen_sources()
    civil_binding = {path.name: digest for path, digest in BINDINGS.items() if path.name.startswith('CIVILCOMMENTS')}
    screen.scan('civilcomments_registered_held_survivors', ((row['id'], tuple(row['article']),
                (('comment', row['text']),), frozenset()) for row in civil), len(civil), civil_binding)

    sources = safe_load(HISTORY, HISTORY_SHA)['sources']
    for pos, spec in enumerate(sources):
        fields = HISTORICAL_FIELDS[spec['name'].split(':', 1)[0]]
        screen.scan(f'history_{pos:03d}', history_rows(spec, fields), spec.get('rows'), spec['sha256'])
        screen.by_scope[f'history_{pos:03d}'].update(archive_name=spec['name'], coverage_class=spec['coverage_class'])

    matches = Counter(candidates[index]['game'] for index in screen.direct)
    starting = Counter(row['game'] for row in candidates)
    result = {
        'status': 'SCOPED_RECIPROCAL_WITNESSES_FOR_REVIEW', 'candidate_messages': len(candidates),
        'reference_receipts': screen.by_scope, 'reference_projections': len(screen.by_scope),
        'messages_with_direct_evidence': len(screen.direct),
        'by_game': {game: {'native_scope': count, 'messages_with_direct_evidence': matches[game]}
                    for game, count in sorted(starting.items())},
        'fidelity': fidelity(candidates),
        'bindings': {'native_audit': NATIVE, 'signed_review': SIGNED, 'v5_catalog': CATALOG_SHA,
                     'history_manifest': HISTORY_SHA, 'runner': sha_path(Path(__file__))},
        'whole_game_ancestry_adjudicated': False, 'source_roster_approved': False,
        'fidelity_bank_reissued': False, 'gpu_or_model_forward': False,
    }
    print(write_result(HERE / 'DIPLOMACY_RECIPROCAL_SCOPE.json', result), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    run(parser.parse_args().repo)
