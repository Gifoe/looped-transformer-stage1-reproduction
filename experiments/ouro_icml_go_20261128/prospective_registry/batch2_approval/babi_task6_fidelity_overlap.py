"""Check complete Task 6 English parent families against the inherited W103 frame."""

from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
import tarfile

import babi_task6_source_audit as source
from prospective_fidelity.build_fidelity import HISTORICAL_LOCK, history
from prospective_fidelity.check_quail_voa_frame import V5, articles_and_bank


OUTPUT = source.HERE / 'BABI_TASK6_NATIVE_FIDELITY_CPU.json'
MEMBER_HASHES = {
    'en-10k/qa6_yes-no-questions_train.txt': '602f379184bf3cb59660d0f7769d9c94ccdc1fc4d82dfe90bd460d985b1ff0c5',
    'en-10k/qa6_yes-no-questions_test.txt': 'b108b16f1eccbd1c24df6dca2649079a7b2f10af7fd12d4c45a3393802de59e3',
}


def main():
    path = source.CUSTODY / 'babi-parlai-author.tar.gz'
    source.checked(path, source.RELEASE)
    source.checked(source.PROJECT / 'PROSPECTIVE_BABI_RELEASE_SCOPE_ADDENDUM.md', source.SCOPE)
    native = []
    with tarfile.open(path) as archive:
        for name, expected in MEMBER_HASHES.items():
            member = f'{source.ROOT}/{name}'
            blob = archive.extractfile(member).read()
            if source.digest(blob) != expected:
                raise ValueError('Original English 10k protected Task 6 parent differs')
            native.extend(source.parse(blob, member))
    if (len(native), len(source.rows(native))) != (2200, 11000):
        raise ValueError('Unexpected complete Task 6 parent census')
    fields = list(source.episode_fields(native))
    fields.extend({'story': q['story'], 'id': q['id'], 'field': 'query', 'message': q['stem']} for q in source.rows(native))
    fields.extend({'story': e['id'], 'id': e['id'], 'field': 'ordered_facts',
                   'message': '\n'.join(sentence for kind, sentence in e['entries'] if kind == 'fact')} for e in native)
    gram8 = defaultdict(set)
    for index, row in enumerate(fields):
        for gram in history.grams(history.norm(row['message']), 8):
            gram8[gram].add(index)
    anchors8 = {words[:3] for words in gram8}
    matcher = source.Screen(fields)
    articles, previous_exclusion, previous_selected = articles_and_bank()
    protected = defaultdict(set)
    for identity, article in articles.items():
        for field, text in (('title', article.title), ('body', article.body), ('supplied_with_heading', article.supplied_text)):
            for idx, rule in matcher.events(text):
                protected[identity].add((field, idx, rule))
            words = history.norm(text)
            for pos in range(len(words) - 7):
                if words[pos:pos + 3] in anchors8:
                    for idx in gram8.get(words[pos:pos + 8], ()):
                        protected[identity].add((field, idx, 'same_contiguous_8_words'))
    witnessed_rules = defaultdict(set)
    raw_evidence = []
    for article, hits in sorted(protected.items()):
        for article_field, idx, rule in sorted(hits):
            row = fields[idx]
            witnessed_rules[rule].add(article)
            raw_evidence.append((article, article_field, row['story'], row['id'], row['field'], rule))
    digest = source.write_result(source.CUSTODY / 'BABI_W103_OVERLAP_WITNESSES.json', raw_evidence)
    data = {'status': 'CPU_FIDELITY_SCREEN_NO_BANK_CHANGE', 'signed_source_scope_sha256': source.SCOPE,
            'archive_sha256': source.RELEASE, 'task6_parent_member_sha256': MEMBER_HASHES,
            'runner_sha256': source.digest(Path(__file__).read_bytes()), 'historical_w103_corpus_lock_sha256': HISTORICAL_LOCK,
            'historical_fidelity_v5_lock_sha256': V5, 'checked_native_parent_stories': len(native),
            'checked_native_parent_questions': len(source.rows(native)), 'checked_fields_by_type': Counter(row['field'] for row in fields),
            'checked_w103_articles': len(articles), 'w103_articles_with_any_registered_hit': len(protected),
            'w103_matching_articles_by_rule': {rule: len(ids) for rule, ids in witnessed_rules.items()},
            'new_w103_hits_outside_v5_exclusions': len(protected.keys() - previous_exclusion),
            'v5_selected_articles_with_hits': len(protected.keys() & previous_selected), 'private_witness_sha256': digest,
            'scope': 'Full original English 10k Task 6 parent, including the train and both protected validation subsets by containment and the common test. Other sibling task grammars are native lineage references, outside the nominated source parent text projection.'}
    print(source.write_result(OUTPUT, data), flush=True)


if __name__ == '__main__':
    main()
