import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest

import audit_registry as audit


def row(item_id, family, question, context='', options=('yes', 'no'), split='train', doc=None):
    stem_key, context_key = map(audit.normalized, (question, context))
    return dict(id=item_id, family=family, question=question, context=context, options=list(options), split=split,
                stem_key=stem_key, context_key=context_key, doc_group=doc or item_id, native_id=item_id, gold=0,
                instruction='', revision_row={'path':'data.parquet', 'row':0},
                item_sha256=audit.hash_value(context_key, stem_key, sorted(map(audit.normalized, options))))


class RegistryTests(unittest.TestCase):
    def test_prefix_recall_against_brute_force(self):
        sets = [set(items) for n in range(1, 8) for items in itertools.combinations(range(8), n)]
        for a, b in itertools.combinations(sets, 2):
            if len(a & b) >= .80 * len(a | b):
                self.assertTrue(set(audit.prefix(a)) & set(audit.prefix(b)))

    def test_option_permutation_and_near_isolate_cross_partitions(self):
        content = 'A small fox walked slowly across the snow and found the path behind a large hill.'
        stem = 'What did the small fox discover while walking along the trail one morning?'
        train = row('x', 'family', stem, content)
        scan = audit.Overlap([train]); other = row('test', 'family', stem, content, options=('no','yes'), split='test')
        scan(other, 'native/test')
        self.assertIn(('native/test', 'same_normalized_item_or_option_permutation'), scan.flags[0])
        scan = audit.Overlap([train]); variant = row('test', 'family', stem, content.replace('large hill', 'large mountain'), split='test')
        scan(variant, 'native/test')
        self.assertIn(('native/test', 'context_key_near'), scan.flags[0])
        own = audit.Overlap([train]); own(train, 'native/train'); self.assertFalse(own.flags)

    def test_repeated_stem_without_matching_documents_is_diagnostic(self):
        stem = 'Which reply best continues this dialogue?'
        samples = [row(str(i), 'examples', stem, context + ' distinctly authored story about animals and woods')
                   for i, context in enumerate(('First', 'Second', 'Third'))]
        templates = audit.contextual_templates(samples)
        checked = audit.Overlap(samples, template_stems=templates)
        held = row('held', 'examples', stem, 'The afternoon was occupied by an entirely different event', split='test')
        checked(held, 'own/test')
        self.assertFalse(checked.flags)
        self.assertEqual(len(checked.template_hits), 3)
        same = row('copy', 'examples', stem, samples[0]['context'], split='test')
        checked(same, 'own/test')
        self.assertIn(('own/test', 'same_normalized_item_or_option_permutation'), checked.flags[0])

    def test_stable_whole_pool_group_draw_and_gold_separation(self):
        sample = [row(str(i), 'a', 'Question', doc=f'doc-{i // 5}') for i in range(1000)]
        shuffled = list(sample); random.Random('fixture').shuffle(shuffled)
        self.assertEqual(audit.stable_order(sample), audit.stable_order(shuffled))
        self.assertEqual(audit.first_panel(sample), audit.first_panel(shuffled))
        self.assertEqual(len(set(r['doc_group'] for r in audit.first_panel(sample)[:200])), 200)
        with tempfile.TemporaryDirectory() as path:
            target = Path(path)
            audit.export_source('a', sample, target / 'inputs', target / 'gold')
            blind = target / 'inputs/blind/a.jsonl'; gold = target / 'gold/a.jsonl'
            b = [json.loads(line) for line in blind.read_text().splitlines()]
            g = [json.loads(line) for line in gold.read_text().splitlines()]
            self.assertEqual([r['id'] for r in b], [r['id'] for r in g])
            self.assertTrue(all(set(r) == {'id','gold'} for r in g))
            self.assertTrue(all('gold' not in r and 'answer' not in r for r in b))


if __name__ == '__main__':
    unittest.main()
