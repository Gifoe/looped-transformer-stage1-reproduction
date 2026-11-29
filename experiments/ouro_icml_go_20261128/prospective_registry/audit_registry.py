"""Canonical source-pool export and label-free overlap audit for a prospective roster."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import html
import json
import math
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq

from fetch_inputs import sha

HERE = Path(__file__).resolve().parent
ORDER_SALT = 'ouro-prospective-family-pool-v1'
THRESHOLD = .80
WIDTH = 3


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def hash_value(*value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8', newline='\n')


def dump_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as write:
        for row in rows:
            write.write(canonical(row) + '\n')
    return sha(path)


def read_data(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def clean(text):
    return html.unescape(str(text or '')).strip()


def normalized(text):
    text = unicodedata.normalize('NFKC', clean(text)).casefold()
    return ' '.join(re.findall(r"[^\W_]+(?:['’][^\W_]+)?|[+−=<>%$]", text, re.UNICODE))


def indexed(value, options):
    if isinstance(value, bool):
        return int(value)
    if value is None or value == '':
        return None
    if str(value) in options:
        return options.index(str(value))
    if str(value).strip().lstrip('-').isdigit():
        return int(value)
    if re.fullmatch('[A-Ja-j]', str(value)):
        return ord(str(value).upper()) - 65
    return None


def split_answers(value):
    parts = re.split(r'\s*(?:[,;]\s*)?\(([A-J])\)\s*', value)
    return parts[0], parts[2::2]


def shortlist(raw, source):
    opts = raw.get('choices', raw.get('options', raw.get('endings', raw.get('answers', []))))
    labels = None
    gold = raw.get('answerKey', raw.get('answer_index', raw.get('answer', raw.get('label'))))
    doc = raw.get('context', raw.get('passage', raw.get('article', raw.get('premise', ''))))
    stem = raw.get('question', raw.get('question_stem', raw.get('query', raw.get('hypothesis', raw.get('text', '')))))
    parent = raw.get('document_id', raw.get('dialogue_id', raw.get('context_id')))
    item_id = raw.get('id', raw.get('idx', raw.get('question_id', raw.get('example_id'))))
    instruction = ''
    if source == 'wiqa':
        doc = '\n'.join(raw['question_para_step'])
        parent, item_id, gold = raw['metadata_para_id'], raw['metadata_question_id'], raw['answer_label_as_choice']
    elif source == 'mctest':
        doc = raw['story'].replace('\\newline', '\n')
        parent = raw['idx']['story']; item_id = f'{parent}:{raw["idx"]["question"]}'
        opts = raw['answer_options']
    elif source == 'dream':
        doc = '\n'.join(raw['dialogue']); opts = raw['choice']
        item_id = f'{parent}:{item_id}'
    elif source == 'mutual':
        stem = 'Which reply best continues the dialogue?'; gold = raw['answers']; parent = None
    elif source == 'quarel':
        stem, opts = split_answers(raw['question'])
    elif source == 'mcscript':
        raw_meta = json.loads(raw['metadata']); item_id = raw_meta['id']
        doc, stem = raw['inputs'].removeprefix('Story: ').rsplit('\nQuestion: ', 1)
        parent = raw_meta['split_group_id']; opts = raw['choices_list']; gold = raw['labels']
    elif source == 'quail':
        gold = raw['correct_answer_id']
        meta = raw.get('metadata') or {}
        parent = meta.get('url') or parent
    elif source == 'codah':
        stem = raw['question_propmt']; opts = raw['candidate_answers']; gold = raw['correct_answer_idx']
    elif source == 'casehold':
        stem = 'Which case holding supports the cited proposition?'
    elif source == 'math_qa':
        stem = raw['Problem']; gold = raw['correct']; opts = re.split(r'(?:^|,\s*)[a-e]\s*\)\s*', raw['options'])[1:]
    elif source == 'sciq':
        opts = [raw['correct_answer'], raw['distractor1'], raw['distractor2'], raw['distractor3']]
        doc = raw['support']; gold = 0
    elif source == 'cosmosqa':
        opts = [raw[f'answer{i}'] for i in range(4)]
    elif source == 'social_iqa':
        opts = [raw[f'answer{letter}'] for letter in 'ABC']; gold = int(raw['label']) - 1
    elif source == 'hellaswag':
        stem = raw['ctx']
    elif source == 'winogrande':
        stem = raw['sentence']; opts = [raw['option1'], raw['option2']]
        gold = int(raw['answer']) - 1 if raw['answer'] else None
    elif source == 'piqa':
        stem = raw['goal']; opts = [raw['sol1'], raw['sol2']]
    elif source == 'swag':
        doc = raw.get('sent1', ''); stem = raw.get('sent2', ''); opts = [raw.get(f'ending{i}', '') for i in range(4)]
    elif source == 'quartz':
        doc = raw['para']; parent = raw['para_id']
    elif source == 'logiqa':
        gold = raw['correct_option']
    elif source == 'reclor':
        gold = raw['label']; item_id = raw['id_string']
    elif source == 'medqa_usmle':
        gold = raw['answer_idx']
    elif source == 'medmcqa':
        opts = [raw['opa'], raw['opb'], raw['opc'], raw['opd']]; gold = raw.get('cop')
    elif source == 'aqua_rat':
        opts = [re.sub(r'^[A-E]\)\s*', '', option) for option in raw['options']]; gold = raw.get('correct')
    elif source == 'truthfulqa':
        opts = raw['mc1_targets']['choices']; gold = raw['mc1_targets']['labels'].index(1)
    elif source == 'svamp':
        stem = raw['Question']; doc = raw['Body']; item_id = raw['ID']; opts = []
    elif source == 'math500':
        stem = raw['problem']; opts = []
    elif source == 'abductive_nli':
        doc, stem = raw['observation_1'], raw['observation_2']
        opts = [raw['hypothesis_1'], raw['hypothesis_2']]
    elif source == 'squad':
        parent = raw['title']; opts = []
    elif source == 'boolq':
        opts = ['No', 'Yes']
    elif source == 'rte' or source == 'mrpc' or source == 'qqp':
        left, right = ('question1', 'question2') if source == 'qqp' else ('sentence1', 'sentence2')
        doc, stem = raw[left], raw[right]
    elif source == 'trec':
        gold = raw['coarse_label']
    elif source == 'snips':
        stem = raw['utterance']
    elif source in ('sst', 'sst2', 'cola', 'cola_primary'):
        stem = raw['sentence']
        if source == 'cola_primary':
            parent = raw['source_publication']
    elif source == 'maud':
        # The converted split exposes the gold answer, but has no label-blind option ontology.
        stem, doc = raw['question'], raw['text']; parent = raw['contract_name']; opts = []
    elif source == 'scifact':
        stem = raw.get('claim', raw.get('title', '')); doc = '\n'.join(raw.get('abstract', [])); opts = []
    elif source == 'liar':
        # This mirror collapses the official six-way ontology to binary; do not claim the original task.
        opts = []
    if source in ONTOLOGIES:
        opts, instruction = ONTOLOGIES[source]
    if isinstance(opts, dict):
        if 'text' in opts:
            labels, opts = opts['label'], opts['text']
        elif all(re.fullmatch('[A-J]', key) for key in opts):
            labels = sorted(opts); opts = [opts[key] for key in labels]
        else:
            opts = []
    if not isinstance(opts, (tuple, list)):
        opts = []
    opts = [clean(option) for option in opts]
    gold = labels.index(gold) if labels and gold in labels else indexed(gold, opts)
    return item_id, parent, clean(stem), clean(doc), opts, gold, instruction


ONTOLOGIES = {
    'snli': (['entailment', 'neutral', 'contradiction'], 'Classify the relationship between the premise and the hypothesis.'),
    'imdb': (['negative', 'positive'], 'Classify the sentiment of the movie review.'),
    'sst': (['negative', 'positive'], 'Classify the sentiment of the movie review excerpt.'),
    'sst2': (['negative', 'positive'], 'Classify the sentiment of the movie review excerpt.'),
    'snips': (['AddToPlaylist', 'BookRestaurant', 'GetWeather', 'PlayMusic', 'RateBook', 'SearchCreativeWork', 'SearchScreeningEvent'],
              'Classify the virtual assistant intent of the request.'),
    'trec': (['abbreviation', 'entity', 'description', 'human', 'location', 'numeric'], 'Classify the coarse answer type of this question.'),
    'emotion': (['sadness', 'joy', 'love', 'anger', 'fear', 'surprise'], 'Classify the emotion expressed in the message.'),
    'tweet_eval': (['non-hate', 'hate'], 'Classify whether the post is hateful toward women or migrants.'),
    'cola': (['unacceptable', 'acceptable'], 'Classify the grammatical acceptability of the sentence.'),
    'cola_primary': (['unacceptable', 'acceptable'], 'Classify the grammatical acceptability of the sentence.'),
    'liar_primary': (['pants-fire', 'false', 'barely-true', 'half-true', 'mostly-true', 'true'],
                     'Classify the published truthfulness category of the public claim.'),
    'mrpc': (['not equivalent', 'equivalent'], 'Determine whether the two sentences are paraphrases.'),
    'qqp': (['not duplicate', 'duplicate'], 'Determine whether the two questions ask the same thing.'),
    'rte': (['entailment', 'not entailment'], 'Decide whether the first text entails the second text.'),
    'contract_nli': (['entailment', 'contradiction', 'not mentioned'], 'Determine if the contract entails, contradicts, or does not mention the hypothesis.'),
}


def rows(cache, entries, source):
    for entry in entries:
        if 'local_path' not in entry:
            continue
        shard = cache / entry['local_path']
        if sha(shard) != entry['sha256']:
            raise ValueError(f'Unexpected parquet SHA-256: {shard}')
        file = pq.ParquetFile(shard)
        offset = 0
        for batch in file.iter_batches(batch_size=4096):
            for raw in batch.to_pylist():
                native, parent, stem, context, options, gold, instruction = shortlist(raw, source)
                spec = (source, entry['config'], entry['split'], entry['path'], offset, native)
                item_id = '/'.join(map(str, spec[:3])) + '/' + hash_value(*spec)[:24]
                context_key = normalized(context)
                doc_group = (f'{source}/{entry["config"]}/document/{hash_value(parent or context_key)[:24]}'
                             if parent or context_key else item_id)
                stem_key = normalized(stem)
                option_keys = sorted(normalized(opt) for opt in options)
                key = hash_value(context_key, stem_key, option_keys)
                yield dict(id=item_id, family=source, native_id=native, config=entry['config'], split=entry['split'],
                           revision_row=dict(path=entry['path'], row=offset), doc_group=doc_group, question=stem,
                           context=context, options=options, instruction=instruction, gold=gold,
                           item_sha256=key, stem_key=stem_key, context_key=context_key, duplicate_options=len(set(option_keys)) != len(option_keys))
                offset += 1
        if offset != file.metadata.num_rows:
            raise ValueError(f'Incomplete iteration: {shard}')


def valid(row):
    opts = row['options']
    return (bool(row['stem_key']) and 2 <= len(opts) <= 10 and all(opts) and not row['duplicate_options']
            and isinstance(row['gold'], int) and 0 <= row['gold'] < len(opts))


def stable_order(rows):
    return sorted(rows, key=lambda row: (hash_value(ORDER_SALT, row['id']), row['id']))


def first_panel(rows, count=512):
    queues, order = {}, []
    for row in stable_order(rows):
        doc = row['doc_group']
        if doc not in queues:
            queues[doc] = deque()
            order.append(doc)
        queues[doc].append(row)
    chosen = []
    for _ in range(max((len(q) for q in queues.values()), default=0)):
        for doc in order:
            if queues[doc]:
                chosen.append(queues[doc].popleft())
                if len(chosen) == count:
                    return chosen
    return chosen


def shingles(words):
    return set(zip(*(words[offset:] for offset in range(WIDTH))))


def prefix(grams, order=None):
    # If sets of these lengths reach Jaccard >= THRESHOLD, a common token must
    # occur within both prefixes under the same global lexical order.
    count = len(grams) - math.ceil(THRESHOLD * len(grams)) + 1
    return sorted(grams, key=order)[:count]


class Overlap:
    def __init__(self, trains, exact_only=False, template_stems=None):
        self.candidates = trains
        self.exact = defaultdict(list)
        self.near = defaultdict(list)
        self.grams = {}
        self.frequency = Counter()
        self.flags = defaultdict(set)
        self.template_hits = defaultdict(set)
        self.template_stems = template_stems or set()
        self.exact_only = exact_only
        self.active_reference = None
        self.seen_texts = set()
        for index, row in enumerate(trains):
            self.exact['item', row['item_sha256']].append(index)
            for field, minimum in (('stem_key', 5), ('context_key', 8)):
                words = row[field].split()
                if len(words) < minimum:
                    continue
                self.exact[field, row[field]].append(index)
                if not exact_only and len(words) >= minimum + 3:
                    key = (field, row[field])
                    if key not in self.grams:
                        grams = shingles(words)
                        self.grams[key] = (grams, [])
                        self.frequency.update(grams)
                    self.grams[key][1].append(index)
        for key, (grams, _) in self.grams.items():
            for gram in prefix(grams, self.order):
                self.near[key[0], gram].append(key)

    def order(self, gram):
        return self.frequency[gram], gram

    def mark(self, indexes, row, source, reason):
        for idx in indexes:
            target = self.candidates[idx]
            if target['family'] != row['family'] or row['split'] != 'train':
                record = (source, reason)
                is_template = (target['family'], target['stem_key']) in self.template_stems
                if is_template and reason in ('stem_key_exact', 'stem_key_near'):
                    self.template_hits[idx].add(record)
                else:
                    self.flags[idx].add(record)

    def __call__(self, row, source):
        if self.active_reference != source:
            self.active_reference = source
            self.seen_texts.clear()
        self.mark(self.exact.get(('item', row['item_sha256']), []), row, source, 'same_normalized_item_or_option_permutation')
        for field, minimum in (('stem_key', 5), ('context_key', 8)):
            text = row[field]
            marker = (field, text)
            if not text or marker in self.seen_texts:
                continue
            self.seen_texts.add(marker)
            words = text.split()
            other = 'context_key' if field == 'stem_key' else 'stem_key'
            if len(words) >= minimum:
                self.mark(self.exact.get((field, text), []), row, source, field + '_exact')
                self.mark(self.exact.get((other, text), []), row, source, 'stem_as_passage_or_reverse_exact')
            if self.exact_only:
                continue
            if len(words) < minimum + 3:
                continue
            grams = shingles(words)
            contenders = {key for gram in prefix(grams, self.order) for key in self.near.get((field, gram), ())}
            for key in contenders:
                if key[1] == text:
                    continue
                known, indices = self.grams[key]
                lo, hi = sorted((len(grams), len(known)))
                if lo < THRESHOLD * hi:
                    continue
                if len(grams & known) >= THRESHOLD * len(grams | known):
                    self.mark(indices, row, source, field + '_near')


def label_blind(row):
    return {name: row[name] for name in ('id', 'family', 'native_id', 'doc_group', 'question', 'context', 'options',
                                         'instruction', 'item_sha256', 'revision_row')}


def contextual_templates(rows):
    contexts = defaultdict(set)
    for row in rows:
        key = (row['family'], row['stem_key'])
        if row['context_key'] and row['stem_key'] and len(contexts[key]) < 3:
            contexts[key].add(row['context_key'])
    fixed = {'mutual', 'contract_nli', 'casehold'}
    return {key for key, contexts_for_key in contexts.items() if len(contexts_for_key) >= 3 or key[0] in fixed}


def export_source(family, eligible, pool_dir, gold_dir):
    ordered = stable_order(eligible)
    panel = first_panel(eligible)
    blind = pool_dir / 'blind' / f'{family}.jsonl'
    keys = gold_dir / f'{family}.jsonl'
    pool = dict(blind_sha256=dump_rows(blind, map(label_blind, ordered)),
                gold_key_sha256=dump_rows(keys, (dict(id=row['id'], gold=row['gold']) for row in ordered)))
    audit_only = pool_dir / 'draft_panels' / f'{family}.jsonl'
    panel_sha = dump_rows(audit_only, (dict(id=row['id'], doc_group=row['doc_group']) for row in panel))
    return dict(**pool, draft_panel_id_sha256=panel_sha, eligible=len(eligible),
                eligible_documents=len({row['doc_group'] for row in eligible}), draft_panel_size=len(panel),
                draft_panel_documents=len({row['doc_group'] for row in panel}))


def run(args):
    snapshots, receipts = map(read_data, (args.pin, args.receipts))
    provenance = read_data(args.lineage)
    use = args.datasets.split(',')
    external = args.references.split(',') if args.references else []
    exact_external = set(args.exact_references.split(',')) if args.exact_references else set()
    if args.gold_dir.resolve().is_relative_to(args.out.resolve()):
        raise ValueError('Keep gold outside the auditor/forecaster output directory')
    train, held, valid_by_source, counts, full_ids = [], defaultdict(list), Counter(), {}, defaultdict(list)
    for source in use:
        counts[source] = Counter()
        planned_train = {item['path'] for item in snapshots[source]['manifest'] if item['split'] == 'train'}
        downloaded_train = {item['path'] for item in receipts[source] if item['split'] == 'train' and 'local_path' in item}
        if not planned_train or planned_train != downloaded_train:
            raise ValueError(f'Incomplete pinned train shard coverage: {source}')
        for row in rows(args.cache, receipts[source], source):
            counts[source][row['split']] += 1
            if row['split'] != 'train':
                if row['split'] != 'unsupervised':
                    held[source].append(row)
                continue
            full_ids[source].append(dict(id=row['id'], native_id=row['native_id'], doc_group=row['doc_group'],
                                         revision_row=row['revision_row'], item_sha256=row['item_sha256'],
                                         stem_sha256=hash_value(row['stem_key']), passage_sha256=hash_value(row['context_key'])))
            if valid(row):
                train.append(row)
                valid_by_source[source] += 1
        print('READ', source, dict(counts[source]), valid_by_source[source], flush=True)
    ids = [row['id'] for row in train]
    if len(set(ids)) != len(ids):
        raise ValueError('Canonical train IDs collide')
    if args.literal_stems:
        templates = set()
    else:
        contextual = (row for partition in (train, *held.values()) for row in partition)
        templates = contextual_templates(contextual)
    index = Overlap(train, args.exact_only, templates)
    references = {}
    for source in external:
        completed = Counter()
        index.exact_only = args.exact_only or source in exact_external
        for row in rows(args.cache, receipts.get(source, []), source):
            completed[row['split']] += 1
            index(row, f'public_reference/{source}/{row["split"]}')
        references[source] = dict(row_counts=dict(completed), exact_only=index.exact_only)
        print('REF', source, dict(completed), flush=True)
    index.exact_only = args.exact_only
    protected = {}
    for entry in args.protected:
        name, filepath = entry.split('=', 1)
        path = Path(filepath)
        count = 0
        with path.open(encoding='utf-8-sig') as handle:
            for line in handle:
                _, _, stem, context, options, _, _ = shortlist(json.loads(line), name)
                stem_key, context_key = normalized(stem), normalized(context)
                item_key = hash_value(context_key, stem_key, sorted(map(normalized, options)))
                row = dict(family=name, split='protected', stem_key=stem_key, context_key=context_key, item_sha256=item_key)
                index(row, 'archived_protected/' + name)
                count += 1
        protected[name] = dict(n=count, sha256=sha(path))
    for source, blocked in held.items():
        for row in blocked:
            index(row, f'held_out/{source}/{row["split"]}')
        print('HELD', source, len(blocked), flush=True)
    for row in train:
        index(row, f'other_candidate/{row["family"]}')
    print('CROSS', len(train), len(index.flags), flush=True)
    supported = defaultdict(list)
    notes = defaultdict(list)
    documents = {train[i]['doc_group'] for i, why in index.flags.items()
                 if any(reason.startswith('context_key') or reason.startswith('stem_as_passage') for _, reason in why)}
    for i, row in enumerate(train):
        why = sorted(index.flags[i])
        if row['doc_group'] in documents:
            why.append(('group', 'document_group_quarantine'))
        if why:
            notes[row['family']].append(dict(id=row['id'], reasons=why))
        else:
            supported[row['family']].append(row)
    result = {}
    for source in use:
        seen = set()
        unique = []
        for row in stable_order(supported[source]):
            if row['item_sha256'] in seen:
                notes[source].append(dict(id=row['id'], reasons=[('same_source', 'same_normalized_item_or_option_permutation')]))
            else:
                seen.add(row['item_sha256'])
                unique.append(row)
        why_counts = Counter(reason for entry in notes[source] for reason in {reason for _, reason in entry['reasons']})
        all_reasons = Counter(reference for entry in notes[source] for reference in {reference for reference, _ in entry['reasons']})
        templates_by_reference = Counter(reference for idx, hits in index.template_hits.items() if train[idx]['family'] == source
                                         for reference in {reference for reference, _ in hits})
        source_provenance = provenance.get(source, {})
        result[source] = dict(raw_split_counts=dict(counts[source]), valid_full_train=valid_by_source[source],
                              excluded_invalid_train=counts[source]['train'] - valid_by_source[source],
                              quarantined=len(notes[source]), filters=dict(why_counts), overlap_sources=dict(all_reasons),
                              contextual_template_stem_collisions=dict(templates_by_reference),
                              full_train_ids_sha256=dump_rows(args.out / 'full_train_ids' / f'{source}.jsonl', full_ids[source]),
                              excluded_ids_sha256=dump_rows(args.out / 'exclusions' / f'{source}.jsonl', notes[source]),
                              provenance=source_provenance, upstream=snapshots[source], reference_scope='see audit receipt',
                              provisional_counts_only=True,
                              **export_source(source, unique, args.out, args.gold_dir))
        print('RESULT', source, result[source]['eligible'], result[source]['eligible_documents'], dict(why_counts), flush=True)
    dump(args.out / 'POOL_AUDIT.json', dict(
        status='draft eligibility audit; no source roster and no target approved',
        pinned_sources_sha256=sha(args.pin), downloaded_inputs_sha256=sha(args.receipts), lineage_sha256=sha(args.lineage),
        study_history_source_registry_sha256=sha(args.history), audited_public_reference=references,
        exact_archived_protected=protected, runner_sha256=sha(Path(__file__)),
        literal_template_stem_exclusion=args.literal_stems,
        contextual_template_rule='For repeated stems across 3+ context documents and fixed published stems, audit stem matches but require full item or context overlap to exclude.',
        exact_only=args.exact_only, near_definition='token trigram set Jaccard >= .80; same-field and minimum word counts; complete prefix filter',
        full_panel_rule='Sort complete eligible pool by SHA256(salt,canonical ID), then cycle document queues until 512 items.',
        exact_exposed_training_archive_complete=False, target_outcomes_and_predictor_inputs_frozen=False,
        results=result))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pin', type=Path, required=True)
    p.add_argument('--receipts', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--lineage', type=Path, required=True)
    p.add_argument('--history', type=Path, required=True)
    p.add_argument('--datasets', required=True)
    p.add_argument('--references', default='')
    p.add_argument('--exact-references', default='', help='Reference families checked exactly, omitting near matching')
    p.add_argument('--protected', action='append', default=[], metavar='NAME=JSONL')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gold-dir', type=Path, required=True)
    p.add_argument('--exact-only', action='store_true')
    p.add_argument('--literal-stems', action='store_true', help='Apply stem-only exclusion to contextual templates for sensitivity')
    run(p.parse_args())


if __name__ == '__main__':
    cli()
