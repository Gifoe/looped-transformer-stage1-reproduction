"""Replay frozen VAST prompts and recover archived NYT parent identities without gold."""

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree


REGISTRY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGISTRY))
from audit_registry import first_panel

ORIGINAL = REGISTRY / 'upstream/expanded_parent_leads/vast'
PARENTS = REGISTRY / 'upstream/scicite_vast_lineage'
DRAFT = REGISTRY / 'six_source_cpu'
ARCHIVE_PIN = 'aaa79d639917bde0c65ed8eb757f2e145a8d2a6499bb318db42802cf9ddd47e9'
OPT = ['against', 'in favor', 'neutral']
INSTRUCTION = 'Determine the stance of the supplied comment toward the topic.'


def sha(path):
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rows(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def serialized_digest(value):
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')).hexdigest()


def normalized(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def url_key(value):
    url = urlsplit(value)
    if url.netloc and url.netloc.casefold() not in {'www.nytimes.com', 'nytimes.com'}:
        raise ValueError('unexpected URL host')
    if not url.path.startswith('/roomfordebate/'):
        raise ValueError('unexpected archive path')
    return 'https://www.nytimes.com' + url.path.rstrip('/')


def originals():
    names = ('new_id', 'arc_id', 'ori_id', 'topic_str', 'post')
    result = {}
    for split in ('train', 'dev', 'test'):
        with (ORIGINAL / f'{split}.csv').open(encoding='utf-8', newline='') as handle:
            table = csv.reader(handle)
            columns = next(table)
            indices = [columns.index(name) for name in names]
            result[split] = [dict(zip(names, (row[i] for i in indices))) for row in table]
    return result


def parent_archive(path):
    comments = defaultdict(list)
    counts = Counter()
    for _, debate in ElementTree.iterparse(path, events=('end',)):
        if debate.tag != 'debate':
            continue
        debate_url = url_key(debate.findtext('debateUrl', ''))
        counts['debates'] += 1
        for article in debate.findall('articleList/article'):
            article_url = url_key(article.findtext('url', ''))
            counts['articles'] += 1
            for comment in article.findall('commentList/comment'):
                comment_id = comment.findtext('id', '').strip()
                if not comment_id.isdecimal():
                    raise ValueError('unexpected archived comment ID')
                counts['comments'] += 1
                comments[comment_id].append((debate_url, article_url, comment.findtext('parentId', '').strip(),
                                             comment.findtext('text', '').strip()))
        debate.clear()
    return comments, counts


def replay(blind, native):
    output = {}
    for row in blind:
        if row['revision_row']['path'] != 'zero-shot-stance-master/data/VAST/vast_train.csv':
            raise ValueError('frozen row no longer points to the native VAST train split')
        author = native[row['revision_row']['row']]
        if (row['native_id'], row['question'], row['context'], row['options'], row['instruction']) != (
                author['new_id'], author['topic_str'].strip(), author['post'].strip(), OPT, INSTRUCTION):
            raise ValueError('frozen prompt changed')
        if row['id'] in output:
            raise ValueError('duplicate frozen item')
        output[row['id']] = author
    return output


def population(rows, comments):
    counts = Counter()
    comments_seen, articles, debates = set(), set(), set()
    identities = []
    for row in rows:
        target = row['arc_id']
        possible = set(comments.get(target, ()))
        counts['rows'] += 1
        comments_seen.add(target)
        if not possible:
            counts['missing_comment_rows'] += 1
            continue
        if len(possible) != 1:
            counts['ambiguous_comment_rows'] += 1
            continue
        debate, article, parent_id, text = next(iter(possible))
        articles.add(article)
        debates.add(debate)
        exact = text == row['post'].strip()
        word_exact = normalized(text) == normalized(row['post'])
        counts['exact_text_rows'] += exact
        counts['normalized_text_rows'] += word_exact
        counts['linked_rows'] += 1
        counts['reply_rows'] += bool(parent_id)
        counts['unresolved_reply_rows'] += bool(parent_id) and parent_id not in comments
        identities.append((row['new_id'], target, article, debate, parent_id, exact, word_exact))
    counts.update({'comment_ids': len(comments_seen), 'article_urls': len(articles), 'debate_urls': len(debates)})
    for key in ('missing_comment_rows', 'ambiguous_comment_rows', 'exact_text_rows', 'normalized_text_rows',
                'linked_rows', 'reply_rows', 'unresolved_reply_rows'):
        counts.setdefault(key, 0)
    return dict(counts), articles, debates, serialized_digest(identities)


def main(out):
    archive = PARENTS / 'nyt_polar_2010_2016.xml'
    if sha(archive) != ARCHIVE_PIN:
        raise ValueError('original NYT comment archive digest mismatch')
    comments, archive_counts = parent_archive(archive)
    official = originals()
    blind_path = DRAFT / 'blind/vast.jsonl'
    panel_path = DRAFT / 'draft_panels/vast.jsonl'
    blind, panel = rows(blind_path), rows(panel_path)
    source = replay(blind, official['train'])
    if len(blind) != 11771 or len(panel) != 512 or len({row['id'] for row in panel}) != 512:
        raise ValueError('unexpected frozen population counts')
    if panel != [{key: row[key] for key in ('id', 'doc_group')} for row in first_panel(blind)]:
        raise ValueError('draft panel order or original groups differ')
    groups = {'native_train': official['train'], 'native_dev': official['dev'], 'native_test': official['test'],
              'frozen_eligible': list(source.values()), 'frozen_panel': [source[row['id']] for row in panel]}
    results = {key: population(value, comments) for key, value in groups.items()}
    protected_articles = results['native_dev'][1] | results['native_test'][1]
    protected_debates = results['native_dev'][2] | results['native_test'][2]
    protected_ids = {row['arc_id'] for split in ('dev', 'test') for row in official[split]}
    comparison = {}
    for audience in ('frozen_eligible', 'frozen_panel'):
        _, articles, debates, _ = results[audience]
        affected_by_group = Counter()
        for row in groups[audience]:
            candidates = set(comments.get(row['arc_id'], ()))
            if len(candidates) == 1:
                debate, article, *_ = next(iter(candidates))
                affected_by_group['rows_in_held_article_url'] += article in protected_articles
                affected_by_group['rows_in_held_debate_url'] += debate in protected_debates
        comparison[audience] = {'author_held_comment_ids': len(protected_ids & {row['arc_id'] for row in groups[audience]}),
                                'author_held_article_urls': len(articles & protected_articles),
                                'author_held_debate_urls': len(debates & protected_debates), **affected_by_group}
    inputs = {path.name: sha(path) for path in (archive, PARENTS / 'nyt_raw_readme.md', PARENTS / 'vast_data_readme.md',
                                               PARENTS / 'arc_author_readme.md', PARENTS / 'arc_code_license',
                                               PARENTS / 'nyt_terms.html')}
    record = {'status': 'OUTCOME_BLIND_PARENT_REPLAY_NOT_MODEL_RELEASE', 'source_family': 'VAST and its ARC Argument Reasoning Comprehension ancestor',
              'original_author_csv_sha256': {split: sha(ORIGINAL / f'{split}.csv') for split in official},
              'public_parent_evidence_sha256': inputs, 'frozen_blind_sha256': sha(blind_path), 'frozen_order_sha256': sha(panel_path),
              'archived_comment_unique_ids': len(comments), 'archived_comment_ids_multiple_entries': sum(len(group) > 1 for group in comments.values()),
              'parent_xml_actual_counts': archive_counts, 'parent_xml_readme_claimed_counts': {'debates': 365, 'articles': 1912, 'comments': 95017},
              'population_parent_replay': {key: {'counts': value[0], 'ordered_crosswalk_sha256': value[3]} for key, value in results.items()},
              'held_overlap': comparison,
              'terms': 'The VAST author release contains no source-specific dataset license. The ARC code repository includes Apache-2.0, while the original comment archive README attributes copyright to the comment authors. Parent identification alone does not establish rights to the supplied comments.'}
    out.write_bytes((json.dumps(record, indent=2, sort_keys=True) + '\n').encode())
    print(sha(out), comparison, results['frozen_panel'][0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    main(parser.parse_args().out)
