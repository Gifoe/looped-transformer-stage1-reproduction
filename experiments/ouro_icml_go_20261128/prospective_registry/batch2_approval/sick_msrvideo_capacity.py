"""Read label-free SICK provenance and audit MSR-Video train-to-held capacity."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import md5, sha256
import json
import os
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile


CUSTODY = Path(os.environ['LOCALAPPDATA']) / 'OuroResearchCustody/SICK-MSRVideo-20261128'
OUT = Path(__file__).with_name('SICK_MSRVIDEO_CAPACITY_CPU.json')
SICK_URL = 'https://zenodo.org/api/records/2787612/files/SICK_Annotated.zip/content'
VIDEO_URL = 'https://www.cs.utexas.edu/users/ml/clamp/videoDescription/AllVideoDescriptions.txt'
SICK_SHA = 'd202599c5ded9b343f6159fd55764b6174a4c2c5d2bc356eda9ca89f694446ee'
SICK_MD5 = '1c0e709f59f92e4cfa4b0a613027ac1b'
TEXT_SHA = '96ff360889efda6fe207925da0b20bff701b892786d9f88d7ddf86f018600595'
README_SHA = 'bd6f67eaf6d65e0989aede26d97a507663c3fa1a549205d0c40adaedae85717d'
VIDEO_SHA = '3eb90fcf576b017a8517765907a63f5d9dc580fb9d99e3a1919cac02ce11f6e7'
FIELDS = ('pair_ID', 'pair_type', 'sentence_A_original', 'sentence_B_original',
          'sentence_A_dataset', 'sentence_B_dataset', 'SemEval_set')
SPLITS = ('TRAIN', 'TRIAL', 'TEST')
HELD = ('TRIAL', 'TEST')
CLIP_ID = re.compile(r'[A-Za-z0-9_-]{11}_\d+_\d+')


@dataclass(frozen=True)
class Row:
    id: int
    source_pair_reconstruction: bool
    origins: tuple
    sources: tuple
    split: str


def digest(data):
    return sha256(data).hexdigest()


def bind(raw, expected, what):
    if digest(raw) != expected:
        raise ValueError(f'{what} differs from its pinned SHA-256')
    return raw


def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold()))


def plain(text):
    return text


def sick_rows(path):
    raw = bind(path.read_bytes(), SICK_SHA, 'Author SICK ZIP')
    if md5(raw).hexdigest() != SICK_MD5:
        raise ValueError('Zenodo repository MD5 differs')
    with ZipFile(path) as arc:
        if set(arc.namelist()) != {'SICK_annotated.txt', 'SICK_annotated_README.txt'}:
            raise ValueError('Unexpected SICK archive members')
        text = bind(arc.read('SICK_annotated.txt'), TEXT_SHA, 'Author extended TSV')
        bind(arc.read('SICK_annotated_README.txt'), README_SHA, 'Author dataset description')
    header, *items = text.splitlines()
    columns = header.decode('utf-8').split('\t')
    positions = tuple(columns.index(field) for field in FIELDS)
    rows = []
    for line in items:
        data = line.split(b'\t')
        if len(data) != len(columns):
            raise ValueError('Extended SICK row is not the expected TSV width')
        rid, construction, first, second, source_a, source_b, split = (data[pos].decode('utf-8') for pos in positions)
        if split not in SPLITS or not {source_a, source_b} <= {'SEMEVAL', 'FLICKR'} or not first or not second:
            raise ValueError('Unexpected original-caption identity, source or split')
        rows.append(Row(int(rid), construction.endswith('_inter'), (first, second), (source_a, source_b), split))
    if len({row.id for row in rows}) != len(rows) or Counter(row.split for row in rows) != {'TRAIN': 4439, 'TRIAL': 495, 'TEST': 4906}:
        raise ValueError('Extended author release has unexpected official split totals')
    return rows


def original_sets(rows, project):
    origins, pure, real_pairs = defaultdict(set), defaultdict(list), defaultdict(set)
    for row in rows:
        original = tuple(project(value) for value in row.origins)
        origins[row.split].update(value for source, value in zip(row.sources, original, strict=True) if source == 'SEMEVAL')
        if row.sources == ('SEMEVAL', 'SEMEVAL'):
            pure[row.split].append((row.id, original))
            if row.source_pair_reconstruction:
                real_pairs[row.split].add(tuple(sorted(original)))
    return origins, pure, real_pairs


def held_intersection(origins, pure, pairs):
    train, held = origins['TRAIN'], origins['TEST'] | origins['TRIAL']
    held_paired = pairs['TEST'] | pairs['TRIAL']
    pure_train = pure['TRAIN']
    held_endpoints = Counter(sum(original in held for original in endpoints) for _, endpoints in pure_train)
    survivors = [(rid, endpoints) for rid, endpoints in pure_train if all(value not in held for value in endpoints)]
    evidence = {'unique_original_captions_by_split': {split: len(origins[split]) for split in SPLITS},
                'unique_original_captions_full_sick_video_parent_projection': len(set.union(*origins.values())),
                'held_unique_original_captions': len(held), 'train_original_captions_shared_with_held': len(train & held),
                'train_exclusive_original_captions': len(train - held),
                'pure_video_rows_by_split': {split: len(pure[split]) for split in SPLITS},
                'pure_train_rows_by_number_of_held_endpoints': held_endpoints,
                'pure_train_rows_after_quarantining_any_held_original_caption': len(survivors),
                'retained_self_origin_rows': sum(a == b for _, (a, b) in survivors),
                'observed_retained_original_caption_groups': len({endpoint for _, endpoints in survivors for endpoint in endpoints}),
                'original_pair_edges_from_inter_construction': {
                    'train': len(pairs['TRAIN']), 'held': len(held_paired),
                    'exact_train_held_shared_unordered_edges': len(pairs['TRAIN'] & held_paired),
                    'train_only_edge_count_not_used_as_independent_group_bound': len(pairs['TRAIN'] - held_paired)}}
    return survivors, evidence


def video_id(clip):
    return clip.rsplit('_', 2)[0]


def video_index(path):
    raw = bind(path.read_bytes(), VIDEO_SHA, 'Author reconstructed English MSVD')
    index, clips = defaultdict(set), set()
    count = 0
    for line in raw.decode('utf-8-sig').splitlines():
        if not line or line.startswith('#'):
            continue
        clip, caption = line.split(' ', 1)
        if not CLIP_ID.fullmatch(clip) or not normalize(caption):
            raise ValueError('Unexpected reconstructed MSVD video-ID or caption schema')
        index[normalize(caption)].add(clip)
        clips.add(clip)
        count += 1
    if len(clips) != 1970 or len({video_id(clip) for clip in clips}) != 1491:
        raise ValueError('Reconstructed English MSVD clip or YouTube ID population differs')
    return index, {'caption_lines': count, 'normalized_caption_strings': len(index),
                   'distinct_clip_ids': len(clips), 'distinct_base_youtube_ids': len({video_id(clip) for clip in clips})}


def lineage(index, origins, survivors):
    def clips(values):
        return set().union(*(index.get(item, ()) for item in values))

    def videos(values):
        return {video_id(clip) for clip in values}

    def census(values):
        sizes = Counter(len(index.get(item, ())) for item in values)
        union = clips(values)
        return {'captions': len(values), 'unmatched_captions': sizes[0], 'unique_clip_match_captions': sizes[1],
                'ambiguous_clip_match_captions': sum(count for n, count in sizes.items() if n > 1),
                'candidate_clip_union': len(union), 'candidate_base_youtube_id_union': len(videos(union))}

    train, held = origins['TRAIN'], origins['TEST'] | origins['TRIAL']
    retained = {endpoint for _, endpoints in survivors for endpoint in endpoints}
    tr_clips, he_clips, rem_clips = map(clips, (train, held, retained))
    tr_videos, he_videos, rem_videos = map(videos, (tr_clips, he_clips, rem_clips))
    pure_known = [endpoint for endpoint in retained if len(index.get(endpoint, ())) == 1]
    remaining_video_owners = {video_id(next(iter(index[endpoint]))) for endpoint in pure_known}
    held_unique_video_witnesses = {split: sum(len(options) == 1 and bool(options & remaining_video_owners)
                                              for endpoint in origins[split]
                                              for options in (videos(index.get(endpoint, ())),)) for split in HELD}
    return {'split_caption_to_native_id_join': {split: census(origins[split]) for split in SPLITS},
            'joint_sick_video_caption_population': census(set.union(*origins.values())),
            'held_caption_union': census(held), 'retained_request_endpoint_captions': census(retained),
            'train_candidate_clip_ids_shared_with_held': len(tr_clips & he_clips),
            'train_candidate_clip_ids_outside_held': len(tr_clips - he_clips),
            'train_candidate_youtube_ids_shared_with_held': len(tr_videos & he_videos),
            'train_candidate_youtube_ids_outside_held': len(tr_videos - he_videos),
            'retained_request_candidate_clip_ids_outside_held': len(rem_clips - he_clips),
            'retained_request_candidate_youtube_ids_outside_held': len(rem_videos - he_videos),
            'retained_youtube_ids_with_unique_held_mapping_witnesses_by_split': held_unique_video_witnesses,
            'verified_disjoint_retained_youtube_groups': len(remaining_video_owners - he_videos)}


def run(custody):
    rows = sick_rows(custody / 'SICK_Annotated.zip')
    index, video_census = video_index(custody / 'AllVideoDescriptions.txt')
    raw, raw_stats = held_intersection(*original_sets(rows, plain))
    normalized_origins, pure, edges = original_sets(rows, normalize)
    normalized, normalized_stats = held_intersection(normalized_origins, pure, edges)
    if [rid for rid, _ in raw] != [rid for rid, _ in normalized]:
        raise ValueError('Raw and normalization sensitivities do not isolate the same rows')
    reversed_rows, _ = held_intersection(*original_sets(list(reversed(rows)), plain))
    if [rid for rid, _ in reversed_rows] != [rid for rid, _ in reversed(raw)]:
        raise ValueError('Reverse traversal changed candidate membership')
    return {'status': 'CPU_PROVENANCE_CAPACITY_BELOW_512_NO_SELECTION', 'runner_sha256': digest(Path(__file__).read_bytes()),
            'author_sources': {'sick_archive_url': SICK_URL, 'sick_archive_sha256': SICK_SHA, 'zenodo_archive_md5': SICK_MD5,
                               'sick_extended_member_sha256': TEXT_SHA, 'sick_member_readme_sha256': README_SHA,
                               'msvd_english_reconstruction_url': VIDEO_URL, 'msvd_english_reconstruction_sha256': VIDEO_SHA,
                               'sick_terms': 'CC BY-NC-SA 3.0 Unported (SICK creator release)',
                               'sick_task_paper': 'https://aclanthology.org/S14-2001.pdf',
                               'sts_2012_source_task_paper': 'https://aclanthology.org/S12-1051.pdf',
                               'msvd_author_paper': 'https://aclanthology.org/P11-1020/'},
            'fields_read': FIELDS, 'original_ordered_source_combinations': {'/'.join(key): count for key, count in
                 Counter((row.split, *row.sources) for row in rows).items()},
            'publisher_msvd_reconstructed_english_population': video_census,
            'sick_exact_raw_origin_intersections': raw_stats, 'sick_normalized_origin_intersections': normalized_stats,
            'sick_to_msvd_native_identity': lineage(index, normalized_origins, normalized),
            'request_upper_bound_after_registered_held_origin_screen_without_assuming_any_video_mapping': len(raw),
            'maximum_possible_distinct_groups_providing_one_eligible_request': len(raw),
            'same_retained_membership_under_raw_and_normalized_match': True, 'reverse_traversal_membership_verified': True,
            'matching_notes': {'sick_quarantine': 'A pure-video train request is excluded if either exact original caption occurs in either position in a held SICK row, including mixed-source held rows.',
                               'native_identity': 'Take every clip associated with equal normalized caption text. Ambiguities stay many-to-many. Group timestamp variants by the 11-character YouTube ID for conservative source isolation.',
                               'ambiguity': 'Author reconstructed English metadata is incomplete relative to the original multilingual release. An unmatched or ambiguous caption does not establish a distinct clip. The known clip universe is observed candidates, not an unconditional exact SICK video census.',
                               'construction': 'Pair type is used only to identify original-pair edges via the inter suffix, never as a gold annotation or as a clip identity. Publisher STS pairs can connect captions from different clips.'}}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--custody', type=Path, default=CUSTODY)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    data = (json.dumps(run(args.custody), sort_keys=True, indent=2) + '\n').encode('utf-8')
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise ValueError('Existing immutable receipt differs from replay')
    else:
        with args.output.open('xb') as stream:
            stream.write(data)
    print(digest(data))
