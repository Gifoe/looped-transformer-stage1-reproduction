"""Compact exact, word-trigram Jaccard and verified contiguous-word matching."""

from array import array
from collections import defaultdict

from numba import njit
import numpy as np


WORD_BITS = 21
WORD_LIMIT = 1 << WORD_BITS
LONG = 16
BASE = np.uint64(11400714819323198485)
POWER = np.uint64(pow(int(BASE), LONG - 1, 1 << 64))
BLOOM_BITS = 29
BLOOM_MASK = np.uint64((1 << BLOOM_BITS) - 1)


@njit
def triples(words, start, stop):
    values = np.empty(max(stop - start - 2, 0), dtype=np.uint64)
    for i in range(len(values)):
        j = start + i
        values[i] = (np.uint64(words[j]) << WORD_BITS * 2) | (np.uint64(words[j + 1]) << WORD_BITS) | np.uint64(words[j + 2])
    return np.unique(values)


@njit
def source_triples(words, offsets):
    data = np.empty(len(words), dtype=np.uint64)
    ends = np.zeros(len(offsets), dtype=np.int64)
    total = 0
    for i in range(len(offsets) - 1):
        start, stop = offsets[i], offsets[i + 1]
        if stop - start >= 8:
            row = triples(words, start, stop)
            data[total:total + len(row)] = row
            total += len(row)
        ends[i + 1] = total
    return data[:total], ends


@njit
def prefix_size(size):
    return size - (4 * size + 4) // 5 + 1


@njit
def prefix_postings(grams, ends, vocabulary, ranks):
    total = 0
    for i in range(len(ends) - 1):
        length = ends[i + 1] - ends[i]
        if length:
            total += prefix_size(length)
    keys = np.empty(total, dtype=np.uint64)
    owners = np.empty(total, dtype=np.uint32)
    start = 0
    for i in range(len(ends) - 1):
        segment = grams[ends[i]:ends[i + 1]]
        size = len(segment)
        if size:
            order = np.argsort(ranks[np.searchsorted(vocabulary, segment)])[:prefix_size(size)]
            keys[start:start + len(order)] = segment[order]
            owners[start:start + len(order)] = i
            start += len(order)
    return keys, owners


@njit
def intersection(a, b):
    left, right, common = 0, 0, 0
    while left < len(a) and right < len(b):
        if a[left] == b[right]:
            common += 1
            left += 1
            right += 1
        elif a[left] < b[right]:
            left += 1
        else:
            right += 1
    return common


@njit
def query_near(words, grams, offsets, keys, owners, vocabulary, ranks, seen, event):
    result = []
    query = triples(words, 0, len(words))
    size = len(query)
    known = np.empty(size, dtype=np.int64)
    known_count = 0
    for g in query:
        pos = np.searchsorted(vocabulary, g)
        if pos < len(vocabulary) and vocabulary[pos] == g:
            known[known_count] = pos
            known_count += 1
    number = min(known_count, max(0, prefix_size(size) - (size - known_count)))
    for item in np.argsort(ranks[known[:known_count]])[:number]:
        g = vocabulary[known[item]]
        first, last = np.searchsorted(keys, g), np.searchsorted(keys, g, side='right')
        for hit in range(first, last):
            owner = owners[hit]
            if seen[owner] == event:
                continue
            seen[owner] = event
            a, b = offsets[owner], offsets[owner + 1]
            candidate_size = b - a
            if 5 * min(size, candidate_size) < 4 * max(size, candidate_size):
                continue
            shared = intersection(query, grams[a:b])
            if 5 * shared >= 4 * (size + candidate_size - shared):
                result.append(owner)
    return result


@njit
def span_hashes(words, start, stop):
    result = np.empty(max(stop - start - LONG + 1, 0), dtype=np.uint64)
    if len(result) == 0:
        return result
    value = np.uint64(0)
    for i in range(start, start + LONG):
        value = value * BASE + np.uint64(words[i])
    result[0] = value
    for i in range(1, len(result)):
        value = (value - np.uint64(words[start + i - 1]) * POWER) * BASE + np.uint64(words[start + i + LONG - 1])
        result[i] = value
    return result


@njit
def bloom_address(value):
    first = (value ^ (value >> 33)) & BLOOM_MASK
    second = ((value ^ (value >> 27)) * np.uint64(0x94D049BB133111EB)) & BLOOM_MASK
    return first, second


@njit
def source_spans(words, starts, bloom):
    total = 0
    for i in range(len(starts) - 1):
        total += max(starts[i + 1] - starts[i] - LONG + 1, 0)
    hashes = np.empty(total, dtype=np.uint64)
    positions = np.empty(total, dtype=np.uint32)
    next_pos = 0
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        for relative, value in enumerate(span_hashes(words, a, b)):
            hashes[next_pos] = value
            positions[next_pos] = a + relative
            next_pos += 1
            first, second = bloom_address(value)
            bloom[first >> 3] |= np.uint8(1) << (first & 7)
            bloom[second >> 3] |= np.uint8(1) << (second & 7)
    return hashes, positions


@njit
def query_spans(query, words, starts, keys, positions, bloom, seen, event):
    hits = []
    for relative, value in enumerate(span_hashes(query, 0, len(query))):
        first, second = bloom_address(value)
        if ((bloom[first >> 3] >> (first & 7)) & 1) == 0 or ((bloom[second >> 3] >> (second & 7)) & 1) == 0:
            continue
        start = np.searchsorted(keys, value)
        stop = np.searchsorted(keys, value, side='right')
        for j in range(start, stop):
            position = positions[j]
            owner = np.searchsorted(starts, position, side='right') - 1
            if seen[owner] != event and np.all(words[position:position + LONG] == query[relative:relative + LONG]):
                seen[owner] = event
                hits.append(owner)
    return hits


def token_buffer(texts, split):
    words, starts, vocabulary = array('I'), array('q', [0]), {}
    for text in texts:
        words.extend(vocabulary.setdefault(word, len(vocabulary) + 1) for word in split(text))
        starts.append(len(words))
    if len(words) >= 1 << 32 or len(vocabulary) >= WORD_LIMIT:
        raise ValueError('Source exceeds the compact exact token/index representation')
    return np.frombuffer(words, dtype=np.uint32), np.frombuffer(starts, dtype=np.int64), vocabulary


def query_words(words, existing):
    unknown = {}
    start = len(existing) + 1
    output = np.fromiter((existing.get(word) or unknown.setdefault(word, start + len(unknown)) for word in words),
                         dtype=np.uint32, count=len(words))
    if start + len(unknown) >= WORD_LIMIT:
        raise ValueError('Reference cannot be represented as exact packed triples')
    return output


class CompactMatcher:
    def __init__(self, texts, normalizer, passage_words):
        self.normalizer = normalizer
        self.passage_words = passage_words
        self.exact = defaultdict(list)
        self.canonical = [normalizer(text) for text in texts]
        for i, norm in enumerate(self.canonical):
            if norm:
                self.exact[norm].append(i)
        print('Source exact text index ready', flush=True)
        near_words, near_starts, self.near_tokens = token_buffer(self.canonical, str.split)
        self.grams, self.near_offsets = source_triples(near_words, near_starts)
        self.vocabulary, counts = np.unique(self.grams, return_counts=True)
        self.ranks = np.empty(len(self.vocabulary), dtype=np.uint32)
        self.ranks[np.lexsort((self.vocabulary, counts))] = np.arange(len(self.vocabulary), dtype=np.uint32)
        keys, owners = prefix_postings(self.grams, self.near_offsets, self.vocabulary, self.ranks)
        order = np.argsort(keys)
        self.near_keys, self.near_owners = keys[order], owners[order]
        print('Exact word-trigram prefix index ready', flush=True)
        self.words, self.starts, self.span_tokens = token_buffer(texts, passage_words)
        self.bloom = np.zeros(1 << (BLOOM_BITS - 3), dtype=np.uint8)
        keys, positions = source_spans(self.words, self.starts, self.bloom)
        order = np.argsort(keys)
        self.long_keys, self.long_positions = keys[order], positions[order]
        self.near_seen = np.zeros(len(texts), dtype=np.uint64)
        self.long_seen = np.zeros(len(texts), dtype=np.uint64)
        self.event = 0
        print('Exact contiguous-span index ready', flush=True)

    def matches(self, text):
        self.event += 1
        normalized = self.normalizer(text)
        terms = normalized.split()
        for position in self.exact.get(normalized, ()):
            yield position, 'normalized_exact_min5' if len(terms) >= 5 else 'short_normalized_exact'
        if len(terms) >= 8:
            query = query_words(terms, self.near_tokens)
            for position in query_near(query, self.grams, self.near_offsets, self.near_keys, self.near_owners,
                                       self.vocabulary, self.ranks, self.near_seen, self.event):
                if self.canonical[position] != normalized:
                    yield position, 'trigram_jaccard_0_80'
        segments = self.passage_words(text)
        if len(segments) >= LONG:
            query = query_words(segments, self.span_tokens)
            for position in query_spans(query, self.words, self.starts, self.long_keys, self.long_positions,
                                        self.bloom, self.long_seen, self.event):
                yield position, 'contiguous_16'

    def census(self):
        return {'indexed_distinct_nonempty_exact_texts': len(self.exact), 'near_unique_word_shingles': len(self.vocabulary),
                'near_total_prefix_postings': len(self.near_keys), 'contiguous_16_windows': len(self.long_keys),
                'contiguous_vocabulary': len(self.span_tokens), 'trigram_word_vocabulary': len(self.near_tokens)}
