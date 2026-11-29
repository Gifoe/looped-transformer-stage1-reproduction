"""Audit native Google query splits and the label-blind Paralex ancestry crosswalk."""

from argparse import ArgumentParser
from array import array
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen
import unicodedata
from urllib.request import urlopen


GOOGLE_REVISION = "fb69c21416195cddc797277ea9e4d393226571d2"
GOOGLE_BASE = f"https://raw.githubusercontent.com/google-research-datasets/query-wellformedness/{GOOGLE_REVISION}/"
GOOGLE_README = "1127e08c22e37ddbcbb7ddcd9593664b2f71b0fca563ee1a5270d50d4567a51b"
GOOGLE_SPLITS = {
    "train": (17500, 805818, "d857d11fed665bd6daeaf68bc5bbcf81c0cccfa21d485f4f8be9a169db526b6b"),
    "dev": (3750, 173131, "a9e869b9c66fa43887f9a6da41b5928ab0296439990930b0ff0becfd0842193d"),
    "test": (3850, 178070, "978574b96a37587845fd25e1cabc992a2d6f1bcab57750d1d04b60e2757a0ba2"),
}
ARCHIVE_SHA = "392bce496a503365d75708f497e9fdbd7fe4f60aa62e1abb725ff16faf616807"
ARCHIVE_BYTES = 569039585
PARALEX_ROOT = "wikianswers-paraphrases-1.0/"
PARALEX_ARCHIVE = "https://knowitall.cs.washington.edu/paralex/wikianswers-paraphrases-1.0.tar.gz"
PRIVATE = Path(os.environ["LOCALAPPDATA"]) / "OuroResearchCustody/QueryWellformedness-20261128"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def file_digest(path):
    out = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024 * 4), b""):
            out.update(block)
    return out.hexdigest()


def sealed(path, data):
    expected = digest(data)
    if path.exists():
        check(file_digest(path) == expected, f"existing audit artifact differs: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return expected


def encode(row, pretty=False):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, indent=2 if pretty else None) + "\n").encode("utf-8")


def get(url):
    with urlopen(url, timeout=60) as reply:
        return reply.read()


@dataclass(frozen=True)
class Query:
    split: str
    line_number: int
    surface: bytes


def google_queries():
    readme = get(GOOGLE_BASE + "README.md")
    check(digest(readme) == GOOGLE_README and b"CC BY-SA 4.0" in readme,
          "Google release README or actual data license changed")
    rows = []
    for split, (expected, size, sha) in GOOGLE_SPLITS.items():
        raw = get(GOOGLE_BASE + split + ".tsv")
        check((len(raw), digest(raw)) == (size, sha), "Google author split bytes differ")
        lines = raw.splitlines()
        check(len(lines) == expected, "Google author split size differs")
        for ordinal, line in enumerate(lines, 1):
            # The rating bytes are excluded at the delimiter. No rating is parsed.
            end = line.find(b"\t")
            check(0 < end < len(line) - 1 and line.count(b"\t") == 1, "author TSV fields differ")
            query = line[:end]
            query.decode("utf-8")
            rows.append(Query(split, ordinal, query))
    return rows


def surface_norm(value):
    if value.isascii():
        return b" ".join(value.lower().split())
    text = value.decode("utf-8")
    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).encode("utf-8")


@contextmanager
def member(archive, name):
    exe = which("tar.exe") or which("tar")
    check(exe is not None, "archive streaming requires bsdtar or GNU tar")
    # The archive was already SHA-256 verified. Stream a pinned member without extracting it to disk.
    with Popen([exe, "-xOf", str(archive), PARALEX_ROOT + name], stdout=PIPE, stderr=PIPE,
               bufsize=1024 * 1024) as command:
        try:
            yield command.stdout
        except BaseException:
            command.kill()
            raise
        finally:
            command.stdout.close()
        check(command.wait() == 0, f"could not stream pinned archive member: {name}")


@dataclass
class Crosswalk:
    exact_question: dict = field(default_factory=lambda: defaultdict(set))
    exact_stanford_tokens: dict = field(default_factory=lambda: defaultdict(set))
    canonical_surface: dict = field(default_factory=lambda: defaultdict(set))

    def exact(self, surface):
        return self.exact_question.get(surface, set()) | self.exact_stanford_tokens.get(surface, set())


def question_lookup(archive, queries):
    raw_keys = {row.surface for row in queries}
    normalized_keys = {surface_norm(key) for key in raw_keys}
    mapping = Crosswalk()
    count, malformed_bytes = 0, 0
    unusable = Counter()
    checksum = sha256()
    with member(archive, "questions.txt") as stream:
        for count, raw in enumerate(stream, 1):
            checksum.update(raw)
            parts = raw.rstrip(b"\r\n").split(b"\t")
            if len(parts) != 4:
                unusable[f"column_count_{len(parts)}"] += 1
                continue
            surface, tokens, _, lemmas = parts
            if not (surface and tokens and lemmas):
                unusable["empty_visible_surface_token_or_lemma"] += 1
                continue
            location = (count, lemmas)
            if surface in raw_keys:
                mapping.exact_question[surface].add(location)
            if tokens in raw_keys:
                mapping.exact_stanford_tokens[tokens].add(location)
            for value in {surface, tokens}:
                try:
                    key = surface_norm(value)
                except UnicodeDecodeError:
                    malformed_bytes += 1
                    continue
                if key in normalized_keys:
                    mapping.canonical_surface[key].add(location)
            if count % 1000000 == 0:
                print(f"Paralex question dictionary {count:,} rows", flush=True)
    check(count > 2_000_000, "unexpectedly incomplete Paralex question dictionary")
    return mapping, {"rows": count, "valid_usable_dictionary_rows": count - sum(unusable.values()),
                     "unusable_row_counts": dict(unusable), "uncompressed_sha256": checksum.hexdigest(),
                     "unreadable_utf8_surface_fields_for_normalized_alias_only": malformed_bytes}


class Components:
    def __init__(self):
        self.index = {}
        self.parent = array("I")
        self.size = array("I")

    def add(self, vertex):
        number = self.index.get(vertex)
        if number is None:
            number = len(self.parent)
            self.index[vertex] = number
            self.parent.append(number)
            self.size.append(1)
        return number

    def root(self, value):
        parent = self.parent
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def connect(self, left, right):
        a, b = self.root(self.add(left)), self.root(self.add(right))
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return True

    def roots(self, witnesses):
        return {self.root(self.index[lemma]) for _, lemma in witnesses if lemma in self.index}


def build_graph(archive, queries, matches):
    # Direct selected-query edges are summarized independently of transitive grouping.
    reverse = defaultdict(set)
    for i, query in enumerate(queries):
        for _, lemma in matches.exact(query.surface):
            reverse[lemma].add(i)
    linked = {}
    graph = Components()
    count = merges = same_node = unusable = 0
    checksum = sha256()
    with member(archive, "word_alignments.txt") as stream:
        for count, raw in enumerate(stream, 1):
            checksum.update(raw)
            fields = raw.split(b"\t", 2)
            if len(fields) != 3 or not fields[0] or not fields[1]:
                unusable += 1
                continue
            a, b = fields[:2]
            merges += graph.connect(a, b)
            same_node += a == b
            left = reverse.get(a)
            if left and (right := reverse.get(b)) and a != b:
                for i in left:
                    for j in right:
                        if i != j:
                            pair = (min(i, j), max(i, j))
                            linked.setdefault(pair, count)
            if count % 5000000 == 0:
                print(f"Paralex alignment graph {count:,} recorded directions", flush=True)
    check(count > 10_000_000, "unexpectedly incomplete Paralex alignment graph")
    return graph, linked, {"recorded_direction_rows": count, "unusable_direction_rows": unusable, "equal_lemma_endpoint_rows": same_node,
                           "graph_lemma_vertices": len(graph.parent), "graph_components": len(graph.parent) - merges,
                           "largest_component_lemma_vertices": max(graph.size), "uncompressed_sha256": checksum.hexdigest()}


def join(rows, matches, graph, direct):
    prepared = []
    exact_by_split, alias_by_split = defaultdict(set), defaultdict(set)
    spelling_by_split, normalized_spellings_by_split = defaultdict(set), defaultdict(set)
    counts = {split: Counter() for split in GOOGLE_SPLITS}
    for row in rows:
        normalized_key = surface_norm(row.surface)
        exact = matches.exact(row.surface)
        supporting = matches.canonical_surface.get(normalized_key, set())
        exact_roots, aliases = graph.roots(exact), graph.roots(supporting)
        unmapped_exact = sum(lemma not in graph.index for _, lemma in exact)
        exact_by_split[row.split].update(exact_roots)
        alias_by_split[row.split].update(aliases)
        spelling_by_split[row.split].add(row.surface)
        normalized_spellings_by_split[row.split].add(normalized_key)
        c = counts[row.split]
        c["rows"] += 1
        c["exact_original_surface_rows"] += row.surface in matches.exact_question
        c["exact_stanford_token_surface_rows"] += row.surface in matches.exact_stanford_tokens
        c["rows_with_any_exact_dictionary_match"] += bool(exact)
        c["rows_with_unique_exact_dictionary_line"] += len(exact) == 1
        c["normalized_alias_only_dictionary_rows"] += bool(supporting) and not exact
        c["rows_with_any_exact_lemma_outside_edge_graph"] += bool(unmapped_exact)
        c["rows_with_no_exact_lemma_graph_vertex"] += not exact_roots
        c["rows_with_no_exact_or_alias_graph_vertex"] += not aliases and not exact_roots
        c["rows_with_ambiguous_exact_roots"] += len(exact_roots) > 1
        c["rows_with_unique_fully_bound_exact_component"] += len(exact_roots) == 1 and not unmapped_exact
        c["rows_with_multiple_alias_roots"] += len(aliases) > 1
        prepared.append((row, normalized_key, exact, supporting, exact_roots, aliases, unmapped_exact))

    held_exact = exact_by_split["dev"] | exact_by_split["test"]
    held_alias = alias_by_split["dev"] | alias_by_split["test"]
    held_surface = spelling_by_split["dev"] | spelling_by_split["test"]
    held_norm = normalized_spellings_by_split["dev"] | normalized_spellings_by_split["test"]
    direct_by_split = Counter(tuple(sorted((rows[a].split, rows[b].split))) for a, b in direct)
    training, eligible_roots, private = Counter(), set(), []
    for row, norm, exact, supporting, roots, aliases, unresolved in prepared:
        status = "protected_dev_or_test"
        if row.split == "train":
            if roots & held_exact or row.surface in held_surface:
                status = "quarantine_exact_held_component_or_duplicate"
            elif (roots | aliases) & (held_exact | held_alias) or norm in held_norm:
                status = "quarantine_additional_normalized_alias_component_or_duplicate"
            elif len(roots) != 1 or unresolved or (aliases - roots):
                status = "hold_unresolved_or_ambiguous_upstream_group"
            else:
                status = "retained_after_measured_group_screen"
                eligible_roots.update(roots)
            training[status] += 1
        private.append({"google_split": row.split, "google_line_1_based": row.line_number,
                        "exact_upstream_dictionary_lines_1_based": sorted(i for i, _ in exact),
                        "normalized_upstream_dictionary_lines_1_based": sorted(i for i, _ in supporting),
                        "reconstructed_component_keys_exact": sorted(roots), "reconstructed_component_keys_alias": sorted(aliases),
                        "status": status})
    check(sum(training.values()) == GOOGLE_SPLITS["train"][0], "quarantine did not partition training")
    pair_summary = {}
    names = list(GOOGLE_SPLITS)
    for i, u in enumerate(names):
        for v in names[i + 1:]:
            pair_summary[f"{u}/{v}"] = {"byte_exact_duplicate_queries": len(spelling_by_split[u] & spelling_by_split[v]),
                                        "normalized_duplicate_queries": len(normalized_spellings_by_split[u] & normalized_spellings_by_split[v]),
                                        "shared_exact_reconstructed_components": len(exact_by_split[u] & exact_by_split[v]),
                                        "shared_alias_or_exact_reconstructed_components": len((alias_by_split[u] | exact_by_split[u]) &
                                                                                             (alias_by_split[v] | exact_by_split[v]))}
    return {"google_split_crosswalk": {split: {**c, "distinct_native_query_texts": len(spelling_by_split[split]),
                                              "represented_exact_components": len(exact_by_split[split])} for split, c in counts.items()},
            "cross_split_intersections": pair_summary,
            "distinct_direct_recorded_edges_between_google_query_rows_by_split_pair": {"/".join(key): n for key, n in sorted(direct_by_split.items())},
            "direct_recorded_edges_between_distinct_google_query_texts": sum(rows[a].surface != rows[b].surface for a, b in direct),
            "training_disposition": dict(training), "retained_exact_components_after_measured_group_screen": len(eligible_roots),
            "all_dev_test_rows_have_a_fully_bound_exact_component": all(
                counts[split]["rows_with_unique_fully_bound_exact_component"] == counts[split]["rows"] for split in ("dev", "test"))}, private


def run(archive, output):
    check(PRIVATE.is_dir(), "owner-only Google/Paralex witness directory must already exist")
    check(archive.resolve().parent == PRIVATE.resolve(), "upstream archive must remain in owner-only custody")
    check(archive.stat().st_size == ARCHIVE_BYTES and file_digest(archive) == ARCHIVE_SHA, "original UW archive bytes differ")
    rows = google_queries()
    with member(archive, "README.txt") as file:
        readme = file.read()
    check(b"questions.txt" in readme and b"word_alignments.txt" in readme, "upstream member documentation differs")
    matches, dictionary = question_lookup(archive, rows)
    graph, direct, edge_receipt = build_graph(archive, rows, matches)
    report, witnesses = join(rows, matches, graph, direct)
    crosswalk_hash = sealed(PRIVATE / "QUERY_PARALEX_ID_CROSSWALK.jsonl", b"".join(map(encode, witnesses)))
    direct_hash = sealed(PRIVATE / "QUERY_PARALEX_DIRECT_EDGES.jsonl", b"".join(encode({
        "google_a": [rows[a].split, rows[a].line_number], "google_b": [rows[b].split, rows[b].line_number],
        "first_upstream_alignment_line_1_based": pos}) for (a, b), pos in sorted(direct.items())))
    report.update({"status": "CPU_AUTHOR_SPLIT_AND_UPSTREAM_ANCESTRY_REVIEW_ONLY",
                   "google_release": {"revision": GOOGLE_REVISION, "readme_sha256": GOOGLE_README, "data_license": "CC BY-SA 4.0",
                                      "files": {name + ".tsv": {"rows": n, "bytes": size, "sha256": sha} for name, (n, size, sha) in GOOGLE_SPLITS.items()},
                                      "author_paper": "https://aclanthology.org/D18-1091/",
                                      "author_annotation_rule": "Five human binary votes. EMNLP section 2.1 defines positive as at least four yes votes at evaluation. All lower scores are negative under this boundary. The paper reports sampling distinct non-paraphrase queries before random row assignment."},
                   "upstream_paralex": {"official_archive": PARALEX_ARCHIVE, "archive_bytes": ARCHIVE_BYTES, "archive_sha256": ARCHIVE_SHA,
                                        "readme_sha256": digest(readme), "question_dictionary": dictionary, "alignment_graph": edge_receipt,
                                        "native_global_cluster_ids_available": False,
                                        "separate_evaluation_cluster_ids_scope": "Paralex's archived known-answerable evaluation questions only, see official README_experiments.html. The later 2014 OQA cluster corpus is a different crawl and was not substituted.",
                                        "terms_scope": "The Google release explicitly licenses its TSV data. The audited Paralex archive has no separately declared data license in its README. Upstream raw inputs and reconstructed identities stay in custody."},
                   "private_crosswalk_sha256": crosswalk_hash, "private_direct_edge_witness_sha256": direct_hash,
                   "reproducer_sha256": file_digest(Path(__file__)),
                   "scope": "Join Google query bytes to the author upstream original question or Stanford token field. A conservative alias check uses NFC, casefold and whitespace collapse with punctuation preserved. Group exact archived lemmatized pair endpoints transitively. Repeated lemma forms and community tag errors can merge distinct source topics. Reconstructed keys are not native cluster IDs. Missing or ambiguous mappings are not promoted to independent groups. Held rows unresolved by this archive still limit the quarantine statement. No current external role or model-execution history was adjudicated.",
                   "rating_values_parsed_or_exported": False, "query_text_or_native_row_id_exported": False,
                   "role_panel_registered_or_released": False, "model_or_gpu": False})
    print(sealed(output, encode(report, pretty=True)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PRIVATE / "wikianswers-paraphrases-1.0.tar.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.output)
