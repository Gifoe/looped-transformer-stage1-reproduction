"""Reconstruct an author-page-isolated Perspectrum draft without opening target keys."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

from audit_perspectrum_pages import (
    AUTHOR, PORTALS, REGISTRY, NATIVE, bindings, digest, label_free_text, page_title, read_json, rows, scope,
)
from audit_registry import Overlap, canonical, first_panel, hash_value, normalized


DECISION_SHA = "f0bb8852b69df8d224f5b070bc89d7a1f53b610e9bee407d68d5aed53d1f5ff6"
PAGE_AUDIT_SHA = "6de1748c9214d12ae44356d7dcb031529f386941aeaa5aa03f6978b573aad6b6"


class Components:
    def __init__(self):
        self.parent = {}

    def root(self, node):
        cursor = self.parent.setdefault(node, node)
        while cursor != self.parent[cursor]:
            cursor = self.parent[cursor]
        while node != cursor:
            previous = self.parent[node]
            self.parent[node] = cursor
            node = previous
        return cursor

    def connect(self, a, b):
        left, right = sorted((self.root(a), self.root(b)))
        self.parent[right] = left


def page_identity(raw):
    aliases = Components()
    by_url = {}
    by_contents = {}
    for portal in PORTALS:
        for ordinal, row in enumerate(read_json(raw / f"{portal}.json")):
            page = f"{portal}:{ordinal}"
            aliases.root(page)
            if row.get("url"):
                parsed = urlsplit(row["url"])
                key = (portal, parsed.netloc.casefold().removeprefix("www."),
                       parsed.path.rstrip("/"), parsed.query)
                aliases.connect(page, by_url.setdefault(key, page))
            argument_titles = [
                label_free_text(record["perspective_title"])
                for field in ("perspectives_for", "perspectives_against") for record in row[field]
            ]
            duplicate = (portal, page_title(row["claim_title"]), tuple(sorted(argument_titles)))
            aliases.connect(page, by_contents.setdefault(duplicate, page))
    return {page: aliases.root(page) for page in aliases.parent}


def build_components(claims, claim_pages, viewpoint_pages, page_alias):
    graph = Components()
    for cid, match in claim_pages.items():
        graph.root(f"claim:{cid}")
        for page in match:
            graph.connect(f"claim:{cid}", f"page:{page_alias[page]}")
    for pid, match in viewpoint_pages.items():
        graph.root(f"perspective:{pid}")
        for page in match:
            graph.connect(f"perspective:{pid}", f"page:{page_alias[page]}")
    for cid, claim in claims.items():
        for cluster in claim["perspectives"]:
            for pid in cluster["pids"]:
                graph.connect(f"claim:{cid}", f"perspective:{pid}")
    return graph


def text_features(row, split):
    stem, passage = normalized(row["question"]), normalized(row.get("context", ""))
    return {**row, "split": split, "stem_key": stem, "context_key": passage,
            "item_sha256": hash_value(passage, stem, sorted(map(normalized, row["options"])))}


def recheck_blind_overlaps(eligible, claims, viewpoints, splits):
    matcher = Overlap([text_features(row, "train") for row in eligible])
    bound = {}
    roles = [
        *REGISTRY.glob("complete_audit/blind/*.jsonl"),
        *REGISTRY.glob("native_source_cpu/blind/*.jsonl"),
        *REGISTRY.glob("six_source_cpu/blind/*.jsonl"),
        *REGISTRY.glob("target_roles_cpu/probe_input/*.jsonl"),
        *REGISTRY.glob("target_roles_cpu/protected_outcome_input/*.jsonl"),
    ]
    for path in sorted(roles):
        if path.name == "perspectrum.jsonl":
            continue
        role = path.relative_to(REGISTRY).as_posix()
        reference = rows(path)
        for item in reference:
            matcher(text_features(item, "protected"), role)
        bound[role] = {"sha256": digest(path), "rows": len(reference)}
    held_input = 0
    for cid, claim in claims.items():
        split = splits[cid]
        if split == "train":
            continue
        for cluster in claim["perspectives"]:
            for pid in cluster["pids"]:
                row = {"family": "perspectrum", "question": viewpoints[str(pid)]["text"],
                       "context": claim["text"], "options": ["SUPPORT", "UNDERMINE"]}
                matcher(text_features(row, split), "author_held_out_full_pair_inventory")
                held_input += 1
    bound["author_held_out_full_pair_inventory"] = {"rows": held_input}
    hit_indices = {index for index, flags in matcher.flags.items() if flags}
    tainted = {eligible[index]["doc_group"] for index in hit_indices}
    return [row for row in eligible if row["doc_group"] not in tainted], bound, len(hit_indices), len(tainted)


def reconstruction(output):
    decision = REGISTRY.parent / "PROSPECTIVE_PERSPECTRUM_LINEAGE_DECISION.md"
    prev = REGISTRY / "batch2_approval/PERSPECTRUM_PAGE_LINEAGE_V2.json"
    if digest(decision) != DECISION_SHA or digest(prev) != PAGE_AUDIT_SHA:
        raise ValueError("The signed lineage decision or original audit differs")
    previous = read_json(prev)
    raw = AUTHOR / "raw_parents"
    title_index, perspective_index, _ = bindings(raw)
    aliases = page_identity(raw)
    claims = {str(row["cId"]): row for row in read_json(AUTHOR / "https_file_perspectrum_with_answers_v1.0.json")}
    viewpoints = {str(row["pId"]): row for row in read_json(AUTHOR / "perspective_pool.json")}
    splits = read_json(AUTHOR / "https_file_dataset_split_v1.0.json")
    claim_matches, _ = scope(claims, title_index, page_title)
    viewpoint_matches, _ = scope(viewpoints, perspective_index, label_free_text)
    graph = build_components(claims, claim_matches, viewpoint_matches, aliases)
    held_components = {graph.root(f"claim:{cid}") for cid, split in splits.items() if split != "train"}
    old_pool = rows(REGISTRY / "six_source_cpu/blind/perspectrum.jsonl")
    old_panel = rows(REGISTRY / "six_source_cpu/draft_panels/perspectrum.jsonl")
    known_quarantine = {row["group"] for row in previous["quarantine_group_witnesses"].values()}
    surviving = [row for row in old_pool if row["doc_group"] not in known_quarantine]
    first_pass = [len(surviving), len({row["doc_group"] for row in surviving}),
                  sum(row["doc_group"] not in known_quarantine for row in old_panel)]
    if first_pass != [4869, 430, 487]:
        raise ValueError("The raw-page quarantine cannot reproduce the signed sanity check")

    reason_counts, witness, eligible = Counter(), {}, []
    for row in old_pool:
        cid, pid = NATIVE.fullmatch(row["native_id"]).groups()
        if splits[cid] != "train" or row["question"] != viewpoints[pid]["text"] or row["context"] != claims[cid]["text"]:
            raise ValueError("Wrong split or visible source payload")
        cp = {aliases[page] for page in claim_matches[cid]}
        vp = {aliases[page] for page in viewpoint_matches[pid]}
        component = graph.root(f"claim:{cid}")
        reason = None
        if row["doc_group"] in known_quarantine:
            reason = "old_group_with_mixed_raw_page"
        elif component in held_components:
            reason = "author_held_out_connected_component"
        elif len(cp) != 1:
            reason = "claim_page_unresolved_or_ambiguous"
        elif len(vp) != 1:
            reason = "perspective_page_unresolved_or_ambiguous"
        if reason:
            reason_counts[reason] += 1
            continue
        group = "perspectrum/page_component/" + hash_value(component)[:24]
        witness[row["id"]] = {"claim_page": next(iter(cp)), "perspective_page": next(iter(vp)),
                              "group": group, "author_component": component}
        eligible.append({**row, "doc_group": group})
    initial_count = len(eligible)
    eligible, protection, direct_hits, groups_rejected = recheck_blind_overlaps(eligible, claims, viewpoints, splits)
    selected = first_panel(eligible, 512)
    replay = first_panel(list(reversed(eligible)), 512)
    panel = [dict(id=row["id"], **witness[row["id"]]) for row in selected]
    if [row["id"] for row in selected] != [row["id"] for row in replay] or any(
            row["author_component"] in held_components for row in panel):
        raise ValueError("Deterministic replay or held-out separation failed")
    result = {
        "status": "CPU draft awaiting family adjudication" if len(panel) == 512 else "shortage below 512",
        "decision_sha256": DECISION_SHA, "page_audit_sha256": PAGE_AUDIT_SHA,
        "first_pass_old_population": first_pass, "canonical_author_pages": len(set(aliases.values())),
        "graph_components": len({graph.root(node) for node in graph.parent}),
        "held_out_components": len(held_components),
        "exclusive_exclusions_before_text_recheck": reason_counts,
        "eligible_before_text_recheck": initial_count,
        "additional_text_recheck": {"direct_rows": direct_hits, "quarantined_groups": groups_rejected,
                                    "quarantined_rows": initial_count - len(eligible), "references": protection},
        "eligible_rows": len(eligible), "eligible_components": len({row["doc_group"] for row in eligible}),
        "eligible_portals_by_endpoint": {
            field: Counter(witness[row["id"]][field].split(":", 1)[0] for row in eligible)
            for field in ("claim_page", "perspective_page")
        },
        "ordered_draft": panel,
        "draft_rows": len(panel), "draft_components": len({row["group"] for row in panel}),
        "ordered_draft_sha256": sha256(canonical(panel).encode()).hexdigest(),
    }
    with output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps({key: result[key] for key in (
        "status", "canonical_author_pages", "held_out_components", "graph_components",
        "eligible_before_text_recheck", "eligible_rows", "eligible_components", "draft_rows", "draft_components",
        "ordered_draft_sha256",
    )}, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    reconstruction(parser.parse_args().output)
