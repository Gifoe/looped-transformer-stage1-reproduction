"""Replay NLI4CT blind prompts and join primary and secondary trial IDs to the reference corpus."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from nli4ct_parent_inputs import AUTHOR, EI_COMMIT, NCT_ID, REGISTRY, sha


sys.path.insert(0, str(REGISTRY))
from audit_registry import first_panel, hash_value
from six_source_native import link_components

INPUTS = REGISTRY / 'six_source_cpu'
REFS = Path(__file__).resolve().parent / 'nli4ct_parent_refs'
ARCHIVE_SHA = 'dd972c46e69a5bc5e5fb74c2105b5444722d81879ab96b214545b943e4e7ebbe'
FROZEN_DRAFT_SHA = 'fcc0921f84151f886d9e9c67b6fadad2a78d4263e7ee510484d6d913507e0e9f'
FROZEN_BLIND_SHA = '64164be75dc056a39dd26b58c6cf9085310b7fb77551f041ed7c7c9f4b51685e'
CHOICES = ['Entailment', 'Contradiction']
INSTRUCTION = 'Judge the statement against the supplied trial report sections.'


def read(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def report_links(value):
    primary = value['Primary_id']
    secondary = value.get('Secondary_id')
    ids = [primary, secondary] if secondary else [primary]
    if any(not NCT_ID.fullmatch(identity) for identity in ids) or len(ids) != len(set(ids)):
        raise ValueError('unexpected original report identity')
    return ids


def author():
    reports, scopes, hashes = {}, {}, {}
    with ZipFile(AUTHOR) as release:
        files = release.namelist()
        for name in files:
            key = Path(name).stem
            if name.startswith('Complete_dataset/CT json/') and NCT_ID.fullmatch(key):
                raw = release.read(name)
                reports[key] = json.loads(raw)
                hashes[name] = sha(raw)
        for split in ('train', 'dev', 'test'):
            member = f'Complete_dataset/{split}.json'
            raw = release.read(member)
            hashes[member] = sha(raw)
            scopes[split] = []
            for native_id, example in json.loads(raw).items():
                ids = report_links(example)
                section = example['Section_id']
                if any(trial not in reports or section not in reports[trial] for trial in ids):
                    raise ValueError('missing report or authored section')
                scopes[split].append({'native_id': native_id, 'doc_units': ids, 'section': section,
                                      'statement': example['Statement'].strip(), 'family': 'nli4ct'})
    terms_members = [name for name in files if any(term in name.casefold() for term in ('copyright', 'license', 'licence', 'terms-of-use'))]
    return reports, scopes, hashes, terms_members


def verify_frozen(reports, scopes):
    ids = {v for split in ('dev', 'test') for row in scopes[split] for v in row['doc_units']}
    supported = []
    for i, row in enumerate(scopes['train']):
        member = 'Complete_dataset/train.json'
        row['id'] = f'nli4ct/train/{hash_value(row["native_id"], member, i)[:24]}'
        if not ids.intersection(row['doc_units']):
            supported.append(row)
    link_components(supported)
    if len(supported) != 1200 or len({row['doc_group'] for row in supported}) != 401:
        raise ValueError('author held-out trial isolation counts changed')
    paths = {key: INPUTS / key / 'nli4ct.jsonl' for key in ('blind', 'draft_panels', 'exclusions')}
    actual_hashes = {key: sha(path.read_bytes()) for key, path in paths.items()}
    if actual_hashes['draft_panels'] != FROZEN_DRAFT_SHA or actual_hashes['blind'] != FROZEN_BLIND_SHA:
        raise ValueError('published draft digest changed')
    blind, panel, exclusions = (read_jsonl(p) for p in paths.values())
    if panel != [{key: row[key] for key in ('id', 'doc_group')} for row in first_panel(blind)]:
        raise ValueError('existing pool no longer reproduces panel order')
    if len(blind) != 1195 or len(panel) != 512 or len(exclusions) != 505:
        raise ValueError('unexpected frozen counts')
    retained, expected, linked = {row['id']: row for row in blind}, {row['id']: row for row in supported}, {}
    if len(retained) != len(blind) or not set(retained) <= set(expected):
        raise ValueError('unexpected retained row ID key')
    expected_duplicate_drops = set(expected) - set(retained)
    frozen_duplicate_drops = {row['id'] for row in exclusions if ['native_train', 'exact_preserved_choice_permutation'] in row['reasons']}
    if expected_duplicate_drops != frozen_duplicate_drops or len(frozen_duplicate_drops) != 5:
        raise ValueError('frozen exact duplicate exclusions changed')
    for row in blind:
        old = scopes['train'][row['revision_row']['row']]
        if row['revision_row']['path'] != 'Complete_dataset/train.json' or row['id'] != old['id']:
            raise ValueError('frozen native row crosswalk mismatch')
        context = '\n\n'.join(f'{role} trial {old["section"]}:\n' + '\n'.join(reports[trial][old['section']])
                              for role, trial in zip(('Primary', 'Secondary'), old['doc_units']))
        if (row['native_id'], row['question'], row['context'], row['options'], row['instruction'], row['doc_group']) != (
                old['native_id'], old['statement'], context, CHOICES, INSTRUCTION, old['doc_group']):
            raise ValueError('frozen prompt or report component changed')
        linked[row['id']] = old
    return linked, [linked[row['id']] for row in panel], ids, actual_hashes


def references():
    scopes = read(REFS / 'evidence_inference_native_pmcids.json')
    if scopes['ref'] != EI_COMMIT:
        raise ValueError('reference article inventory revision changed')
    declared = {key: set(value['article_ids']) for key, value in scopes['declared_article_splits'].items()}
    pmcids = set(scopes['xml_inventory'])
    if any(not docs <= pmcids for docs in declared.values()):
        raise ValueError('author split article absent from author XML inventory')
    pmc2pmid = {pmc: pmid for p in read(REFS / 'pubmed_pmcid_conversion.json') for pmc, pmid in p['rows'].items()}
    if pmc2pmid.keys() != pmcids:
        raise ValueError('PMC converter accession request or returned ID omitted')
    pmid2pmc = defaultdict(set)
    for pmc, pmid in pmc2pmid.items():
        if pmid:
            pmid2pmc[pmid].add(pmc)
    trial_rows = {key: value for part in read(REFS / 'clinicaltrials_reference_pmids.json') for key, value in part['rows'].items()}
    databank = {pmid: ncts for part in read(REFS / 'pubmed_registry_databank_ids.json') for pmid, ncts in part['rows'].items()}
    if not databank.keys() <= pmid2pmc.keys():
        raise ValueError('unrequested PubMed result')
    pairs = defaultdict(lambda: {'registry_reference_types': set(), 'pubmed_typed_nct_accession': False})
    for trial, row in trial_rows.items():
        for pmid, kind in row['references']:
            if pmid in pmid2pmc:
                pairs[trial, pmid]['registry_reference_types'].add(kind)
    for pmid, ncts in databank.items():
        for trial in set(ncts) & trial_rows.keys():
            pairs[trial, pmid]['pubmed_typed_nct_accession'] = True
    links = []
    for (trial, pmid), src in sorted(pairs.items()):
        pmcs = pmid2pmc[pmid]
        links.append({'nct': trial, 'pmid': pmid, 'pmcids': sorted(pmcs),
                      'author_split_memberships': sorted(split for split, ids in declared.items() if pmcs & ids),
                      **{key: sorted(value) if isinstance(value, set) else value for key, value in src.items()}})
    return links, trial_rows, {'reference_commit': EI_COMMIT, 'xml_article_inventory_count': len(pmcids),
                              'author_declared_article_splits': {k: len(v) for k, v in declared.items()},
                              'pmcids_without_pmid': sorted(pmcid for pmcid, pmid in pmc2pmid.items() if pmid is None),
                              'unique_mapped_pmids': len(pmid2pmc), 'pubmed_metadata_return_count': len(databank),
                              'mapped_pmids_without_pubmed_record': sorted(pmid2pmc.keys() - databank.keys()),
                              'mapped_pmids_without_typed_nct_accession': sum(not values for values in databank.values()),
                              'trials_without_any_registry_pmid_reference': sum(not value['references'] for value in trial_rows.values())}


def scope_report(rows, matches):
    counts, ids, matched_groups = Counter(), (set(), set()), set()
    for row in rows:
        primary, *secondary = row['doc_units']
        a = primary in matches
        b = bool(secondary) and secondary[0] in matches
        counts['row_count'] += 1
        counts['comparative_rows'] += bool(secondary)
        counts['rows_touching_reference_primary'] += a
        counts['rows_touching_reference_secondary'] += b
        counts['rows_touching_reference_either'] += a or b
        counts['rows_touching_reference_both'] += a and b
        if a or b:
            matched_groups.add(row.get('doc_group'))
        ids[0].add(primary)
        ids[1].update(secondary)
    matched_groups.discard(None)
    return {**counts, 'unique_primary_ids': len(ids[0]), 'unique_secondary_ids': len(ids[1]),
            'unique_report_ids_either_role': len(ids[0] | ids[1]),
            'matched_distinct_primary_ids': sorted(ids[0] & matches), 'matched_distinct_secondary_ids': sorted(ids[1] & matches),
            'matched_components_in_frozen_grouping': len(matched_groups),
            'rows_in_components_touching_reference': sum(row.get('doc_group') in matched_groups for row in rows)}


def main(out):
    if sha(AUTHOR.read_bytes()) != ARCHIVE_SHA:
        raise ValueError('wrong original NLI4CT author package')
    reports, scopes, member_hashes, archive_terms = author()
    eligible, panel, author_held, cohort_hashes = verify_frozen(reports, scopes)
    links, queried, ref_stats = references()
    if set(queried) != set(reports):
        raise ValueError('current ClinicalTrials.gov metadata lookup did not cover exactly all author report IDs')
    populations = {**scopes, 'eligible': list(eligible.values()), 'frozen_panel': panel}
    match_types = {
        'registry_and_pubmed_union': {row['nct'] for row in links},
        'pubmed_explicit_trial_accession': {row['nct'] for row in links if row['pubmed_typed_nct_accession']},
        'sponsor_registry_or_derived_reference': {row['nct'] for row in links if row['registry_reference_types']},
    }
    core_refs = ('clinicaltrials_reference_pmids.json', 'evidence_inference_native_pmcids.json', 'pubmed_pmcid_conversion.json',
                 'pubmed_registry_databank_ids.json', 'clinicaltrials_terms_pin.json')
    historical_receipt = Path(__file__).resolve().parent / 'NLI4CT_PRIOR_FIT_EVIDENCE.json'
    evidence = {
        'status': 'OUTCOME_BLIND_CLINICAL_TRIAL_LINEAGE_NOT_SOURCE_APPROVAL', 'model_use_released': False,
        'nli4ct_author_archive_sha256': ARCHIVE_SHA, 'archive_terms_members': archive_terms, 'pinned_source_revision': '8e8e5fc506b916984011873403b9ea5ed6dd96c2',
        'author_report_count': len(reports), 'native_member_sha256': member_hashes,
        'existing_frozen_artifact_sha256': cohort_hashes,
        'frozen_trial_component_count': len({row['doc_group'] for row in panel}),
        'native_held_trial_ids_touching_eligible': sorted(author_held & {trial for r in eligible.values() for trial in r['doc_units']}),
        'native_overlap_reports': {k: {pop: scope_report(values, ids) for pop, values in populations.items()} for k, ids in match_types.items()},
        'exact_bibliographic_links': links, 'references': ref_stats,
        'reference_input_sha256': {name: sha((REFS / name).read_bytes()) for name in core_refs},
        'historical_fit_evidence_sha256': sha(historical_receipt.read_bytes()),
        'terms': read(REFS / 'clinicaltrials_terms_pin.json'),
        'historical_input_date_discrepancy': {'author_main_text': '2021-12-22', 'author_appendix_A': '2022-12-22',
                                              'archive_version_dates_recovered': False,
                                              'author_source': 'https://aclanthology.org/2023.emnlp-main.1041.pdf'},
        'limitations': ['Registry references can be related articles and are not by themselves proof that an article reports the same trial. PubMed DataBank accessions are independently recorded.',
                        'An article without a PMID or typed trial accession can still concern a trial. The unresolved crosswalk and terms limit prevent a clean independent-parent claim.',
                        'ClinicalTrials.gov source terms require attribution, currency, processing-date and modification disclosure for distribution, identify the source as a U.S. Government database and preserve third-party rights. No separate NLI4CT dataset permission or per-report third-party rights determination was located.',
                        'Registry lookup verifies report IDs and publication references, not reconstruction of historical report version history. Current report data do not replace the pinned author excerpts.'],
        'source_or_target_keys_accessed': False, 'model_or_outcome_data_read': False, 'draft_panel_bytes_changed': False,
    }
    out.write_bytes((json.dumps(evidence, sort_keys=True, indent=2) + '\n').encode())
    print(sha(out.read_bytes()), evidence['native_overlap_reports']['registry_and_pubmed_union']['frozen_panel'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    main(parser.parse_args().out)
