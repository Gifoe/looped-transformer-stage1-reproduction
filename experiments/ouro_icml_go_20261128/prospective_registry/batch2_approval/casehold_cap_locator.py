"""Resolve one known citation and caption to Harvard CAP and its plain-text opinions."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


HOST = 'static.case.law'
USER_AGENT = 'OuroResearch/1.0 (bounded CAP provenance check)'
MAX_RECORD = 16 * 1024**2
PATH_PART = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*\Z')
CITATION = re.compile(r'(\d+)\s+([^\d].*?)\s+(\d+[A-Za-z]?)\Z')


class Unresolved(ValueError):
    """The available metadata cannot certify one CAP record."""


def part(value):
    value = str(value)
    if not PATH_PART.fullmatch(value) or value in ('.', '..'):
        raise Unresolved('Unexpected CAP path component')
    return value


def reporter_key(value):
    return re.sub(r'[.\s]+', '', value).casefold()


def citation_key(value):
    return re.sub(r'[.\s]+', '', value).casefold()


def caption_key(value):
    words = re.findall(r'[^\W_]+', value.casefold(), re.UNICODE)
    return tuple('v' if word in ('vs', 'versus') else word for word in words)


def case_citations(record):
    return {citation_key(entry['cite']) for entry in record['citations']}


def case_captions(record):
    return {caption_key(record[key]) for key in ('name', 'name_abbreviation') if record.get(key)}


class CAP:
    def __init__(self):
        self.last_request = 0.0

    @lru_cache(maxsize=12)
    def fetch(self, path):
        url = f'https://{HOST}/{path}'
        sleep(max(0, 1 - (monotonic() - self.last_request)))
        self.last_request = monotonic()
        try:
            request = Request(url, headers={'User-Agent': USER_AGENT, 'Accept': 'application/json'})
            with urlopen(request, timeout=15) as response:
                final = urlsplit(response.geturl())
                if (final.scheme, final.hostname) != ('https', HOST) or response.headers.get_content_type() != 'application/json':
                    raise Unresolved('CAP route did not serve canonical JSON')
                raw = response.read(MAX_RECORD + 1)
        except HTTPError as exc:
            raise Unresolved(f'CAP returned HTTP {exc.code} for {url}. No automatic retry.') from exc
        except URLError as exc:
            raise Unresolved(f'CAP could not be reached for {url}') from exc
        if len(raw) > MAX_RECORD:
            raise Unresolved(f'CAP JSON exceeded the bounded lookup size for {url}')
        return json.loads(raw), raw, {'url': url, 'sha256': sha256(raw).hexdigest(), 'bytes': len(raw)}

    def resolve(self, citation, party, *, archive_citation=None, expected_id=None, decision_date=None):
        # A parallel or vendor citation can be checked against the case alongside a supplied
        # reporter citation that actually locates the CAP source volume.
        archive_citation = archive_citation or citation
        match = CITATION.fullmatch(' '.join(archive_citation.split()))
        if not match or not caption_key(party):
            raise Unresolved('Supply an exact citation with first reporter page and the candidate caption')
        volume, reporter_abbrev, _page = match.groups()
        reporters, _, reporters_digest = self.fetch('ReportersMetadata.json')
        found = [entry for entry in reporters if reporter_key(entry['short_name']) == reporter_key(reporter_abbrev)]
        if len(found) != 1:
            raise Unresolved(f'CAP reporter match count {len(found)}. A verified official reporter citation may be required.')
        slug = part(found[0]['slug'])
        volumes, _, volumes_digest = self.fetch(f'{slug}/VolumesMetadata.json')
        folders = sorted({part(entry['volume_folder']) for entry in volumes
                          if str(entry['volume_number']) == volume and entry['reporter_slug'] == slug})
        if not folders:
            raise Unresolved(f'No CAP volume {volume} for reporter {slug}')
        matching, scans = {}, []
        required = {citation_key(citation), citation_key(archive_citation)}
        for folder in folders:
            cases, _, digest = self.fetch(f'{slug}/{folder}/CasesMetadata.json')
            scans.append(digest)
            for case in cases:
                if required <= case_citations(case):
                    identity = case['id']
                    if type(identity) is not int or identity < 1:
                        raise Unresolved('Invalid canonical CAP case ID')
                    record = (folder, case)
                    if identity in matching and matching[identity] != record:
                        raise Unresolved(f'CAP ID {identity} appears in multiple volume entries')
                    matching[identity] = record
        plausible = [pair for identity, pair in sorted(matching.items()) if (expected_id is None or identity == expected_id)
                     and caption_key(party) in case_captions(pair[1])
                     and (decision_date is None or pair[1]['decision_date'] == decision_date)]
        if len(plausible) != 1:
            raise Unresolved(f'Exact citation CAP IDs {list(matching)}. Caption, date or CAP ID resolved '
                             f'{len(plausible)} candidates. Review the citation and caption alias manually.')
        folder, metadata = plausible[0]
        path = f'{slug}/{folder}/cases/{part(metadata["file_name"])}.json'
        record, raw, record_digest = self.fetch(path)
        for field in ('id', 'name', 'name_abbreviation', 'decision_date', 'first_page', 'citations'):
            if record[field] != metadata[field]:
                raise Unresolved(f'CAP case object differs from its volume index for {field}')
        body = record.get('casebody')
        if not isinstance(body, dict) or not isinstance(body.get('opinions'), list) or not body['opinions']:
            raise Unresolved('Canonical CAP case body has no opinions array')
        opinions = []
        for num, opinion in enumerate(body['opinions']):
            value = opinion.get('text')
            if not isinstance(value, str) or not value.strip():
                raise Unresolved(f'CAP opinion {num} has no recoverable plain text')
            opinions.append(value.encode('utf-8'))
        summary = {'status': 'VERIFIED_ONE_CAP_CITATION_AND_CAPTION', 'requested_citation': citation,
                   'archive_citation': archive_citation, 'exact_citation_cap_ids_in_volume': sorted(matching),
                   'cap_id': record['id'], 'caption': record['name_abbreviation'], 'decision_date': record['decision_date'],
                   'citations': record['citations'], 'case': record_digest, 'reporter_index': reporters_digest,
                   'volume_index': volumes_digest, 'case_indexes': scans,
                   'opinions': [{'index': n, 'type': kind.get('type'), 'author': kind.get('author'),
                                 'characters': len(kind['text']), 'utf8_bytes': len(text),
                                 'utf8_sha256': sha256(text).hexdigest()}
                                for n, (kind, text) in enumerate(zip(body['opinions'], opinions, strict=True))],
                   'validation_scope': 'One identified archive case. Full-text prompt search coverage is not established.'}
        return summary, raw, opinions


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('citation')
    cli.add_argument('party', help='Exact case caption from a search result, CAP abbreviation or CAP full name')
    cli.add_argument('--archive-citation', help='Confirmed official reporter citation when the supplied citation is parallel/vendor')
    cli.add_argument('--cap-id', type=int)
    cli.add_argument('--decision-date', help='Literal CAP date as fully or partially recorded')
    cli.add_argument('--out', type=Path, help='Optional new local destination for canonical JSON and separate plain-text opinions')
    args = cli.parse_args()
    try:
        summary, raw, opinions = CAP().resolve(args.citation, args.party, archive_citation=args.archive_citation,
                                               expected_id=args.cap_id, decision_date=args.decision_date)
    except Unresolved as exc:
        cli.exit(2, f'UNRESOLVED: {exc}\n')
    if args.out:
        args.out.mkdir(exist_ok=False)
        (args.out / 'canonical.json').write_bytes(raw)
        for num, text in enumerate(opinions):
            (args.out / f'opinion_{num:02d}.txt').write_bytes(text)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
