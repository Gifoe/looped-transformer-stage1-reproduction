"""Join the author's LIAR-PLUS release to protected native PolitiFact items."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_registry import dump, hash_value, normalized
from fetch_inputs import sha
from primary_archives import read_tsv
from target_roles import liar_archive

EXPECTED_COMMIT='992bfd97555631e48b6bddb1a87aa61c51ee1197'


def run(args):
    original=liar_archive(args.author)
    protected_by_split={split:{row['native_id']:row for row in rows} for split,rows in original.items()}
    derivatives={}
    with ZipFile(args.liar_plus) as addition:
        if addition.comment.decode('ascii')!=EXPECTED_COMMIT:
            raise ValueError('Unexpected LIAR-PLUS revision')
        for split,name in [('train','train'),('validation','val'),('test','test')]:
            file=f'LIAR-PLUS-master/dataset/tsv/{name}2.tsv'
            raw=read_tsv(addition,file)
            keyed=[row for row in raw if len(row)>3 and re.fullmatch(r'\d+\.json',row[1])]
            index={row[1]:normalized(row[3]) for row in keyed}
            if len(index)!=len(keyed):
                raise ValueError('LIAR-PLUS native IDs are not unique')
            matrix={target:len(index.keys() & original_rows.keys()) for target,original_rows in protected_by_split.items()}
            exact=sum(row['stem_key']==index[row_id] for row_id,row in protected_by_split[split].items() if row_id in index)
            derivatives[split]=dict(path=file,physical_tsv_records=len(raw),records_with_native_id=len(keyed),
                                    native_id_overlap_by_original_split=matrix, exact_normalized_claims_same_split=exact)
    dump(args.out,dict(status='derivatives quarantined with original LIAR, no score or fitted model',
                      original_author_archive_sha256=sha(args.author/'liar.zip'),
                      liar_plus=dict(commit=EXPECTED_COMMIT, author='https://github.com/Tariq60/LIAR-PLUS',
                                     archive_sha256=sha(args.liar_plus),split_crosswalk=derivatives),
                      other_holdouts={
                          'MultiFC_PolitiFact':dict(paper='https://aclanthology.org/D19-1475/',
                                                  release='https://copenlu.github.io/publication/2019_emnlp_augenstein/',
                                                  relation='Paper confirms partial shared origin. Exact raw IDs/claims were not acquired for this pass.'),
                          'LIAR++':dict(release='https://github.com/land-fbk/benchmark-gen-explanations',
                                        relation='Documented LIAR-PLUS derivative. Reserved with original family.'),
                          'PolitiHop':dict(paper='https://www.ijcai.org/proceedings/2021/0536.pdf',relation='PolitiFact evidence collection; reserved pending native document crosswalk.')
                      }))
    print({split:r['native_id_overlap_by_original_split'] for split,r in derivatives.items()})


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--author',type=Path,required=True)
    p.add_argument('--liar-plus',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())


if __name__=='__main__':
    cli()
