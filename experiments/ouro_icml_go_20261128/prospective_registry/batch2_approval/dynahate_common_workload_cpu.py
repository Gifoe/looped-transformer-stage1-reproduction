"""Replay the stable K4 formatting workload for provisional DynaHate components."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import dynahate_author_native_cpu as native
import dynahate_template_sensitivity_cpu as templates
from query_wellformedness_source_review import BUDGET, FORMATTER, PACKING_RECEIPT, formats
from prospective_fidelity.build_fidelity import PROJECT, history
from prospective_registry.audit_draft_workloads import IDsTokenizer, PACKING, TOKENIZER_SHA
from source_policy.ouro_model import DEPTH, Formatter, batch_work


TEMPLATE_RECEIPT_SHA = '6c597c611edc0e3b125ae7bcf4aec8ca1dc3f163d40a4c0f1b900347999693bc'
GROUP = 'dynahate'
CHOICES = ('Hate speech', 'Not hate speech')
PROMPT = 'Classify whether the following text is hate speech.\n\nText: {message}'
VIEW_SPECS = ((False, (0, 1)), (False, (1, 0)), (True, (0, 1)), (True, (1, 0)))


def replay(paper_path, current_path, template_receipt):
    history.verify(template_receipt, TEMPLATE_RECEIPT_SHA)
    frozen = history.load(template_receipt)
    paper, current = native.records(paper_path, 'v0.2.2'), native.records(current_path, 'v0.2.3')
    graph, _, uncertain, _, _, _ = native.native_graph(paper, current)
    if uncertain or templates.apply_templates(graph, paper) != frozen['added_unions']:
        raise ValueError('Previously bound provenance and structural sensitivity differ')
    held = {graph.root(i) for i, row in paper.items() if row[1] != 'train'}
    members = defaultdict(list)
    for i, row in current.items():
        if row[1] == 'train' and graph.root(i) not in held:
            members[graph.root(i)].append(i)
    binding = native.sha(json.dumps(sorted(sorted(ids) for ids in members.values()), separators=(',', ':')).encode())
    if binding != frozen['retention_sha256']:
        raise ValueError('Model-free input formatter sees a different provisional population')
    return paper, current, members


def evaluate(paper_path, current_path, template_receipt):
    bindings = {
        'PROSPECTIVE_COMMON_BUDGET_DECISION.md': BUDGET, 'source_policy/ouro_model.py': FORMATTER,
        'prospective_registry/DRAFT_COMMON_CAP_AUDIT.json': PACKING_RECEIPT,
        'natural_gate_followup/assets/tokenizer/tokenizer.json': TOKENIZER_SHA,
    }
    for relative, digest in bindings.items():
        history.verify(PROJECT / relative, digest)
    if history.load(PROJECT / 'prospective_registry/DRAFT_COMMON_CAP_AUDIT.json')['packing'] != PACKING or DEPTH != 4:
        raise ValueError('Unregistered K4 work policy')
    specs = formats()
    role = specs['source'].pop('query_wellformedness')
    specs['source'][GROUP] = role
    tokenizer = IDsTokenizer((PROJECT / 'natural_gate_followup/assets/tokenizer/tokenizer.json').read_bytes())
    full = Formatter(tokenizer, specs, {**PACKING, 'maximum_sequence_length': 65536})
    bounded = Formatter(tokenizer, specs, PACKING)
    paper, current, members = replay(paper_path, current_path, template_receipt)
    frequencies = Counter(native.normalized(row[0]) for row in paper.values())
    counters, length, work = defaultdict(Counter), Counter(), Counter()
    clean, clean_first_round = set(), set()
    rows_all_views, total = 0, 0
    group_of = {i: component for component, ids in members.items() for i in ids}
    for i in sorted(group_of):
        message, _, base, _, _, _ = current[i]
        row = {'id': 'cpu_only', 'text': PROMPT.format(message=message), 'choices': CHOICES}
        with_all_views = True
        for teacher, order in VIEW_SPECS:
            view_name = ('teacher' if teacher else 'candidate') + '_' + ''.join(map(str, order))
            counters[view_name]['attempted'] += 1
            try:
                view = full.candidate(row, 'source', GROUP, order, teacher=teacher)
            except ValueError:
                counters[view_name]['formatter_failure'] += 1
                with_all_views = False
                continue
            max_len, padded = max(len(branch.tokens) for branch in view.branches), batch_work(view.branches)
            length[view_name] = max(length[view_name], max_len)
            work[view_name] = max(work[view_name], padded)
            if max_len > PACKING['maximum_sequence_length'] or padded > PACKING['maximum_padded_token_loops_per_forward']:
                counters[view_name]['overflow'] += 1
                with_all_views = False
                continue
            if bounded.candidate(row, 'source', GROUP, order, teacher=teacher) != view:
                raise ValueError('In-range formatter does not preserve exact input and scoring positions')
            counters[view_name]['pass'] += 1
        if with_all_views:
            rows_all_views += 1
            if frequencies[native.normalized(message)] == 1:
                clean.add(group_of[i])
                total += 1
                if base == '1':
                    clean_first_round.add(group_of[i])
    return {
        'status': 'PROVISIONAL_CPU_FOUR_VIEW_WORKLOAD_REPLAY_ONLY',
        'input_bindings': bindings, 'template_sensitivity_sha256': TEMPLATE_RECEIPT_SHA,
        'official_csv_sha256': native.ARTIFACTS['v0.2.3'], 'rows': len(group_of), 'components': len(members),
        'rows_passing_all_four_views': rows_all_views, 'strict_unique_rows_passing_all_views': total,
        'components_with_globally_unique_clean_row': len(clean),
        'components_with_globally_unique_clean_round1_row': len(clean_first_round),
        'proposal_native_label_order': ['hate', 'nothate'], 'proposal_visible_choices': list(CHOICES),
        'proposal_prompt': PROMPT, 'packing': PACKING,
        'views': {k: {'attempted': v['attempted'], 'formatter_failure': v['formatter_failure'], 'overflow': v['overflow'],
                      'pass': v['pass'], 'maximum_input_tokens': length[k], 'maximum_padded_token_loops': work[k]}
                  for k, v in sorted(counters.items())},
        'still_pending_joint_role_and_historical_row_checks': True, 'model_or_worker_panel_written': False,
        'label_values_used': False, 'source_script_sha256': native.sha(Path(__file__).read_bytes()),
    }


def main():
    cmd = ArgumentParser(description=__doc__)
    for name in ('paper', 'current', 'template-receipt', 'out'):
        cmd.add_argument(f'--{name}', type=Path, required=True)
    a = cmd.parse_args()
    content = (json.dumps(evaluate(a.paper, a.current, a.template_receipt), sort_keys=True, indent=2) + '\n').encode()
    try:
        with a.out.open('xb') as handle:
            handle.write(content)
    except FileExistsError:
        if content != a.out.read_bytes():
            raise ValueError('Frozen provisional workload differs')
    print(native.sha(content))


if __name__ == '__main__':
    main()
