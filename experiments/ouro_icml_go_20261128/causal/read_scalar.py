"""Frozen rank-one gate intervention on the V5 Phase2 MMLU four-letter endpoint."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


RELEASE = 'aac82bcf3c3c1ca140a4edc457e4feddc484262e'
MODEL_REVISION = '574fa66cb8bf5abdc979642d01cf2b79b16bfab1'
MODEL_SHA = '58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af'
TOKENIZER_SHA = 'fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d'
CONTROLLER_SHA = '031cdc280bf88993ebd5d448ed41d3217b1aa13fe4b23844f0495407ea63d4d6'
ARCHIVAL_COHORT_SHA = 'e909c7e0baae4a2d5e2b96d9685eea475613670b96bc2595404841c4937982da'
MINIMAL_SHA = '408e932cfd27dc010162d3e46fc6dc95d8b36704563440879b9f93b021353940'
MODEL_ASSETS = {
    'config.json': 'ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3',
    'configuration_ouro.py': '950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb',
    'modeling_ouro.py': 'c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413',
    'special_tokens_map.json': '55087bb8409060d9cb0f80495e34f4e0d8a84f68a799a6b0cab3132be0aae319',
    'tokenizer_config.json': '7e010da95d71b0fa1aa809552922c74cc1dd98d628f21ba39ca6c35aa18d5d91',
    'tokenizer.json': TOKENIZER_SHA,
    'merges.txt': '0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510',
    'vocab.json': '7b9de3f47796abf8d00ab96be299fea0dc9afdf1827f34e7e0b9fb44593efe5c',
    'model.safetensors': MODEL_SHA,
}
PROTOCOL = 'v5_phase2_mmlu_four_letter'
SALT = 'astra-gate-v1'
SUBCOHORTS = {'validation500': 500, 'dev158': 158}
MAPS = 4
DEPTH, HOOK_CALL, CAP = 4, 3, 0.45
DOSE, EQUIVALENCE = 1.0, 0.01
IDENTITY_LIMIT_NATS = 0.001
ARMS = ('native_zero', 'natural', 'strata_mean', *(f'strata_shuffle_{k}' for k in range(MAPS)))
CODE = Path(__file__).resolve()


def encode_json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def digest(*fields):
    return hashlib.sha256(encode_json(fields)).hexdigest()


def sha(path):
    fingerprint = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            fingerprint.update(chunk)
    return fingerprint.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write(path, value):
    """Atomically create a canonical result or verify an existing result is identical."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode_json(value)
    descriptor, candidate = tempfile.mkstemp(dir=path.parent, suffix='.partial')
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(candidate, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f'Immutable artifact mismatch: {path}')
    finally:
        Path(candidate).unlink()
    return hashlib.sha256(data).hexdigest()


def require_file(path, expected):
    if sha(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return load(path)


def parse_record(row):
    item_id = str(row.get('sample_id', row.get('id', '')))
    source = row.get('candidate', row)
    question = str(source['question']).strip()
    if 'options' in source:
        options = source['options']
        gold = int(source['gold'])
    elif isinstance(source['choices'], dict):
        options = source['choices']['text']
        labels = [str(value).strip() for value in source['choices']['label']]
        key = str(source['answerKey']).strip()
        gold = labels.index(key) if key in labels else int(key)
    else:
        options = source['choices']
        answer = str(source['answer']).strip()
        gold = int(answer) if answer.isdigit() else ord(answer[0].upper()) - 65
    options = [str(choice).strip() for choice in options]
    if not item_id or not question or len(options) != 4 or not all(options) or not 0 <= gold < 4:
        raise ValueError(f'Invalid four-option record: {item_id}')
    return item_id, question, options, gold


def split(item_id):
    return 'calibration' if int(digest(SALT, item_id)[:2], 16) < 51 else 'confirmation'


def prompt(question, options):
    choices = '\n'.join(f'{letter}. {option}' for letter, option in zip('ABCD', options, strict=True))
    return f'Question: {question}\n{choices}\nAnswer:'


def inputs_from_sources(all_rows, subcohort_rows, mode):
    records = [parse_record(row) for row in all_rows]
    raw_aux = [parse_record(row) for row in subcohort_rows]
    auxiliary = {row[0]: row[1:] for row in raw_aux}
    if len(auxiliary) != len(raw_aux) or len({row[0] for row in records}) != len(records):
        raise ValueError('Duplicate archival IDs')
    if auxiliary.keys() - {row[0] for row in records}:
        raise ValueError('Auxiliary IDs are absent from the complete cohort')
    by_split = {'calibration': [], 'confirmation': []}
    rows = []
    for item_id, question, options, gold in records:
        if item_id in auxiliary and (question, options, gold) != auxiliary[item_id]:
            raise ValueError(f'Auxiliary row differs from complete cohort: {item_id}')
        subcohort = 'dev158' if item_id in auxiliary else 'validation500'
        partition = split(item_id)
        text = prompt(question, options)
        rows.append(dict(id=item_id, question_key=digest(question), subcohort=subcohort,
                         split=partition, protocol=PROTOCOL, prompt=text))
        by_split[partition].append(dict(id=item_id, gold=gold))
    tally = Counter(row['subcohort'] for row in rows)
    if mode == 'retrospective_development' and tally != SUBCOHORTS:
        raise ValueError(f'Expected the archival development subcohorts: {tally}')
    if not all(by_split.values()):
        raise ValueError('Both split roles must be represented')
    return rows, by_split


def prepare(args):
    if sha(args.all_cohort) != args.all_sha:
        raise ValueError(f'Unexpected input SHA-256: {args.all_cohort}')
    archived = jsonl(args.all_cohort)
    if args.mode == 'retrospective_development' and args.all_sha != ARCHIVAL_COHORT_SHA:
        raise ValueError('Retrospective development mode requires the exact 658-row archive')
    if (args.aux_cohort is None) != (args.aux_sha is None):
        raise ValueError('Supply both --aux-cohort and --aux-sha for a separate auxiliary file')
    if args.aux_cohort is None:
        cut = SUBCOHORTS['validation500'] if args.mode == 'retrospective_development' else len(archived) // 2
        aux = archived[cut:]
    else:
        if sha(args.aux_cohort) != args.aux_sha:
            raise ValueError(f'Unexpected input SHA-256: {args.aux_cohort}')
        aux = jsonl(args.aux_cohort)
    if args.mode == 'retrospective_development':
        expected_aux = archived[SUBCOHORTS['validation500']:]
        if [parse_record(row) for row in aux] != [parse_record(row) for row in expected_aux]:
            raise ValueError('The auxiliary rows differ from the frozen 158-item tail')
    rows, labels = inputs_from_sources(archived, aux, args.mode)
    label_hashes = {partition: write(args.out / f'{partition}_labels.json', values)
                    for partition, values in labels.items()}
    output = dict(schema=1, code_sha256=sha(CODE), scope=args.mode, official_test_used=False,
                  endpoint=PROTOCOL, release=RELEASE,
                  source_sha256={'all': args.all_sha, 'auxiliary_file': args.aux_sha, 'auxiliary_canonical_rows': digest(aux)},
                  label_sha256=label_hashes, split_hash='SHA256(canonical JSON array [salt,id] then LF), first byte < 51',
                  salt=SALT, evidence_population='historically observed development inputs', rows=rows)
    print(write(args.out / 'INPUTS.json', output))


def tokenized(inputs, tokenizer):
    letters = [tokenizer.encode(' ' + letter, add_special_tokens=False) for letter in 'ABCD']
    if any(len(value) != 1 for value in letters) or len({value[0] for value in letters}) != 4:
        raise ValueError('Tokenizer does not implement the four locked single-token letters')
    enc = [tokenizer.encode(row['prompt'], add_special_tokens=False)[-512:] for row in inputs['rows']]
    if not all(enc):
        raise ValueError('Empty prompt encoding')
    return enc, [letter[0] for letter in letters]


def pack(sequences, pad_id, device):
    widths = torch.tensor([len(tokens) for tokens in sequences], device=device)
    rows = torch.arange(len(sequences), device=device)
    position = widths - 1
    ids = torch.full((len(sequences), max(map(len, sequences))), pad_id, dtype=torch.long, device=device)
    attention = (torch.arange(ids.shape[1], device=device)[None, :] < widths[:, None]).long()
    for idx, tokens in enumerate(sequences):
        ids[idx, :len(tokens)] = torch.tensor(tokens, device=device)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[rows, position] = True
    return ids, attention, mask, rows, position


def natural_state(h, net):
    """Return the actual scalar from the original clipped delta, with independent parity diagnostics."""
    write_axis = net.out.weight[:, 0].float()
    axis_norm = torch.linalg.vector_norm(write_axis)
    direction = write_axis / axis_norm
    norm = torch.linalg.vector_norm(h, dim=-1)
    if torch.any(norm <= 0):
        raise ValueError('Zero recipient hidden-state norm')
    delta = net.delta(h)
    scalar = (delta @ direction) / norm
    uncapped = axis_norm * net.encode(h).squeeze(-1) / norm
    reconstruction = norm[:, None] * scalar[:, None] * direction
    scal_error = (scalar - uncapped.clamp(-CAP, CAP)).abs()
    residual = torch.linalg.vector_norm((delta - reconstruction), dim=-1) / norm
    return norm, scalar, uncapped, direction, delta, residual, scal_error


def change_selected(hidden, mask, override, net):
    """Apply a post-cap scalar only on the original predictor mask."""
    if override is None:
        return hidden
    if isinstance(override, str):
        if override != 'natural':
            raise ValueError(f'Unknown intervention: {override}')
        hf = hidden.float()
        return (hf + DOSE * net.delta(hf) * mask.unsqueeze(-1)).to(hidden.dtype)
    selected = hidden[mask].float()
    direction = torch.nn.functional.normalize(net.out.weight[:, 0].float(), dim=0)
    norm = torch.linalg.vector_norm(selected, dim=-1)
    if override.shape != norm.shape:
        raise ValueError('One scalar per active predictor is required')
    edited = hidden.clone()
    edited[mask] = (selected + DOSE * norm[:, None] * override[:, None] * direction).to(hidden.dtype)
    return edited


@torch.inference_mode()
def forward(model, net, packed, override=None, capture_only=False):
    ids, attention, mask, rows, position = packed
    core = model.model
    original_depth = core.total_ut_steps
    core.total_ut_steps = DEPTH
    count = 0
    feature = None

    def boundary(_, args):
        nonlocal count, feature
        count += 1
        if count != HOOK_CALL:
            return None
        hidden = args[0]
        if capture_only or isinstance(override, str):
            feature = natural_state(hidden[mask].float(), net)
        if capture_only or override is None:
            return None
        result = change_selected(hidden, mask, override, net)
        return (result, *args[1:])

    hook = core.norm.register_forward_pre_hook(boundary)
    try:
        _, states, _ = core(input_ids=ids, attention_mask=attention, use_cache=False)
        if count != DEPTH or len(states) != DEPTH:
            raise ValueError(f'Unexpected norm calls or recurrence depth: {count}, {len(states)}')
        if capture_only:
            return feature
        return model.lm_head(states[-1][rows, position]).float(), feature
    finally:
        hook.remove()
        core.total_ut_steps = original_depth


def asset_manifest(model_path):
    files = {name: sha(model_path / name) for name in MODEL_ASSETS}
    if files != MODEL_ASSETS:
        changed = [name for name in files if files[name] != MODEL_ASSETS[name]]
        raise ValueError(f'Model files differ from pinned revision: {changed}')
    return files


def runtime(args, inputs):
    assets = asset_manifest(args.model_dir)
    if sha(args.controller) != CONTROLLER_SHA or sha(args.minimal_source) != MINIMAL_SHA:
        raise ValueError('Unexpected controller or Minimal source bytes')
    import transformers
    spec = importlib.util.spec_from_file_location('frozen_minimal', args.minimal_source)
    minimal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(minimal)
    checkpoint = torch.load(args.controller, map_location='cpu', weights_only=True)
    net = minimal.Minimal(**checkpoint['arch'])
    if net.kind not in ('plain', 'linear') or net.rank != 1 or net.bound != CAP:
        raise ValueError('Expected one original clipped linear rank-one controller')
    net.load_state_dict(checkpoint['state'], strict=True)
    if net.out.weight.shape != (2048, 1) or not torch.isfinite(net.out.weight).all() or not net.out.weight.any():
        raise ValueError('Invalid frozen write axis')
    if not torch.isfinite(net.encode.weight).all():
        raise ValueError('Invalid frozen read axis')
    device = torch.device(args.device)
    net = net.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encode, letters = tokenized(inputs, tokenizer)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_dir, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={'': str(device)},
    ).requires_grad_(False).eval()
    assets_info = dict(files=assets, revision=MODEL_REVISION, letters=letters,
                       tokenized_sha256=digest(encode), pad_id=tokenizer.pad_token_id,
                       controller_sha256=CONTROLLER_SHA, minimal_source_sha256=MINIMAL_SHA,
                       torch=torch.__version__, transformers=transformers.__version__,
                       hidden_dtype=str(next(model.parameters()).dtype), device_type=device.type,
                       attention_implementation=getattr(model.config, '_attn_implementation', None),
                       accelerator=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    return model, net, encode, assets_info, device


class Slices:
    def __init__(self, folder, contract_sha):
        self.folder = Path(folder)
        self.contract_sha = contract_sha

    def read(self, index, ids):
        result_file = self.folder / f'{index:05d}.json'
        receipt = result_file.with_suffix('.receipt.json')
        if not receipt.exists():
            return None
        receipt_value = load(receipt)
        if receipt_value != dict(contract_sha256=self.contract_sha, result_sha256=sha(result_file), ids=ids):
            raise ValueError(f'Resume receipt mismatch: {result_file}')
        value = load(result_file)
        if [row['id'] for row in value] != ids:
            raise ValueError(f'Resume row order mismatch: {result_file}')
        return value

    def commit(self, index, values):
        result_file = self.folder / f'{index:05d}.json'
        ids = [row['id'] for row in values]
        value_hash = write(result_file, values)
        write(result_file.with_suffix('.receipt.json'),
              dict(contract_sha256=self.contract_sha, result_sha256=value_hash, ids=ids))


def batches(n, size):
    return ((start, min(start + size, n)) for start in range(0, n, size))


def capture(args):
    inputs = require_file(args.inputs, args.inputs_sha)
    if inputs['code_sha256'] != sha(CODE):
        raise ValueError('Input preparation code differs from capture code')
    model, net, sequences, assets, device = runtime(args, inputs)
    contract = dict(inputs_sha256=args.inputs_sha, code_sha256=sha(CODE), assets=assets,
                    stage='capture', depth=DEPTH, hook_call=HOOK_CALL, batch_size=args.batch_size)
    lock_hash = write(args.out / 'CAPTURE_LOCK.json', contract)
    shards = Slices(args.out / 'capture_shards', lock_hash)
    features = []
    for index, (start, stop) in enumerate(batches(len(sequences), args.batch_size)):
        rows = inputs['rows'][start:stop]
        ids = [row['id'] for row in rows]
        observed = shards.read(index, ids)
        if observed is None:
            packed = pack(sequences[start:stop], assets['pad_id'], device)
            norms, scalars, raw, _, _, residual, error = forward(model, net, packed, capture_only=True)
            observed = []
            zipped = zip(ids, norms.tolist(), scalars.tolist(), raw.tolist(), residual.tolist(), error.tolist(), strict=True)
            for offset, (item_id, norm, scalar, uncapped, orth_residual, approximation) in enumerate(zipped):
                length = len(sequences[start + offset])
                observed.append(dict(id=item_id, token_length=length, predictor_position=length - 1,
                                     norm=norm, scalar=scalar, uncapped=uncapped,
                                     saturated=abs(uncapped) >= CAP, reconstruction_residual=orth_residual,
                                     clip_formula_abs_error=approximation))
            shards.commit(index, observed)
        features.extend(observed)
    if max(max(row['reconstruction_residual'], row['clip_formula_abs_error']) for row in features) > 3e-6:
        raise ValueError('Natural gate fails rank-one reconstruction')
    print(write(args.out / 'CAPTURE.json', dict(lock=contract, lock_sha256=lock_hash, features=features)))


def role_count(group, role):
    return sum(row['split'] == role for row in group)


def supported(group):
    return role_count(group, 'calibration') >= 1 and role_count(group, 'confirmation') >= 2


def contiguous_groups(rows):
    by_length = defaultdict(list)
    for row in rows:
        by_length[row['token_length'].bit_length() - 1].append(row)
    complete, pending = [], []
    for length in sorted(by_length):
        pending.extend(by_length[length])
        if supported(pending):
            complete.append(pending)
            pending = []
    if complete and pending:
        complete[-1].extend(pending)
        pending = []
    return complete, pending


def same_question(a, b):
    return a['question_key'] == b['question_key']


def donor_maps(rows, group_id, role):
    """Each column is an exact seeded scalar permutation with no same-question donor."""
    if len(rows) < 2:
        return None
    cols = []
    used_donors = defaultdict(set)
    for trial in range(MAPS):
        seed = hashlib.sha256(f'{SALT}/permutation/{trial}'.encode('ascii')).hexdigest()
        order = sorted(rows, key=lambda row: digest(seed, role, group_id, row['id']))
        candidate_maps = []
        for shift in range(1, len(order)):
            cycle = order[shift:] + order[:shift]
            links = list(zip(order, cycle, strict=True))
            if any(same_question(recipient, donor) for recipient, donor in links):
                continue
            pairs = {recipient['id']: donor['id'] for recipient, donor in links}
            diversity = sum(donor not in used_donors[recipient] for recipient, donor in pairs.items())
            candidate_maps.append((-diversity, digest(seed, 'offset', group_id, shift), pairs))
        if not candidate_maps:
            return None
        pairs = min(candidate_maps, key=lambda candidate: candidate[:2])[2]
        for recipient, donor in pairs.items():
            used_donors[recipient].add(donor)
        cols.append(pairs)
    return cols


def seal_design(inputs, features):
    by_slice = defaultdict(list)
    features_by_id = {row['id']: row for row in features}
    all_ids = [row['id'] for row in inputs['rows']]
    if [row['id'] for row in features] != all_ids or len(features_by_id) != len(all_ids):
        raise ValueError('Capture feature IDs disagree with the sealed input order')
    confirmation_stems = {row['question_key'] for row in inputs['rows'] if row['split'] == 'confirmation'}
    rejected = {}
    for entry in inputs['rows']:
        row = {**features_by_id[entry['id']], **entry}
        if not 1 <= row['token_length'] <= 512 or row['predictor_position'] != row['token_length'] - 1:
            raise ValueError(f'Invalid predictor position: {row["id"]}')
        if not math.isfinite(row['norm']) or row['norm'] <= 0 or not abs(row['scalar']) <= CAP + 3e-6:
            raise ValueError(f'Invalid norm or scalar: {row["id"]}')
        if row['split'] == 'calibration' and row['question_key'] in confirmation_stems:
            rejected[row['id']] = 'question text shared with confirmation role'
            continue
        by_slice[row['protocol'], row['subcohort']].append(row)
    groups, assignments, norm_thresholds = [], {}, {}
    for (protocol, subcohort), rows in sorted(by_slice.items()):
        calibration_norms = [row['norm'] for row in rows if row['split'] == 'calibration']
        if not calibration_norms:
            rejected.update({row['id']: 'missing calibration subcohort' for row in rows})
            continue
        threshold = float(np.median(calibration_norms))
        norm_thresholds[subcohort] = threshold
        for bin_name, side in [('at_or_below', True), ('above', False)]:
            in_bin = [row for row in rows if (row['norm'] <= threshold) == side]
            merged, unsupported = contiguous_groups(in_bin)
            rejected.update({row['id']: 'no common support within norm bin' for row in unsupported})
            for group in merged:
                by_role = {role: [row for row in group if row['split'] == role]
                           for role in ('calibration', 'confirmation')}
                group_id = [protocol, subcohort, bin_name,
                            min(row['token_length'].bit_length() - 1 for row in group),
                            max(row['token_length'].bit_length() - 1 for row in group)]
                by_maps = {role: donor_maps(values, group_id, role) for role, values in by_role.items()}
                if by_maps['confirmation'] is None:
                    rejected.update({row['id']: 'no exact map avoiding same-question donors' for row in group})
                    continue
                calibration = by_role['calibration']
                mean = float(np.mean([row['scalar'] for row in calibration]))
                details = dict(stratum=group_id, n_calibration=len(calibration),
                               n_confirmation=len(by_role['confirmation']), mean=mean, calibration_ids=[row['id'] for row in calibration])
                groups.append(details)
                for role, rows_by_role in by_role.items():
                    maps = by_maps[role]
                    for row in rows_by_role:
                        donor_ids = [links[row['id']] for links in maps] if maps is not None else []
                        assignments[row['id']] = dict(stratum=group_id, mean=mean, split=role,
                                                        donor_ids=donor_ids,
                                                        donor_scalars=[features_by_id[donor]['scalar'] for donor in donor_ids])
    return dict(groups=groups, exclusions=rejected, assignments=assignments, norm_thresholds=norm_thresholds)


def seal(args):
    inputs = require_file(args.inputs, args.inputs_sha)
    capture_data = require_file(args.capture, args.capture_sha)
    capture_lock = capture_data['lock']
    if capture_lock['inputs_sha256'] != args.inputs_sha or capture_lock['code_sha256'] != sha(CODE):
        raise ValueError('Capture lock does not match inputs and code')
    design = seal_design(inputs, capture_data['features'])
    if not any(data['split'] == 'confirmation' for data in design['assignments'].values()):
        raise ValueError('No common confirmation support')
    plan = dict(schema=1, stage='frozen_intervention_design', code_sha256=sha(CODE), release=RELEASE,
                inputs_sha256=args.inputs_sha, capture_sha256=args.capture_sha, capture_lock=capture_lock,
                endpoint=PROTOCOL, depth=DEPTH, hook_call=HOOK_CALL, dose=DOSE, cap=CAP, arms=ARMS,
                bootstrap_seed=digest(SALT, 'bootstrap'), bootstrap_replicates=20000,
                weight_counts=SUBCOHORTS, equivalence_nats=EQUIVALENCE,
                identity_limit_nats=IDENTITY_LIMIT_NATS,
                calibration_probe=dict(lower=-0.05, upper=0.05, unit='normalized post-cap read scalar'),
                **design)
    print(write(args.out / 'INTERVENTION_LOCK.json', plan))


def quantile(values, q):
    return float(np.quantile(values, q))


def safe_mean(values):
    return float(np.mean(values)) if values else None


def checked_design(args):
    inputs = require_file(args.inputs, args.inputs_sha)
    plan = require_file(args.plan, args.plan_sha)
    captured = require_file(args.capture, args.capture_sha)
    if plan['capture_sha256'] != args.capture_sha or plan['inputs_sha256'] != args.inputs_sha:
        raise ValueError('Plan provenance changed')
    if plan['code_sha256'] != sha(CODE) or plan['capture_lock'] != captured['lock']:
        raise ValueError('Plan source or capture lock changed')
    independent = seal_design(inputs, captured['features'])
    if any(plan[key] != value for key, value in independent.items()):
        raise ValueError('Sealed map, memberships or fitted scalars differ from replay')
    return inputs, plan, captured


def load_labels(inputs, role, path):
    data = require_file(path, inputs['label_sha256'][role])
    expected = [row['id'] for row in inputs['rows'] if row['split'] == role]
    if expected != [row['id'] for row in data] or any(not 0 <= row['gold'] < 4 for row in data):
        raise ValueError(f'{role} labels do not match the sealed split')
    return {row['id']: row['gold'] for row in data}


def masked_logits(model, net, packed, variant, letters):
    logits, feature = forward(model, net, packed, override=variant)
    logits = logits[:, letters]
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite candidate logits')
    return logits, feature


def export_logits(logits):
    return logits.to(device='cpu', dtype=torch.float32).tolist()


def item_scores(values, gold):
    values = np.asarray(values, dtype=np.float64)
    logp = float(values[gold] - np.logaddexp.reduce(values))
    margin = float(values[gold] - np.delete(values, gold).max())
    pred = int(np.argmax(values))
    return dict(gold_logp=logp, gold_margin=margin, predicted=pred, accuracy=int(pred == gold))


def score_contract(args, role):
    inputs, plan, captured = checked_design(args)
    model, net, sequences, assets, device = runtime(args, inputs)
    if assets != plan['capture_lock']['assets']:
        raise ValueError('Inference environment differs from capture lock')
    return inputs, plan, captured, model, net, sequences, assets, device, role


def inference_rows(args, state, calibration, gate_sha=None):
    inputs, plan, captured, model, net, sequences, assets, device, role = state
    features = {row['id']: row for row in captured['features']}
    contract = dict(stage=role, code_sha256=sha(CODE), plan_sha256=args.plan_sha,
                    calibration_sha256=gate_sha, assets=assets)
    lock_sha = write(args.out / f'{role.upper()}_SCORE_LOCK.json', contract)
    shards = Slices(args.out / f'{role}_shards', lock_sha)
    predictions = []
    for index, (start, stop) in enumerate(batches(len(sequences), plan['capture_lock']['batch_size'])):
        rows = inputs['rows'][start:stop]
        choices = [plan['assignments'].get(row['id']) for row in rows]
        def include(data):
            return data and data['split'] == role and (bool(data['donor_ids']) or not calibration)
        eligible = [idx for idx, data in enumerate(choices) if include(data)]
        if not eligible:
            continue
        ids = [rows[idx]['id'] for idx in eligible]
        previous = shards.read(index, ids)
        if previous is not None:
            predictions.extend(previous)
            continue
        packed = pack(sequences[start:stop], assets['pad_id'], device)
        letters = assets['letters']
        if calibration:
            scored = {}
            for name, value in [('lower', -0.05), ('upper', 0.05)]:
                override = torch.full((len(rows),), value, device=device)
                logits, _ = masked_logits(model, net, packed, override, letters)
                scored[name] = export_logits(logits)
            parity = None
        else:
            scored, parity = confirmation_logits(model, net, packed, letters, rows, choices, eligible, features)
        records = []
        for idx in eligible:
            record = dict(id=rows[idx]['id'], logits={key: values[idx] for key, values in scored.items()})
            if parity is not None:
                record.update(parity[idx])
            records.append(record)
        shards.commit(index, records)
        predictions.extend(records)
    return predictions, lock_sha


def confirmation_logits(model, net, packed, letters, rows, choices, eligible, features):
    device = packed[0].device
    native, _ = masked_logits(model, net, packed, None, letters)
    natural, feature = masked_logits(model, net, packed, 'natural', letters)
    norms, scalars, _, _, _, _, _ = feature
    selected = torch.as_tensor(eligible, device=device)
    expected_norm = torch.as_tensor([features[rows[i]['id']]['norm'] for i in eligible], device=device)
    expected_scalar = torch.as_tensor([features[rows[i]['id']]['scalar'] for i in eligible], device=device)
    if not torch.allclose(norms[selected], expected_norm, rtol=2e-6, atol=2e-6):
        raise ValueError('Recipient norms changed since the pre-outcome capture')
    if not torch.allclose(scalars[selected], expected_scalar, rtol=2e-6, atol=2e-6):
        raise ValueError('Recipient scalars changed since the pre-outcome capture')
    identity, _ = masked_logits(model, net, packed, scalars, letters)
    max_logit_error = (identity - natural).abs().amax(-1)
    original_logp = natural.double().log_softmax(-1)
    identity_logp = identity.double().log_softmax(-1)
    max_logp_error = (original_logp - identity_logp).abs().amax(-1)
    total_variation = .5 * (original_logp.exp() - identity_logp.exp()).abs().sum(-1)
    parity = [dict(identity_four_letter_logits=values, identity_predicted=int(choice),
                   identity_max_logit_abs_error=logit_error, identity_max_logp_abs_error_nats=logp_error,
                   identity_total_variation=tv)
              for values, choice, logit_error, logp_error, tv in zip(
                  export_logits(identity), identity.argmax(-1).tolist(), max_logit_error.tolist(),
                  max_logp_error.tolist(), total_variation.tolist(), strict=True)]
    scored = dict(native_zero=export_logits(native), natural=export_logits(natural))
    for name in ARMS[2:]:
        values = torch.zeros_like(scalars)
        for idx in eligible:
            choice = choices[idx]
            values[idx] = choice['mean'] if name == 'strata_mean' else choice['donor_scalars'][int(name[-1])]
        logits, _ = masked_logits(model, net, packed, values, letters)
        scored[name] = export_logits(logits)
    return scored, parity


def macros(observations, observable):
    parts = {subcohort: [row[observable] for row in observations if row['subcohort'] == subcohort]
             for subcohort in SUBCOHORTS}
    if not all(parts.values()):
        return None
    total = sum(SUBCOHORTS.values())
    return sum(SUBCOHORTS[key] / total * np.asarray(values).mean(axis=0) for key, values in parts.items())


def calibrate(args):
    state = score_contract(args, 'calibration')
    inputs, plan, captured = state[:3]
    # Only calibration labels may be opened in this pre-confirmation command.
    labels = load_labels(inputs, 'calibration', args.labels)
    rows, lock_sha = inference_rows(args, state, calibration=True)
    row_features = {row['id']: row for row in captured['features']}
    example = {row['id']: row for row in inputs['rows']}
    measures = []
    for row in rows:
        item_id = row['id']
        gold = labels[item_id]
        entry = row_features[item_id]
        choice = plan['assignments'][item_id]
        logps = {arm: item_scores(values, gold)['gold_logp'] for arm, values in row['logits'].items()}
        sensitivity = (logps['upper'] - logps['lower']) / .10
        measures.append(dict(id=item_id, subcohort=example[item_id]['subcohort'], stratum=choice['stratum'],
                             scalar=entry['scalar'], sensitivity=sensitivity,
                             realized_map_prediction=[(entry['scalar'] - donor) * sensitivity for donor in choice['donor_scalars']],
                             probe_four_letter_logits=row['logits']))
    weighted = macros(measures, 'realized_map_prediction')
    forecast = None if weighted is None else float(np.mean(weighted))
    direction = ('indeterminate' if forecast is None else 'positive' if forecast > 0
                 else 'negative' if forecast < 0 else 'zero')
    by_stratum = defaultdict(list)
    for row in measures:
        by_stratum[tuple(row['stratum'])].append(row)
    expected = []
    for group, group_rows in by_stratum.items():
        slopes = np.asarray([row['sensitivity'] for row in group_rows])
        scalars = np.asarray([row['scalar'] for row in group_rows])
        n = len(slopes)
        uniform = n / (n - 1) * np.mean((slopes - slopes.mean()) * (scalars - scalars.mean()))
        expected.append(dict(stratum=group, n=n, uniform_no_self_expected_contrast=float(uniform),
                             all_questions_distinct=len({example[row['id']]['question_key'] for row in group_rows}) == n))
    result = dict(stage='sealed_pre_outcome_calibration_forecast', plan_sha256=args.plan_sha,
                  calibration_labels_sha256=inputs['label_sha256']['calibration'], score_lock_sha256=lock_sha,
                  direction=direction, forecast_nats=forecast, n=len(measures),
                  per_map_nats=None if weighted is None else weighted.tolist(),
                  uniform_no_self_expected_contrast=expected, rows=measures)
    print(write(args.out / 'CALIBRATION_FORECAST.json', result))


def score(args):
    forecast = require_file(args.calibration, args.calibration_sha)
    if forecast['stage'] != 'sealed_pre_outcome_calibration_forecast' or forecast['plan_sha256'] != args.plan_sha:
        raise ValueError('Calibration forecast belongs to another design')
    state = score_contract(args, 'confirmation')
    rows, lock_sha = inference_rows(args, state, calibration=False, gate_sha=args.calibration_sha)
    maximum = max(row['identity_max_logit_abs_error'] for row in rows)
    print(write(args.out / 'CONFIRMATION_LOGITS.json', dict(stage='confirmation_label_blind_logits',
                plan_sha256=args.plan_sha, calibration_sha256=args.calibration_sha,
                score_lock_sha256=lock_sha, identity_max_logit_abs_error=maximum, rows=rows)))


def summarize(values):
    a = list(values)
    return dict(n=len(a), mean=safe_mean(a), median=quantile(a, .5) if a else None,
                low=quantile(a, .05) if a else None, high=quantile(a, .95) if a else None)


def sign(value):
    return 'positive' if value > 0 else 'negative' if value < 0 else 'zero'


def balance_report(items):
    natural = [row['recipient']['scalar'] for row in items]
    per_map = []
    for index in range(MAPS):
        donors = [row['donors'][index] for row in items]
        donor_scalar = [donor['scalar'] for donor in donors]
        if sorted(natural) != sorted(donor_scalar):
            raise ValueError('Donor permutation fails exact scalar preservation')
        per_map.append(dict(
            index=index,
            scalar_marginal_preserved=True,
            norm_difference=summarize(donor['norm'] - row['recipient']['norm'] for row, donor in zip(items, donors, strict=True)),
            position_difference=summarize(donor['predictor_position'] - row['recipient']['predictor_position']
                                          for row, donor in zip(items, donors, strict=True)),
            absolute_norm_difference=summarize(abs(donor['norm'] - row['recipient']['norm'])
                                               for row, donor in zip(items, donors, strict=True)),
            scalar_shift=summarize(donor['scalar'] - row['recipient']['scalar'] for row, donor in zip(items, donors, strict=True)),
            same_sign_fraction=safe_mean([sign(donor['scalar']) == sign(row['recipient']['scalar'])
                                          for row, donor in zip(items, donors, strict=True)]),
        ))
    return dict(recipient_scalar=summarize(natural), recipient_norm=summarize(row['recipient']['norm'] for row in items),
                sign_counts=dict(Counter(sign(value) for value in natural)),
                saturation_fraction=safe_mean([row['recipient']['saturated'] for row in items]),
                mean_control_sign_counts=dict(Counter(sign(row['stratum_mean']) for row in items)),
                mean_control_scalar=summarize(row['stratum_mean'] for row in items),
                distinct_donor_counts=dict(Counter(len({donor['id'] for donor in row['donors']}) for row in items)),
                per_map=per_map)


def paired_bootstrap(items, plan):
    comparisons = {
        'natural_minus_mean_of_four_shuffles': lambda arm: np.mean([arm[f'strata_shuffle_{k}'] for k in range(MAPS)]),
        'natural_minus_strata_mean': lambda arm: arm['strata_mean'],
        'natural_minus_native_zero': lambda arm: arm['native_zero'],
        **{f'natural_minus_shuffle_{k}': (lambda arm, k=k: arm[f'strata_shuffle_{k}']) for k in range(MAPS)},
    }
    metrics = ('gold_logp', 'gold_margin', 'accuracy')
    specs = [(name, score_name, comparison) for name, comparison in comparisons.items() for score_name in metrics]
    rng = np.random.default_rng(int(plan['bootstrap_seed'][:16], 16))
    replicates = plan['bootstrap_replicates']
    out = {}
    weighted = np.zeros(len(specs))
    combined = np.zeros((replicates, len(specs)))
    total = sum(plan['weight_counts'].values())
    for key in plan['weight_counts']:
        selected = [row for row in items if row['subcohort'] == key]
        if not selected:
            out[key] = {'n': 0}
            continue
        measures = []
        for row in selected:
            keys = row['scores']
            differences = []
            for _, metric, control in specs:
                scalars = {name: value[metric] for name, value in keys.items()}
                differences.append(scalars['natural'] - control(scalars))
            measures.append(differences)
        a = np.asarray(measures)
        center = a.mean(axis=0)
        draws = np.empty((replicates, len(specs)))
        for start, stop in batches(replicates, 256):
            sample_indices = rng.integers(len(a), size=(stop - start, len(a)))
            draws[start:stop] = a[sample_indices].mean(axis=1)
        weight = plan['weight_counts'][key] / total
        weighted += weight * center
        combined += weight * draws
        out[key] = dict(n=len(selected), contrasts=format_contrasts(specs, center, draws))
    complete = all(out[key]['n'] > 0 for key in plan['weight_counts'])
    out['prespecified_weighted'] = format_contrasts(specs, weighted, combined) if complete else None
    return out


def format_contrasts(specs, center, draws):
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    output = {}
    for i, (name, metric, _) in enumerate(specs):
        cells = output.setdefault(name, {})
        cells[metric] = dict(difference=float(center[i]), ci95=[float(lower[i]), float(upper[i])])
    return output


def analyze(args):
    inputs, plan, captured = checked_design(args)
    forecast = require_file(args.calibration, args.calibration_sha)
    predictions = require_file(args.logits, args.logits_sha)
    if predictions['plan_sha256'] != args.plan_sha or predictions['calibration_sha256'] != args.calibration_sha:
        raise ValueError('Confirmation logits are not bound to the sealed plan and forecast')
    if forecast['plan_sha256'] != args.plan_sha or predictions['stage'] != 'confirmation_label_blind_logits':
        raise ValueError('Expected pre-outcome forecast and label-blind confirmation logits')
    labels = load_labels(inputs, 'confirmation', args.labels)
    by_id = {row['id']: row for row in inputs['rows']}
    all_features = {row['id']: row for row in captured['features']}
    expected = [row['id'] for row in inputs['rows'] if row['id'] in plan['assignments'] and row['split'] == 'confirmation']
    if expected != [row['id'] for row in predictions['rows']]:
        raise ValueError('Confirmation logits have wrong rows or ordering')
    items = []
    for row in predictions['rows']:
        item_id = row['id']
        gold = labels[item_id]
        design = plan['assignments'][item_id]
        if set(row['logits']) != set(ARMS) or any(len(vals) != 4 for vals in row['logits'].values()):
            raise ValueError(f'Incomplete scored arms: {item_id}')
        scores = {name: item_scores(values, gold) for name, values in row['logits'].items()}
        items.append(dict(id=item_id, subcohort=by_id[item_id]['subcohort'], stratum=design['stratum'], gold=gold,
                          recipient=all_features[item_id], donors=[all_features[donor] for donor in design['donor_ids']],
                          stratum_mean=design['mean'], scores=scores, four_letter_logits=row['logits'],
                          identity_four_letter_logits=row['identity_four_letter_logits'],
                          identity_max_logit_abs_error=row['identity_max_logit_abs_error'],
                          identity_max_logp_abs_error_nats=row['identity_max_logp_abs_error_nats'],
                          identity_total_variation=row['identity_total_variation'],
                          identity_predicted=row['identity_predicted'],
                          identity_prediction_agrees=row['identity_predicted'] == scores['natural']['predicted']))
    result = paired_bootstrap(items, plan)
    weighted = result['prespecified_weighted']
    primary = weighted['natural_minus_mean_of_four_shuffles']['gold_logp'] if weighted else None
    weighted_identity = macros(items, 'identity_max_logp_abs_error_nats')
    identity_pass = weighted_identity is not None and weighted_identity <= plan['identity_limit_nats']
    matched_arithmetic = None
    if not identity_pass:
        alternate = [dict(row, scores={**row['scores'], 'natural': item_scores(row['identity_four_letter_logits'], row['gold'])})
                     for row in items]
        contrast = paired_bootstrap(alternate, plan)['prespecified_weighted']
        if contrast is not None:
            matched_arithmetic = contrast['natural_minus_mean_of_four_shuffles']['gold_logp']
    if primary is None:
        conclusion, map_range = 'insufficient fixed-weight common support', None
    else:
        interval = primary['ci95']
        if interval[0] > EQUIVALENCE:
            conclusion = 'positive beyond practical threshold'
        elif interval[1] < -EQUIVALENCE:
            conclusion = 'negative beyond practical threshold'
        elif interval[0] > -EQUIVALENCE and interval[1] < EQUIVALENCE:
            conclusion = 'practically equivalent'
        else:
            conclusion = 'inconclusive against practical threshold'
        if not identity_pass:
            conclusion = 'descriptive only pending arithmetic parity'
        values = [weighted[f'natural_minus_shuffle_{k}']['gold_logp']['difference'] for k in range(MAPS)]
        map_range = [min(values), max(values)]
    support = Counter((row['split'], row['subcohort']) for row in inputs['rows'])
    measured = Counter(row['subcohort'] for row in items)
    strata = defaultdict(list)
    for row in items:
        strata[tuple(row['stratum'])].append(row)
    arm_summary = {name: {metric: float(np.mean([row['scores'][name][metric] for row in items]))
                           for metric in ('accuracy', 'gold_logp', 'gold_margin')} for name in ARMS}
    per_item_sha = write(args.out / 'ITEM_RESULTS.json', items)
    summary = dict(stage=inputs['scope'] + '_analysis', endpoint=PROTOCOL, release=RELEASE,
                   official_test_used=False, inputs_sha256=args.inputs_sha, plan_sha256=args.plan_sha,
                   forecast_sha256=args.calibration_sha, logits_sha256=args.logits_sha, items_sha256=per_item_sha,
                   calibration_direction=forecast['direction'], calibration_forecast_nats=forecast['forecast_nats'],
                   primary=primary, outcome=conclusion, across_realized_map_range_nats=map_range,
                   inference_scope='Item-resampling conditions on the existing items and four fixed donor maps. Maps are not independent item replicates. No new-map or new-source inference.',
                   supported_confirmation=dict(measured), n_confirmation=len(items),
                   total_confirmation={key: support['confirmation', key] for key in SUBCOHORTS},
                   total_calibration={key: support['calibration', key] for key in SUBCOHORTS},
                   exclusion_reasons=dict(Counter(plan['exclusions'].values())),
                   unweighted_arm_means=arm_summary, statistical_summary=result,
                   identity=dict(max_logit_abs_error=predictions['identity_max_logit_abs_error'],
                                 weighted_mean_max_logp_abs_error_nats=weighted_identity,
                                 max_logp_abs_error_nats=max(row['identity_max_logp_abs_error_nats'] for row in items),
                                 weighted_mean_total_variation=macros(items, 'identity_total_variation'),
                                 limit_nats=plan['identity_limit_nats'], pass_gate=bool(identity_pass),
                                 matched_arithmetic_sensitivity=matched_arithmetic,
                                 proportion_same_prediction=safe_mean([row['identity_prediction_agrees'] for row in items]),
                                 accuracy_change=safe_mean([int(row['identity_predicted'] == row['gold']) - row['scores']['natural']['accuracy'] for row in items])),
                   balance=balance_report(items), balance_per_stratum=[dict(stratum=group, **balance_report(rows))
                                                                      for group, rows in strata.items()])
    print(write(args.out / 'SUMMARY.json', summary))


def positive_integer(text):
    val = int(text)
    if val < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return val


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode_name', required=True)

    def json_arg(subparser, kind):
        subparser.add_argument(f'--{kind}', type=Path, required=True)
        subparser.add_argument(f'--{kind}-sha', required=True)

    for command in (prepare, capture, seal, calibrate, score, analyze):
        sub = modes.add_parser(command.__name__)
        sub.set_defaults(action=command)
        sub.add_argument('--out', type=Path, required=True)
        if command is prepare:
            sub.add_argument('--all-cohort', type=Path, required=True)
            sub.add_argument('--all-sha', required=True)
            sub.add_argument('--aux-cohort', type=Path)
            sub.add_argument('--aux-sha')
            sub.add_argument('--mode', choices=('retrospective_development', 'engineering_smoke'), default='retrospective_development')
        if command is not prepare:
            json_arg(sub, 'inputs')
        if command in (seal, calibrate, score, analyze):
            json_arg(sub, 'capture')
        if command in (calibrate, score, analyze):
            json_arg(sub, 'plan')
        if command in (score, analyze):
            json_arg(sub, 'calibration')
        if command in (calibrate, analyze):
            sub.add_argument('--labels', type=Path, required=True)
        if command is analyze:
            json_arg(sub, 'logits')
        if command in (capture, calibrate, score):
            sub.add_argument('--model-dir', type=Path, required=True)
            sub.add_argument('--controller', type=Path, required=True)
            sub.add_argument('--minimal-source', type=Path, required=True)
            sub.add_argument('--device', default='cuda:0')
        if command is capture:
            sub.add_argument('--batch-size', type=positive_integer, default=8)
    args = parser.parse_args()
    args.action(args)


if __name__ == '__main__':
    cli()
