"""Default-off, stdlib-only readout of the frozen saved-adapter evaluation.

The original 44-task pilot stays inconclusive. Fresh and pooled populations are
new tests; neither this reader nor a passing NLL result promotes a model.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import struct
import threading
import time

HERE = Path(__file__).resolve().parent
MARGIN = .01
DRAWS = 10000
SEED = 7
LABELS = ('selected_saved', 'compact_saved')
RECORD_KEYS = ('example_id', 'instance_id', 'repo', 'family', 'rank',
    'evaluation_index', 'padding', 'physical_target_tokens', 'target_tokens',
    'input_tokens', 'nll_sum')


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pinned(path, digest):
    require(sha(path) == digest, 'Evidence SHA256 differs: ' + str(path))
    return read(path)


def token_digest(examples):
    content = [{key: row[key] for key in ('input_ids', 'loss_start', 'target_tokens')}
               for row in examples]
    return hashlib.sha256(json.dumps(content, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def validate_fixture(fixture):
    require(fixture['format'] == 'sft_quality_eval_v1'
            and fixture['role'] == 'evaluation_only', 'Evaluation-only fixture required')
    examples = fixture['examples']
    require(examples and len({row['example_id'] for row in examples}) == len(examples),
            'Missing or duplicate evaluation examples')
    for row in examples:
        ids, start = row['input_ids'], row['loss_start']
        require(row['evaluation_only'] is True and type(start) is int
                and 0 < start < len(ids) and len(ids) - start == row['target_tokens']
                and all(type(token) is int and token >= 0 for token in ids),
                'Evaluation token/mask/role contract differs')
    require(fixture['global_input_tokens'] == sum(len(row['input_ids']) for row in examples)
            and fixture['global_target_tokens'] == sum(row['target_tokens'] for row in examples)
            and fixture['unique_instances'] == len({row['source']['instance_id'] for row in examples})
            and fixture['tokens_and_masks_sha256'] == token_digest(examples),
            'Evaluation counts/token-mask digest differs')
    return examples


def summarize(rows):
    count = sum(row['target_tokens'] for row in rows)
    total = math.fsum(row['nll_sum'] for row in rows)
    require(count > 0, 'Empty target denominator')
    return {'target_tokens': count, 'nll_sum': total, 'nll': total / count}


def aggregate(rows):
    """Independent reproduction of the original scorer's summary arithmetic."""
    require(rows and all(not row['padding'] for row in rows), 'Real rows required')
    groups = {}
    for field, output in (('instance_id', 'per_task'), ('repo', 'per_repo'), ('family', 'per_family')):
        groups[output] = {key: summarize([row for row in rows if row[field] == key])
                         for key in sorted({row[field] for row in rows})}
    return {**summarize(rows), 'input_tokens': sum(row['input_tokens'] for row in rows),
        'real_examples': len(rows), 'physical_forward_calls': len(rows),
        'padding_forward_calls': 0, **groups,
        'macro_task_nll': math.fsum(row['nll'] for row in groups['per_task'].values())
                          / len(groups['per_task']),
        'scope': 'Common-native SFT teacher-forced NLL; no repair/convergence claim'}


def quality_rows(quality, fixture, fixture_sha):
    examples = validate_fixture(fixture)
    require(quality['inputs_sha256'] == fixture_sha
            and quality['scope'] == 'Common-native teacher-forced NLL; evaluation time/energy excluded from training loop',
            'Original common-native scorer/fixture scope differs')
    ranks = quality['per_rank']
    require([rank['rank'] for rank in ranks] == list(range(6)), 'Six ordered evaluation ranks required')
    rows = []
    for rank in ranks:
        expected = list(range(rank['rank'], len(examples), 6))
        require([row['evaluation_index'] for row in rank['records']] == expected,
                'Missing, duplicate, or reassigned evaluation forwards')
        rows.extend(rank['records'])
    rows.sort(key=lambda row: row['evaluation_index'])
    require(len(rows) == len(examples) == 66, 'Combined evaluation needs 66 real forwards and zero padding')
    for index, (row, example) in enumerate(zip(rows, examples)):
        require(type(row['evaluation_index']) is int and row['evaluation_index'] == index
                and row['rank'] == index % 6 and row['padding'] is False
                and row['example_id'] == example['example_id']
                and row['instance_id'] == example['source']['instance_id']
                and row['repo'] == example['source']['repo'] and row['family'] == example['family']
                and row['physical_target_tokens'] == row['target_tokens'] == example['target_tokens']
                and row['input_tokens'] == len(example['input_ids'])
                and type(row['nll_sum']) in (int, float) and math.isfinite(row['nll_sum'])
                and row['nll_sum'] >= 0, 'Raw evaluation identity/count/finite NLL differs at index ' + str(index))
    require(quality['score'] == aggregate(rows), 'Published summary differs from independent raw-score aggregation')
    return rows


def repeated_old_rows(rows, old_quality):
    old = sorted([row for rank in old_quality['per_rank'] for row in rank['records']
                  if not row['padding']], key=lambda row: row['evaluation_index'])
    require(len(old) == 44 and len(rows) == 66, 'Original/repeated cohort size differs')
    changed = [{'instance_id': a['instance_id'], 'evaluation_index': a['evaluation_index'],
                'fields': [key for key in RECORD_KEYS if a[key] != b[key]]}
               for a, b in zip(old, rows[:44]) if any(a[key] != b[key] for key in RECORD_KEYS)]
    require(not changed, 'Original44 per-task scores failed exact repeat: ' + json.dumps(changed))
    original = aggregate(old)
    for key in ('target_tokens', 'nll_sum', 'nll', 'input_tokens', 'real_examples',
                'per_task', 'per_repo', 'per_family', 'macro_task_nll', 'scope'):
        require(original[key] == old_quality['score'][key], 'Retained original raw/summary mismatch: ' + key)
    return {'real_tasks': 44, 'compared_fields': list(RECORD_KEYS),
        'per_task_score_rule': 'Exact equality of every retained real record; no tolerance or post-outcome exclusions',
        'all_task_scores_exact': True, 'retained_score': old_quality['score']}


def percentile(values, probability):
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap(selected, compact):
    require(selected.keys() == compact.keys() and selected, 'Paired repository identities differ')
    clusters = []
    for name in sorted(selected):
        a, b = selected[name], compact[name]
        require(a['target_tokens'] == b['target_tokens'] and a['target_tokens'] > 0,
                'Paired repository target denominator differs')
        clusters.append((b['nll_sum'] - a['nll_sum'], a['target_tokens']))
    rng, values = random.Random(SEED), []
    for _ in range(DRAWS):
        draw = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        values.append(math.fsum(value[0] for value in draw) / sum(value[1] for value in draw))
    return {'unit': 'paired heldout repository clusters', 'clusters': len(clusters),
        'draws': DRAWS, 'seed': SEED,
        'method': 'Percentile paired cluster bootstrap, one-sided95% upper bound',
        'upper95_nats_per_token': percentile(values, .95),
        'median_nats_per_token': percentile(values, .5),
        'scope': 'Holdout sampling uncertainty only; no training-seed replication or guaranteed finite-sample coverage'}


def population(selected, compact, description):
    a, b = aggregate(selected), aggregate(compact)
    require([tuple(row[key] for key in RECORD_KEYS[:-1]) for row in selected]
            == [tuple(row[key] for key in RECORD_KEYS[:-1]) for row in compact], 'Paired task identities differ')
    bound = bootstrap(a['per_repo'], b['per_repo'])
    delta = b['nll'] - a['nll']
    supported = delta <= MARGIN and bound['upper95_nats_per_token'] <= MARGIN
    status = ('SAVED_ADAPTER_NLL_NONINFERIORITY_SUPPORTED' if supported else
              'SAVED_ADAPTER_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN' if delta > MARGIN else
              'SAVED_ADAPTER_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE')
    def tails(field):
        return sorted([{'group': name, 'selected_nll': row['nll'],
            'compact_nll': b[field][name]['nll'],
            'delta_nats_per_token': b[field][name]['nll'] - row['nll'],
            'target_tokens': row['target_tokens']} for name, row in a[field].items()],
            key=lambda row: (-row['delta_nats_per_token'], row['group']))
    return {'population': description, 'status': status, 'supported': supported,
        'selected': a, 'compact': b, 'delta_nats_per_token': delta,
        'margin_nats_per_token': MARGIN, 'repo_bootstrap': bound,
        'point_within_margin': delta <= MARGIN,
        'one_sided_upper95_within_margin': bound['upper95_nats_per_token'] <= MARGIN,
        'all_per_repo_deltas': tails('per_repo'), 'all_per_task_deltas': tails('per_task'),
        'all_per_family_deltas': tails('per_family')}


def adapter_metadata(path, tensor_order):
    """Read the safetensors header and stream tensor-byte hashes; no tensors loaded."""
    path = Path(path)
    with path.open('rb') as stream:
        raw_length = stream.read(8)
        require(len(raw_length) == 8, 'Incomplete adapter header')
        length = struct.unpack('<Q', raw_length)[0]
        require(0 < length <= 16 * 1024 * 1024, 'Invalid adapter header size')
        raw = stream.read(length)
        require(len(raw) == length, 'Incomplete adapter header JSON')
        header = json.loads(raw)
        rows = {}
        previous = 0
        widths = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8}
        names = [name for name in header if name != '__metadata__']
        require(names, 'No adapter tensors')
        require(len(tensor_order) == len(names) and set(tensor_order) == set(names),
                'Loaded trainable adapter names differ from serialized header')
        for name in sorted(names, key=lambda key: header[key]['data_offsets'][0]):
            desc = header[name]
            begin, end = desc['data_offsets']
            require(desc['dtype'] in widths and all(type(n) is int and n >= 0 for n in desc['shape'])
                    and begin == previous and end - begin == math.prod(desc['shape']) * widths[desc['dtype']],
                    'Invalid adapter tensor layout: ' + name)
            stream.seek(8 + length + begin)
            digest, remaining = hashlib.sha256(), end - begin
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                require(block, 'Incomplete adapter tensor bytes')
                digest.update(block); remaining -= len(block)
            rows[name] = {'shape': desc['shape'], 'dtype': desc['dtype'], 'sha256': digest.hexdigest()}
            previous = end
        require(path.stat().st_size == 8 + length + previous, 'Adapter file extent differs from header')
        ordered_digest = hashlib.sha256()
        for name in tensor_order:
            begin, end = header[name]['data_offsets']
            stream.seek(8 + length + begin)
            remaining = end - begin
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                require(block, 'Incomplete ordered adapter byte hash')
                ordered_digest.update(block); remaining -= len(block)
    return {'file_sha256': sha(path), 'tensors': {name: rows[name] for name in sorted(rows)},
            'tensor_count': len(rows), 'header_sha256': hashlib.sha256(raw_length + raw).hexdigest(),
            'tensor_order': tensor_order, 'adapter_bytes_sha256': ordered_digest.hexdigest()}


def argument(command, flag):
    flag = '--' + flag
    positions = [(index, value) for index, value in enumerate(command)
                 if value == flag or value.startswith(flag + '=')]
    require(len(positions) == 1, 'Missing or repeated argument: ' + flag)
    index, value = positions[0]
    if value.startswith(flag + '='):
        return value[len(flag) + 1:]
    require(index + 1 < len(command),
            'Missing or repeated argument: ' + flag)
    return command[index + 1]


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


def source_fork_proof(source, plan):
    contract = plan['source_fork_contract']
    seam = '    torch.cuda.synchronize()\n    setup_energy = energy.interval(setup_start, energy.snapshot())\n'
    insertion = '    _saved_evaluation_seam(policy, evaluate_quality, args, torch, dist, rank, world, device, uuids)\n    return\n'
    require(contract == {'insertion_count': 1, 'seam': seam, 'insertion': insertion,
        'factory_scorer_before_seam_unchanged': True,
        'returns_before_setup_sync_training_tensors_hooks_optimizer_and_training_loop': True,
        'executed_source_is_original_sft': False}, 'Original one-seam source-fork contract differs')
    require(source.count(seam) == 1, 'Original evaluation seam is ambiguous')
    fork = source.replace(seam, insertion + seam, 1)
    require(hashlib.sha256(fork.encode()).hexdigest() == plan['executed_source_fork_sha256'],
            'Executed source-fork SHA256 differs')
    original = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    changed = next(node for node in ast.parse(fork).body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    index = next(i for i, node in enumerate(changed.body) if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
        and node.value.func.id == '_saved_evaluation_seam')
    require(isinstance(changed.body[index + 1], ast.Return) and changed.body[index + 1].value is None,
            'Evaluation source fork does not return immediately')
    require(ast.dump(ast.Module(body=changed.body[:index], type_ignores=[]), include_attributes=False)
            == ast.dump(ast.Module(body=original.body[:index], type_ignores=[]), include_attributes=False),
            'Factory/native scorer AST changed before the evaluation seam')
    # Nested function bodies are definitions here; the unchanged scorer runs
    # only through the guarded evaluation seam. All original training is later.
    calls = []
    for node in original.body[:index]:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        calls += [child.func.attr if isinstance(child.func, ast.Attribute) else
                  child.func.id if isinstance(child.func, ast.Name) else ''
                  for child in ast.walk(node) if isinstance(child, ast.Call)]
    require(not set(calls).intersection(('backward', 'AdamW', 'Optimizer', 'step')),
            'An optimizer/backward/step call precedes the evaluation source seam')
    return {'original_SFT_SHA256': hashlib.sha256(source.encode()).hexdigest(),
        'executed_source_fork_SHA256': plan['executed_source_fork_sha256'],
        'factory_and_native_scorer_prefix_AST_exact': True,
        'single_evaluation_call_then_return': True,
        'optimizer_backward_step_calls_before_seam': 0,
        'scope': 'Source reachability plus runtime forbidden-call/state witnesses; no execution of model code by this reader'}


def load_evaluation(path, preparation):
    path = Path(path)
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(path / 'job.json') == launch['job_sha256'], 'Job changed after dispatch')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt.get('timed_out') is False and not receipt.get('resource_violation')
            and 0 < receipt['wall_seconds'] <= job['timeout_seconds'], 'Evaluation did not complete within its bound')
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'Six exclusive training-board reservation required')
    require(job['source_sha256'] == launch['source_sha256'], 'Launched source closure differs')
    executed = [str(path / 'worker') if value == '{output}' else value for value in job['command']]
    require(executed == launch['command'] == receipt['command'], 'Actual evaluation argv differs from sealed dispatch')
    command = job['command']
    require(command.count('--run') == 1 and argument(command, 'nproc-per-node') == '6'
            and argument(command, 'output') == '{output}', 'Default-off six-rank evaluation dispatch changed')
    entry = str(HERE / 'e2b_compact_saved_quality_resume_20261008.py')
    require(command.count(entry) == 1, 'Wrong saved-adapter evaluation entry')
    for name, digest in job['source_sha256'].items():
        require(sha(path / 'sources' / digest) == digest, 'Archived source differs: ' + name)
    plan_path = argument(command, 'plan')
    digest = job['source_sha256'][plan_path]
    plan = read(path / 'sources' / digest)
    require(plan['dispatch_admitted'] is True, 'Preparation alone cannot admit GPU evaluation')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'source_sha256'):
            require(plan[key] == value, 'Prespecified evaluation contract changed: ' + key)
    require(all(plan['source_sha256'].get(name) == value for name, value in preparation['source_sha256'].items()),
            'Evaluation source/fixture/adapter identity differs from preparation')
    require(job['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}),
            'Job closure differs from the archived admitted plan')
    require(launch['uuids'] == plan['uuids'] and len(set(plan['uuids'])) == 6,
            'Ordered runtime device identities differ')
    limits = preparation['resources']
    require(all(job[key] == limits[key] for key in ('cpu_threads', 'worker_threads', 'max_ram_gib',
            'timeout_seconds', 'max_gpu_memory_mib')), 'Evaluation resource reservation differs')
    source = (path / 'sources' / job['source_sha256'][plan['sft_worker']]).read_text()
    proof = source_fork_proof(source, plan)
    summary = read(path / 'worker/evaluation-result.json')
    require(summary['status'] == 'SAVED_ADAPTER_NATIVE_EVALUATION_COMPLETED'
            and summary['labels'] == list(LABELS) and summary['world_size'] == 6
            and all(summary[key] == 0 for key in ('training_updates', 'optimizer_constructions', 'backward_calls'))
            and summary['plan_sha256'] == digest
            and summary['executed_source_fork_sha256'] == plan['executed_source_fork_sha256'],
            'Actual evaluation completion/source/zero-training witness differs')
    quality = read(path / 'worker/quality.json')
    require(set(quality) == set(LABELS), 'Both saved-adapter labels required')
    witnesses = [read(path / f'worker/saved-adapter-runtime-rank{rank}.json') for rank in range(6)]
    return {'path': path, 'job': job, 'launch': launch, 'receipt': receipt,
        'plan': plan, 'plan_sha256': digest, 'source_proof': proof,
        'quality': quality, 'witnesses': witnesses}


def validate_runtime(item, records, adapters):
    plan = item['plan']
    original = [str(item['path'] / 'worker') if value == '{output}' else value
                for value in plan['sft_arguments']]
    for flag, expected in (('model', 'e2b'), ('attention', 'eager'), ('softmax', 'torch'),
            ('checkpoint-cache', 'none'), ('assignment', 'original'), ('activation-storage', 'gpu'),
            ('quality-inputs', plan['quality_inputs']), ('quality-inputs-sha256', plan['quality_inputs_sha256'])):
        require(argument(original, flag) == expected, 'Original native SFT factory/scorer argument changed: ' + flag)
    for rank, witness in enumerate(item['witnesses']):
        require(witness['schema'] == 'e2b_compact_saved_quality_runtime_v1'
            and witness['rank'] == rank and witness['world_size'] == 6
            and witness['GPU_uuid'] == plan['uuids'][rank]
            and witness['completed'] is True and witness['NCCL_closed'] is True
            and witness['plan_sha256'] == item['plan_sha256']
            and witness['entry_source_sha256'] == plan['source_sha256'][str(HERE / 'e2b_compact_saved_quality_resume_20261008.py')]
            and witness['original_SFT_source_sha256'] == plan['source_sha256'][plan['sft_worker']]
            and witness['executed_source_fork_sha256'] == plan['executed_source_fork_sha256']
            and witness['training_updates'] == witness['optimizer_constructions'] == witness['backward_calls'] == 0
            and witness['candidate_attention_installed'] is False
            and witness['quality_inputs_sha256'] == plan['quality_inputs_sha256']
            and witness['actual_SFT_factory_argv'] == original,
            'Rank runtime source/device/zero-training/NCCL contract differs: ' + str(rank))
        require(set(witness['loaded_adapters']) == set(witness['evaluations']) == set(LABELS),
                'Incomplete runtime adapter/evaluation labels')
        for label in LABELS:
            loaded, expected = witness['loaded_adapters'][label], adapters[label]
            names = [row['name'] for row in loaded['parameters']]
            require(loaded['path'] == plan['saved_adapters'][label]['path']
                and loaded['file_sha256'] == expected['file_sha256'] == plan['saved_adapters'][label]['sha256']
                and loaded['parameter_count'] == expected['tensor_count'] == len(names)
                and names == expected['tensor_order']
                and loaded['exact_trainable_names'] is True
                and loaded['all_shape_dtype_finite_copy_checks'] is True
                and loaded['adapter_bytes_sha256'] == expected['adapter_bytes_sha256'],
                'Loaded final-adapter file/name/ordered-byte binding differs')
            for row in loaded['parameters']:
                value = expected['tensors'][row['name']]
                require('lora_' in row['name'] and row['shape'] == value['shape']
                        and row['dtype'] == 'torch.bfloat16' and value['dtype'] == 'BF16'
                        and row['expected_sha256'] == row['actual_sha256'] == value['sha256']
                        and row['finite'] is True and row['copy_bytes_equal'] is True,
                        'Loaded adapter shape/dtype/finite/represented bytes differ: ' + row['name'])
            state = witness['evaluations'][label]
            rows = [row for row in records[label] if row['rank'] == rank]
            digest = hashlib.sha256(json.dumps(rows, sort_keys=True,
                separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            require(valid_digest(state['state_before_sha256']) and valid_digest(state['rng_before_sha256'])
                    and state['state_before_sha256'] == state['state_after_sha256']
                    and state['rng_before_sha256'] == state['rng_after_sha256']
                    and all(state[key] is True for key in ('state_preserved', 'rng_preserved', 'optimizer_is_None'))
                    and state['physical_forward_calls'] == state['real_examples'] == len(rows) == 11
                    and state['padding_forward_calls'] == 0
                    and state['target_tokens'] == sum(row['target_tokens'] for row in rows)
                    and state['evaluation_indices'] == [row['evaluation_index'] for row in rows]
                    and state['records_sha256'] == digest,
                    'Native score/state/RNG/actual-forward witness differs')


def analyze(job, reader_plan):
    require(reader_plan['reader_sha256'] == sha(Path(__file__)), 'Statistical reader differs from prespecification')
    require(reader_plan['margin_nats_per_token'] == MARGIN and reader_plan['bootstrap_draws'] == DRAWS
            and reader_plan['bootstrap_seed'] == SEED and reader_plan['both_population_gates_required'] is True
            and reader_plan['automatic_promotion'] is False, 'Statistical decision was changed')
    preparation = pinned(reader_plan['evaluation_preparation_plan'], reader_plan['evaluation_preparation_plan_sha256'])
    cpu_proof = pinned(reader_plan['evaluation_CPU_proof'], reader_plan['evaluation_CPU_proof_sha256'])
    require(cpu_proof['status'] == 'PASS_CPU_ONLY_NO_MODEL_OR_GPU'
            and cpu_proof['entry_sha256'] == preparation['source_sha256'][str(HERE / 'e2b_compact_saved_quality_resume_20261008.py')]
            and cpu_proof['plan_sha256'] == reader_plan['evaluation_preparation_plan_sha256']
            and cpu_proof['executed_source_fork_sha256'] == preparation['executed_source_fork_sha256']
            and cpu_proof['original_main_AST_equal_after_removing_exact_two_inserted_statements'] is True
            and cpu_proof['return_precedes_optimizer_and_training'] is True,
            'Independent evaluation source-fork/zero-training CPU proof differs')
    pilot = pinned(reader_plan['original_pilot_readout'], reader_plan['original_pilot_readout_sha256'])
    require(pilot['status'] == 'PILOT_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE'
            and pilot['quality_margin_nats_per_token'] == MARGIN
            and pilot['automatic_promotion'] is False, 'Original inconclusive pilot verdict changed')
    fixture = pinned(preparation['quality_inputs'], preparation['quality_inputs_sha256'])
    fresh_path = preparation['fresh_inputs']
    fresh = pinned(fresh_path, preparation['source_sha256'][fresh_path])
    old = pinned(reader_plan['old_fixture'], reader_plan['old_fixture_sha256'])
    all_examples, fresh_examples, old_examples = [validate_fixture(value) for value in (fixture, fresh, old)]
    require(all_examples == old_examples + fresh_examples and len(old_examples) == 44
            and len(fresh_examples) == 22 and len(all_examples) == 66,
            'Prespecified old/fresh fixture ordering or complete population differs')
    old_repos = {row['source']['repo'] for row in old_examples}
    fresh_repos = {row['source']['repo'] for row in fresh_examples}
    require(len(old_repos) == 23 and len(fresh_repos) == 20 and not old_repos.intersection(fresh_repos)
            and not {row['source']['instance_id'] for row in old_examples}.intersection(
                    row['source']['instance_id'] for row in fresh_examples)
            and fixture['global_input_tokens'] == 104339 and fixture['global_target_tokens'] == 4268
            and fresh['global_input_tokens'] == 30028 and fresh['global_target_tokens'] == 1418,
            'Distinct additional population/count contract differs')
    item = load_evaluation(job, preparation)
    records = {label: quality_rows(item['quality'][label], fixture, preparation['quality_inputs_sha256']) for label in LABELS}
    repeated, adapters = {}, {}
    for label in LABELS:
        info = preparation['saved_adapters'][label]
        retained = pinned(info['original_quality_path'], preparation['source_sha256'][info['original_quality_path']])
        require(info['original_quality_label'] == 'update6', 'Saved final checkpoint label changed')
        repeated[label] = repeated_old_rows(records[label], retained['update6'])
        order = [row['name'] for row in item['witnesses'][0]['loaded_adapters'][label]['parameters']]
        adapters[label] = adapter_metadata(info['path'], order)
    validate_runtime(item, records, adapters)
    original_bound = bootstrap(repeated[LABELS[0]]['retained_score']['per_repo'],
                               repeated[LABELS[1]]['retained_score']['per_repo'])
    original_delta = repeated[LABELS[1]]['retained_score']['nll'] - repeated[LABELS[0]]['retained_score']['nll']
    require(original_bound == pilot['repo_bootstrap'] and original_delta == pilot['final_delta_nats_per_token'],
            'Retained original44 uncertainty arithmetic changed')
    additional = population(records[LABELS[0]][44:], records[LABELS[1]][44:],
        'Fresh22 tasks /20 distinct repositories from a curated additional external teacher cohort')
    pooled = population(records[LABELS[0]], records[LABELS[1]],
        'Expanded66 tasks /43 repositories; new pooled population, not a retroactive original44 test')
    supported = additional['supported'] and pooled['supported']
    paths = [Path(__file__), Path(reader_plan['evaluation_preparation_plan']), Path(reader_plan['evaluation_CPU_proof']),
             Path(reader_plan['original_pilot_readout']), Path(reader_plan['old_fixture']),
             Path(preparation['quality_inputs']), Path(preparation['fresh_inputs'])]
    paths += [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json')]
    paths += list((item['path'] / 'worker').glob('*.json'))
    for label in LABELS:
        paths += [Path(preparation['saved_adapters'][label][key]) for key in ('path', 'original_quality_path')]
    return {'schema': 'e2b_compact_saved_quality_readout_resume_20261008_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'ADDITIONAL_AND_EXPANDED_POPULATION_NLL_SUPPORTED' if supported else
                  'ADDITIONAL_OR_EXPANDED_POPULATION_NLL_NOT_SUPPORTED',
        'both_population_gates_supported': supported, 'automatic_promotion': False,
        'original44': {'status': pilot['status'], 'verdict_unchanged': True,
            'final_delta_nats_per_token': original_delta, 'repo_bootstrap': original_bound,
            'per_task_exact_repeat': repeated},
        'fresh22': additional, 'expanded66': pooled,
        'source_fork_proof': item['source_proof'], 'runtime_witnesses': item['witnesses'],
        'saved_adapter_metadata': adapters, 'evaluation_wall_seconds': item['receipt']['wall_seconds'],
        'decision': preparation['decision'], 'prespecified_analysis': preparation['prospective_analysis'],
        'evidence_sha256': {str(path): sha(path) for path in paths},
        'qualification': {'native_evaluation_integrity': 'Six completed ranks; saved bytes, source fork, zero training, RNG/state and raw records verified',
            'teacher_forced_NLL': 'Additional-cohort and expanded-population results only',
            'operation_numerics': 'Original native and compact strict dQ failures remain retained; this statistical readout cannot override them',
            'training': 'Existing one-seed six-update saved adapters; no new training, convergence or repair-quality qualification'},
        'limits': ['Original44 remains inconclusive; pooling does not retroactively change its prespecified test.',
            'Fresh tasks form a distinct curated external population; some are outside the prior benchmark cohort.',
            'Repository bootstrap concerns holdout sampling, not training-seed replication or guaranteed finite-sample coverage.',
            'Both fresh and pooled gates are required; no case exclusions, optional stopping or further pooling are permitted by this plan.',
            'No automatic best-configuration promotion, numerical-strict override or time/energy-to-convergence claim.',
            'No raw model/adapter tensors were deserialized by this stdlib CPU reader; adapter bytes were streamed solely for hashes.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0,
            'GPU_calls': 0, 'tensor_loads': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.job and args.output, 'Declare reader plan, completed evaluation job and exclusive output')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {42, 43})
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    result = analyze(args.job.resolve(), read(args.plan))
    stop.set(); watcher.join(timeout=1)
    result['reader_plan_sha256'] = sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RAM_cap_GiB': 2, 'worker_timeout_seconds': 110, 'Torch_imports': 0, 'GPU_calls': 0, 'tensor_loads': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
