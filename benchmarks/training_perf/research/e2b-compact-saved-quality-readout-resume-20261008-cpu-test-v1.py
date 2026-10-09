"""Bounded stdlib synthetic/adversarial proof; never loads Torch or a model."""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
READER = HERE / 'e2b_compact_saved_quality_readout_resume_20261008.py'
PLAN = HERE / 'e2b-compact-saved-quality-readout-resume-20261008-plan-v1.json'
OUTPUT = HERE / 'e2b-compact-saved-quality-readout-resume-20261008-cpu-proof-v1.json'
spec = importlib.util.spec_from_file_location('_saved_quality_reader_cpu', READER)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
began = time.monotonic()
tests = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    tests.append(name)


def rejects(name, call):
    try:
        call()
    except (ValueError, KeyError, StopIteration):
        tests.append(name)
    else:
        raise AssertionError('Accepted invalid evidence: ' + name)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


reader_plan = reader.read(PLAN)
preparation = reader.pinned(reader_plan['evaluation_preparation_plan'], reader_plan['evaluation_preparation_plan_sha256'])
fixture = reader.read(preparation['quality_inputs'])
examples = reader.validate_fixture(fixture)
retained = {label: reader.read(info['original_quality_path'])['update6']
            for label, info in preparation['saved_adapters'].items()}
records = {}
for label in reader.LABELS:
    rows = sorted([copy.deepcopy(row) for rank in retained[label]['per_rank']
                   for row in rank['records'] if not row['padding']], key=lambda row: row['evaluation_index'])
    for index, example in enumerate(examples[44:], 44):
        rows.append({'example_id': example['example_id'], 'instance_id': example['source']['instance_id'],
            'repo': example['source']['repo'], 'family': example['family'], 'rank': index % 6,
            'evaluation_index': index, 'padding': False, 'physical_target_tokens': example['target_tokens'],
            'target_tokens': example['target_tokens'], 'input_tokens': len(example['input_ids']),
            'nll_sum': example['target_tokens'] * (3.5 if label == reader.LABELS[0] else 3.45)})
    records[label] = rows
quality = {label: {'score': reader.aggregate(rows),
    'per_rank': [{'rank': rank, 'records': [row for row in rows if row['rank'] == rank]} for rank in range(6)],
    'inputs_sha256': preparation['quality_inputs_sha256'],
    'scope': 'Common-native teacher-forced NLL; evaluation time/energy excluded from training loop'}
    for label, rows in records.items()}
for label in reader.LABELS:
    check('complete66_raw_identity_' + label,
          reader.quality_rows(quality[label], fixture, preparation['quality_inputs_sha256']) == records[label])
    check('exact_original44_repeat_' + label, reader.repeated_old_rows(records[label], retained[label])['all_task_scores_exact'])
    changed = copy.deepcopy(records[label]); changed[3]['nll_sum'] = math.nextafter(changed[3]['nll_sum'], math.inf)
    rejects('one_ULP_original_score_change_' + label, lambda: reader.repeated_old_rows(changed, retained[label]))

tree = ast.parse((HERE / 'sft_quality_nll_v1.py').read_text())
nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
         and node.name in ('token_digest', 'validate_fixture', 'aggregate_nll')]
namespace = {'hashlib': hashlib, 'json': json, 'math': math}
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<AST-only original aggregation>', 'exec'), namespace)
check('independent_aggregation_exact_original_scorer', all(
    namespace['aggregate_nll'](rows, fixture, world_size=6) == reader.aggregate(rows) for rows in records.values()))
tree = ast.parse((HERE / 'analyze_sft_quality_pair_v1.py').read_text())
nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('bootstrap', 'percentile')]
import random
namespace = {'math': math, 'random': random}
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<AST-only original bootstrap>', 'exec'), namespace)
old_repos = [retained[label]['score']['per_repo'] for label in reader.LABELS]
check('bootstrap_exact_original_10000_seed7', reader.bootstrap(*old_repos) == namespace['bootstrap'](*old_repos))
for change in ('index', 'rank', 'padding', 'target', 'nonfinite', 'summary'):
    changed = copy.deepcopy(quality[reader.LABELS[0]])
    row = changed['per_rank'][0]['records'][0]
    if change == 'index': row['evaluation_index'] = 6
    if change == 'rank': row['rank'] = 1
    if change == 'padding': row['padding'] = True
    if change == 'target': row['target_tokens'] -= 1
    if change == 'nonfinite': row['nll_sum'] = float('nan')
    if change == 'summary': changed['score']['nll_sum'] += .01
    rejects('raw_' + change, lambda: reader.quality_rows(changed, fixture, preparation['quality_inputs_sha256']))
check('torchrun_equals_argument', reader.argument(['--nproc-per-node=6'], 'nproc-per-node') == '6')
rejects('duplicate_argument', lambda: reader.argument(['--output=x', '--output', 'x'], 'output'))

with tempfile.TemporaryDirectory(prefix='e2b_saved_quality_cpu_') as temporary:
    root = Path(temporary); (root / 'sources').mkdir(); (root / 'worker').mkdir()
    plan = copy.deepcopy(preparation); plan['dispatch_admitted'] = True
    plan_path = root / 'admitted-plan.json'; write(plan_path, plan); plan_sha = reader.sha(plan_path)
    sources = dict(plan['source_sha256'], **{str(plan_path): plan_sha})
    for path, sha256 in sources.items():
        destination = root / 'sources' / sha256
        if not destination.exists(): destination.symlink_to(path)
    entry = HERE / 'e2b_compact_saved_quality_resume_20261008.py'
    command = ['torchrun', '--standalone', '--nproc-per-node=6', '--', str(entry), '--run',
               '--plan', str(plan_path), '--output', '{output}']
    job = {key: plan['resources'][key] for key in ('cpu_threads', 'worker_threads', 'max_ram_gib',
                                                  'timeout_seconds', 'max_gpu_memory_mib')}
    job.update(command=command, source_sha256=sources, gpus=list(range(6)))
    write(root / 'job.json', job)
    actual = [str(root / 'worker') if value == '{output}' else value for value in command]
    write(root / 'launch.json', {'job_sha256': reader.sha(root / 'job.json'),
          'gpus': list(range(6)), 'source_sha256': sources, 'command': actual, 'uuids': plan['uuids']})
    write(root / 'receipt.json', {'exit_code': 0, 'reason': 'completed', 'timed_out': False,
          'wall_seconds': 1, 'gpus': list(range(6)), 'command': actual})
    write(root / 'worker/quality.json', quality)
    write(root / 'worker/evaluation-result.json', {'status': 'SAVED_ADAPTER_NATIVE_EVALUATION_COMPLETED',
        'labels': list(reader.LABELS), 'world_size': 6, 'training_updates': 0,
        'optimizer_constructions': 0, 'backward_calls': 0, 'plan_sha256': plan_sha,
        'executed_source_fork_sha256': plan['executed_source_fork_sha256']})
    adapters = {}
    for label in reader.LABELS:
        header = plan['saved_adapters'][label]['header']
        order = list(header)
        adapters[label] = reader.adapter_metadata(plan['saved_adapters'][label]['path'], order)
    original = [str(root / 'worker') if value == '{output}' else value for value in plan['sft_arguments']]
    for rank in range(6):
        witness = {'schema': 'e2b_compact_saved_quality_runtime_v1', 'rank': rank, 'world_size': 6,
            'GPU_uuid': plan['uuids'][rank], 'completed': True, 'NCCL_closed': True,
            'plan_sha256': plan_sha, 'entry_source_sha256': plan['source_sha256'][str(entry)],
            'original_SFT_source_sha256': plan['source_sha256'][plan['sft_worker']],
            'executed_source_fork_sha256': plan['executed_source_fork_sha256'],
            'training_updates': 0, 'optimizer_constructions': 0, 'backward_calls': 0,
            'candidate_attention_installed': False, 'quality_inputs_sha256': plan['quality_inputs_sha256'],
            'actual_SFT_factory_argv': original, 'loaded_adapters': {}, 'evaluations': {}}
        for label in reader.LABELS:
            metadata = adapters[label]
            witness['loaded_adapters'][label] = {'path': plan['saved_adapters'][label]['path'],
                'file_sha256': metadata['file_sha256'], 'parameter_count': metadata['tensor_count'],
                'exact_trainable_names': True, 'all_shape_dtype_finite_copy_checks': True,
                'adapter_bytes_sha256': metadata['adapter_bytes_sha256'], 'parameters': [
                    {'name': name, 'shape': metadata['tensors'][name]['shape'], 'dtype': 'torch.bfloat16',
                     'expected_sha256': metadata['tensors'][name]['sha256'],
                     'actual_sha256': metadata['tensors'][name]['sha256'], 'finite': True, 'copy_bytes_equal': True}
                    for name in metadata['tensor_order']]}
            rows = [row for row in records[label] if row['rank'] == rank]
            witness['evaluations'][label] = {'state_before_sha256': '1' * 64, 'state_after_sha256': '1' * 64,
                'rng_before_sha256': '2' * 64, 'rng_after_sha256': '2' * 64,
                'state_preserved': True, 'rng_preserved': True, 'optimizer_is_None': True,
                'physical_forward_calls': 11, 'real_examples': 11, 'padding_forward_calls': 0,
                'target_tokens': sum(row['target_tokens'] for row in rows),
                'evaluation_indices': [row['evaluation_index'] for row in rows], 'records_sha256': digest(rows)}
        write(root / f'worker/saved-adapter-runtime-rank{rank}.json', witness)
    result = reader.analyze(root, reader_plan)
    check('synthetic_complete_six_rank_readout', result['both_population_gates_supported'])
    check('synthetic_preserves_original_inconclusive', result['original44']['status'] == 'PILOT_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE')
    check('synthetic_zero_promotion_and_numerical_override', result['automatic_promotion'] is False
          and 'cannot override' in result['qualification']['operation_numerics'])
    item = reader.load_evaluation(root, preparation)
    for change in ('NCCL', 'GPU', 'backward', 'optimizer', 'adapter_hash', 'dtype', 'state', 'rng', 'records', 'empty_digest'):
        changed = copy.deepcopy(item)
        witness = changed['witnesses'][0]
        state = witness['evaluations'][reader.LABELS[0]]
        loaded = witness['loaded_adapters'][reader.LABELS[0]]
        if change == 'NCCL': witness['NCCL_closed'] = False
        if change == 'GPU': witness['GPU_uuid'] = plan['uuids'][1]
        if change == 'backward': witness['backward_calls'] = 1
        if change == 'optimizer': witness['optimizer_constructions'] = 1
        if change == 'adapter_hash': loaded['parameters'][0]['actual_sha256'] = '0' * 64
        if change == 'dtype': loaded['parameters'][0]['dtype'] = 'torch.float16'
        if change == 'state': state['state_after_sha256'] = '0' * 64
        if change == 'rng': state['rng_after_sha256'] = '0' * 64
        if change == 'records': state['records_sha256'] = '0' * 64
        if change == 'empty_digest': state['state_before_sha256'] = state['state_after_sha256'] = None
        rejects('runtime_' + change, lambda: reader.validate_runtime(changed, records, adapters))
    changed = copy.deepcopy(preparation); changed['source_fork_contract']['insertion_count'] = 2
    rejects('source_seam_change', lambda: reader.source_fork_proof(Path(plan['sft_worker']).read_text(), changed))
    mismatch = copy.deepcopy(quality)
    mismatch[reader.LABELS[0]]['per_rank'][0]['records'][0]['nll_sum'] += .01
    rows = sorted([row for rank in mismatch[reader.LABELS[0]]['per_rank'] for row in rank['records']], key=lambda row: row['evaluation_index'])
    mismatch[reader.LABELS[0]]['score'] = reader.aggregate(rows)
    write(root / 'worker/quality.json', mismatch)
    rejects('end_to_end_old_score_blocks_new_evidence', lambda: reader.analyze(root, reader_plan))

check('no_Torch_or_safetensors_import', not any(name == 'torch' or name.startswith(('torch.', 'safetensors')) for name in sys.modules))
proof = {'schema': 'e2b_compact_saved_quality_readout_CPU_proof_v1', 'status': 'PASS',
    'tests': tests, 'test_count': len(tests), 'all_new_scores_and_runtime_receipts': 'Synthetic only; no actual GPU evaluation outcome asserted',
    'reader_sha256': reader.sha(READER), 'test_source_sha256': reader.sha(Path(__file__)),
    'reader_plan_sha256': reader.sha(PLAN), 'original_repo_bootstrap_exact': reader.bootstrap(*old_repos),
    'resources': {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'Torch_imports': 0, 'GPU_calls': 0, 'tensor_loads': 0, 'raw_adapter_bytes': 'Streamed only for SHA256; no tensors deserialized'}}
with OUTPUT.open('x') as stream:
    json.dump(proof, stream, indent=2, allow_nan=False); stream.write('\n')
print(json.dumps({'status': proof['status'], 'tests': len(tests), 'output': str(OUTPUT), 'resources': proof['resources']}))
