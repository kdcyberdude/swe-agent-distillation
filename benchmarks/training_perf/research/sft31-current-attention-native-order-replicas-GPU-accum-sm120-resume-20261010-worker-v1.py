"""Default-off SM120 wrapper; the frozen R32 CPU/GPU operation bodies are reused."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention-native-order-replicas-GPU-accum-sm120-resume-20261010-'
PREP = HERE / (PREFIX + 'preparation-v1.json')
AP = HERE / (PREFIX + 'admitted-plan-v1.json')
SM89_WORKER = HERE / 'sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-worker-v1.py'
SM89_PREP = HERE / 'sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-preparation-v1.json'
SM89_JOB = 'sft31_current_attention_native_order_replicas_GPU_accum_screen_resume_20261010_gpu3_v1'
if hashlib.sha256(SM89_WORKER.read_bytes()).hexdigest() != '86395cfc3df5f629e50f3ed1c165b699ee1c65cdb67d5cfea9faf71b57a14461':
    raise ValueError('Frozen GPU accumulator worker source drift')
spec = importlib.util.spec_from_file_location('owned_frozen_R32_GPU_accum_worker', SM89_WORKER)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.PREP, base.AP = PREP, AP
base.scaffold.PREP, base.scaffold.AP = PREP, AP

RUN_CARD_SEAMS = [
    ('inherited_leases((3,))', 'inherited_leases((0,))'),
    ('Actual GPU3/CUBLASNone inherited lease', 'Actual GPU0/CUBLASNone inherited lease'),
    ('[props.major, props.minor] == [8, 9]', '[props.major, props.minor] == [12, 0]'),
    ('Actual SM89 allocation', 'Actual SM120 allocation'),
    ('rank=3,', 'rank=0,'),
    ('ACTUAL_SM89_R32_GPU_ACCUMULATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD',
     'ACTUAL_SM120_R32_GPU_ACCUMULATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD'),
]
QUEUE_CARD_SEAMS = [("job['gpus'] == [3]", "job['gpus'] == [0]"),
                    ("job['max_gpu_memory_mib'] == {'3': 4096}", "job['max_gpu_memory_mib'] == {'0': 4096}")]


def change(source, seams):
    changed = source
    for before, after in seams:
        base.scaffold.require(changed.count(before) == 1, 'One private SM120 card seam')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        base.scaffold.require(inverse.count(after) == 1, 'One SM120 card inverse seam')
        inverse = inverse.replace(after, before, 1)
    base.scaffold.require(inverse == source, 'Whole SM120 card inverse')
    return changed


# Reconstruct the already source-verified frozen runner without importing a
# framework or changing its admission, math, references, watchdog or cleanup.
source = base.SCAFFOLD.read_text()
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'run')
original_run = ast.get_source_segment(source, node) + '\n'
base.scaffold.require(hashlib.sha256(original_run.encode()).hexdigest() == base.SOURCE_INVERSES['run']['before_sha256'],
                      'Exact frozen original runner source')
SM89_run = change(original_run, base.RUN_SEAMS)
base.scaffold.require(hashlib.sha256(SM89_run.encode()).hexdigest() == base.SOURCE_INVERSES['run']['after_sha256'],
                      'Exact source-verified SM89 runner reconstruction')
SM120_run = change(SM89_run, RUN_CARD_SEAMS)
exec(compile(SM120_run, '<private_R32_SM120_card_runner>', 'exec'), vars(base.scaffold))
original_queue = inspect.getsource(base.queue_contract)
SM120_queue = change(original_queue, QUEUE_CARD_SEAMS)
exec(compile(SM120_queue, '<private_R32_SM120_queue_card_contract>', 'exec'), vars(base))
CARD_INVERSES = dict(run=dict(before_sha256=hashlib.sha256(SM89_run.encode()).hexdigest(),
    after_sha256=hashlib.sha256(SM120_run.encode()).hexdigest(), exact_whole_inverse=True, seams=RUN_CARD_SEAMS),
    queue=dict(before_sha256=hashlib.sha256(original_queue.encode()).hexdigest(),
    after_sha256=hashlib.sha256(SM120_queue.encode()).hexdigest(), exact_whole_inverse=True, seams=QUEUE_CARD_SEAMS))


def small_pinned(item):
    base.scaffold.require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'}
        and 0 < item['bytes'] <= 4 * 2**20, 'Bound actual SM89 prerequisite metadata')
    body = Path(item['path']).read_bytes()
    base.scaffold.require(len(body) == item['bytes'] and hashlib.sha256(body).hexdigest() == item['sha256'],
                          'Actual SM89 prerequisite metadata pin')
    return json.loads(body)


def SM89_gate(plan):
    refs = plan['SM89_prerequisite']
    base.scaffold.require(set(refs) == {'root_closed_readout', 'receipt', 'scalar', 'AP', 'MF'}
                          and all(item is not None for item in refs.values()), 'Actual SM89 closure not bound; SM120 held')
    close, receipt, scalar, prior_AP, manifest = (small_pinned(refs[k]) for k in ('root_closed_readout', 'receipt', 'scalar', 'AP', 'MF'))
    base.scaffold.require(close['runtime_source_archive_queue_lease_cleanup_closure_passed']
                          and close['actual_CPU_GPU_pair_and_repeat_diagnostics_passed'] and close['full_operations'] == 8, 'Actual SM89 source/lease/cleanup closure')
    for key in ('receipt', 'scalar'):
        base.scaffold.require(all(close['actual_receipt' if key == 'receipt' else 'actual_scalar_report'][field] == refs[key][field] for field in ('path', 'sha256')),
                              'Root SM89 closure joins actual ' + key)
    base.scaffold.require(receipt['label'] == SM89_JOB and receipt['exit_code'] == 0
        and receipt['reason'] == 'completed' and receipt['timed_out'] is False and receipt['gpus'] == [3]
        and len(receipt['finished_utc']) > 10, 'Actual completed SM89 diagnostic receipt')
    old = json.loads(SM89_PREP.read_text())
    expected_sources = {**old['source_sha256'], str(SM89_PREP): base.scaffold.sha(SM89_PREP), refs['AP']['path']: refs['AP']['sha256']}
    old_output = Path(refs['scalar']['path']).parent
    command = [str(old_output) if value == '{output}' else value for value in old['root_command']]
    base.scaffold.require(manifest['source_sha256'] == expected_sources and manifest['gpus'] == [3]
        and manifest['kind'] == 'diagnostic' and receipt['command'] == command
        and [str(old_output) if value == '{output}' else value for value in manifest['command']] == command,
        'Exact SM89 source registry and executed command')
    for key in ('metadata', 'retained_references', 'numerical_policy', 'Torch_git', 'candidate_source', 'control_candidate_source', 'head_chunks', 'operation_variants', 'full_operations'):
        base.scaffold.require(prior_AP[key] == old[key] == plan[key], 'Same SM89/SM120 mathematical contract: ' + key)
    base.scaffold.require(prior_AP['GPU'] == old['GPU'] and old['GPU']['index'] == 3
        and scalar['status'] == 'ACTUAL_SM89_R32_GPU_ACCUMULATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD'
        and scalar['full_operations_completed'] == 8 and scalar['references_computed'] == scalar['FP64_contractions'] == 0
        and scalar['flags_restored'] and scalar['owned_allocator_cleanup_pass']
        and scalar['final_allocator_bytes'] == 0 and not scalar['secondary_cleanup_errors']
        and not scalar.get('primary_error') and scalar['peak_allocator_bytes'] <= 3*2**30
        and not any(scalar['qualification'].values()), 'Actual SM89 complete diagnostic/cleanup and held qualification')
    base.scaffold.require([case['kind'] for case in scalar['cases']] == ['local', 'global'], 'Both actual SM89 retained cases')
    for case in scalar['cases']:
        base.scaffold.require([entry['accumulator_device'] for entry in case['variants']] == ['cpu', 'gpu'], 'Both actual R32 accumulator arms')
        for entry in case['variants']:
            scope = entry['strict_scope']
            inverse = scope['source_inverse']
            expected_candidate = plan['control_candidate_source'] if entry['accumulator_device'] == 'cpu' else plan['candidate_source']
            base.scaffold.require(entry['head_chunk'] == 32 and entry['original_forward_code_unchanged']
                and scope['completed'] and scope['rank'] == 3 and scope['class_backward_restored']
                and scope['flags_final'] == [False]*5 and scope['CUBLAS_WORKSPACE_CONFIG'] is None
                and not scope['secondary_errors'] and inverse['accumulator_device'] == entry['accumulator_device']
                and inverse['candidate_source_path'] == expected_candidate['path']
                and inverse['complete_accumulators_staged_to_CPU_before_original_final_casts'], 'Exact SM89 R32/flags/casts contract')
            base.scaffold.require(set(entry['metrics']) == {'Y','gQ','gK','gV'}, 'All actual SM89 operation outputs')
            for metric in entry['metrics'].values():
                base.scaffold.require(metric['repeat']['finite'] and metric['repeat']['passed']
                    and metric['CPU_accumulator_pair_diagnostic']['finite']
                    and metric['CPU_accumulator_pair_diagnostic']['passed'], 'Actual unchanged SM89 repeated and CPU-pair floating gates')
    return True


def admission(path, output, *, prepared_job=None):
    # Both inherited source/reference admission and the new actual prerequisite
    # gate execute before framework import; null/failing evidence never enables CUDA.
    plan = base.admission(path, output, prepared_job=prepared_job)
    SM89_gate(plan)
    return plan


base.scaffold.admission = admission
run = base.scaffold.run
queue_contract = base.queue_contract

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0,"SM89_actual_gate_required":true}')
    else:
        base.scaffold.require(args.plan and args.output, 'Root SM120 R32 GPU accumulation command')
        run(args.plan, args.output)
