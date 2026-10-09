"""CPU-only source proof and held packet for the next native hot7 screen."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU preparation110s')))
signal.alarm(110)
began = time.monotonic()
HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-native-packed-backward-resume-20261008-'
STEM = PREFIX + 'fullhot7-'
checks = []


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    assert Path(path).stat().st_size < 9 * 1024**2
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def check(value, message):
    if not value:
        raise ValueError(message)
    checks.append(message)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker_path, reader_path = (HERE / (STEM + k + '-v1.py') for k in ('worker', 'readout'))
worker = load('hot7_held_worker_proof', worker_path)
reader = load('hot7_held_reader_proof', reader_path)
entry, output = worker.prepared(), reader.prepared()
for name, function, routes in (
        ('worker', worker.ORIGINAL_MAIN, worker.MAIN_ROUTES),
        ('ownership', worker.ORIGINAL_QUEUED, worker.QUEUED_ROUTES),
        ('reader binding', reader.ORIGINAL_BINDING, reader.BINDING_ROUTES),
        ('reader main', reader.ORIGINAL_MAIN, reader.MAIN_ROUTES),
        ('manifest admission', reader.RAW_ACTUAL_JOB, reader.ACTUAL_JOB_ROUTES),
        ('original full-state readout', reader.RAW_PAIR, reader.PAIR_ROUTES)):
    original = inspect.getsource(function)
    changed = original
    for before, after, count in routes:
        check(changed.count(before) == count and after not in changed, 'Exact declared route: ' + name)
        changed = changed.replace(before, after)
    inverse = changed
    for before, after, _ in reversed(routes):
        inverse = inverse.replace(after, before)
    check(inverse == original and ast.dump(ast.parse(inverse)) == ast.dump(ast.parse(original)),
          'Original body recovered by exact inverse: ' + name)

old_path = HERE / 'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-preparation-v1.json'
old_cpu_path = HERE / 'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-readout-preparation-v1.json'
old, old_cpu = read(old_path), read(old_cpu_path)
gate_path = HERE / (PREFIX + 'operation-strict-readout-result-v2.json')
check(sha(gate_path) == '91bdd1d44f983d4240810a000e45797e3c62ca8f7055faacb9cdb8cc81861980',
      'Earned strict actual hot-cache operation gate pin')
gate = read(gate_path)
check(gate['status'] == 'HOT_NATIVE_CACHE_OPERATION_GATE_PASSED'
      and gate['next_all6_decision'] == 'HOT7_SCREEN_MERITED'
      and gate['semantic_gate']['all26_native_Y_prepared_witnesses_exact'] is True,
      'Actual hot operation earns unchanged-native bounded full-model screen')
proof_path = HERE / (PREFIX + 'CPU-proof-result-v1.json')
proof = read(proof_path)
check(sha(proof_path) == 'a7a13fac6738416fc2b6340e67743514889534283dbe7eed3a2fb90ecd11f0c8'
      and proof['status'] == 'PASS'
      and proof['prospective_full_geometry']['actual_preparation_misses'] == 452
      and proof['prospective_full_geometry']['maximum_extra_vs_current_layer_bytes'] == 1653571584,
      'Existing full-traversal ledger and failure-branch proof reused without repeating it')
v6_path = HERE / (PREFIX + 'actual-v6-readout-handoff-v1.json')
check(sha(v6_path) == '2926696c5fabb236dee090b16b0dce6a48a12b446a40d63c0c7b9aad7540e84b',
      'Actual original one-update timing, energy and all-rank headroom handoff pin')
v6_jobs = {arm: entry.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
           / ('sft31_packed_gpu_retention_' + arm + '_resume_20261008_v6') for arm in ('control', 'retain')}
v6_receipts = {arm: read(job / 'receipt.json') for arm, job in v6_jobs.items()}
check(all(r['exit_code'] == 0 and r['reason'] == 'completed' and not r['timed_out']
          and 0 < r['wall_seconds'] < 600 for r in v6_receipts.values()),
      'Original unprofiled control and selected retention completed below unchanged600s worker cost')
v6_ranks = [read(v6_jobs['retain'] / 'worker' / ('packed-retention-rank' + str(r) + '.json')) for r in range(6)]
extra = 1653571584
headroom = [r['allocator_cap_bytes'] - r['peak_reserved_bytes'] for r in v6_ranks]
check(min(headroom) > extra and all(r['stats']['actual_GPU_cache_misses'] == 952 for r in v6_ranks),
      'Measured all-rank reserved headroom exceeds planned hot7 extra; future actual caps still mandatory')
cost = {
    'schema': 'sft31_hot7_explicit_one_update_cost_decision_v1',
    'decision': 'One controlled unprofiled selected-one-layer/hot7 pair resolves actual all-rank peak memory, exact cache ledger, complete-update time and board energy before any longer qualification.',
    'maximum_jobs': 2, 'warmups_each': 1, 'measured_updates_each': 1,
    'worker_seconds_each': 600, 'queue_seconds_each': 630, 'pair_queue_wall_ceiling_seconds': 1260,
    'CPU_threads': 24, 'math_threads': 4, 'RAM_GiB': 208, 'GPUs': list(range(6)),
    'previous_actual_job_wall_seconds': {a: r['wall_seconds'] for a, r in v6_receipts.items()},
    'operation_lifecycle_seconds': gate['mean_lifecycle_seconds'],
    'operation_ratio': gate['candidate_control_ratio'],
    'measured_reserved_headroom_bytes_by_rank': headroom,
    'planned_extra_packed_bytes': extra,
    'expected_per_update_misses': {'selected_one_layer': 476, 'hot7': 452},
    'expected_per_update_logical_H2D_bytes': {'selected_one_layer': 32764870656, 'hot7': 31111299072},
    'original_six_update_qualification': {
        'required_horizon_remains_six': True,
        'authorized_by_this_screen': False,
        'extra_measured_updates': 5,
        'selected_retention_measured_update_seconds': 38.235145509,
        'added_update_wall_estimate_seconds': 5 * 38.235145509,
        'retained_whole_job_plus_five_updates_estimate_seconds': v6_receipts['retain']['wall_seconds'] + 5 * 38.235145509,
        'reason': 'Estimated longer whole job exceeds600s; do not silently increase repetitions or lifetime. Decide a separate finite cost after this screen and accumulated quality evidence.'},
    'cheaper_evidence_insufficient': 'Actual two-layer byte/ledger gate establishes unchanged native operations but cannot measure full FSDP coexistence, six-card headroom or whole-update speed/energy.',
    'on_failure': 'Preserve first failure and stop. No automatic cap raise, objective change or quality waiver.',
    'arithmetic_reference_policy': 'Reuse actual same native BF16 VJP and higher-precision operation references; no arithmetic changed.',
    'qualification': 'Provisional performance only; exact hashes remain diagnostics; no training-quality or hardware-ceiling promotion.',
    'source_sha256': {str(gate_path): sha(gate_path), str(v6_path): sha(v6_path),
                      **{str(job / 'receipt.json'): sha(job / 'receipt.json') for job in v6_jobs.values()},
                      **{str(v6_jobs['retain'] / 'worker' / ('packed-retention-rank' + str(r) + '.json')):
                         sha(v6_jobs['retain'] / 'worker' / ('packed-retention-rank' + str(r) + '.json')) for r in range(6)}}}
cost_path = HERE / (STEM + 'cost-decision-v1.json')
write(cost_path, cost)

prep = copy.deepcopy(old)
prep.update(schema='sft31_selected_native_hot7_unprofiled_pair_preparation_v1',
            scope='Unchanged selected native kernels and original factory; selected one-layer control versus immutable hot layers53..59; full warmup and one unprofiled update.',
            decision=cost['decision'],
            operation_gate={'path': str(gate_path), 'sha256': sha(gate_path)},
            hot_cache={'layers': list(range(53, 60)), 'first_layer': 0, 'last_layer': 59,
                       'held_byte_cap': 1960132608, 'extra_vs_current_layer_byte_cap': extra,
                       'current_layer_byte_cap': 306561024},
            manifest_admission={'template_default_off': True, 'actual_default_off': False,
                                'template_dispatch_allowed': True, 'actual_dispatch_allowed': True,
                                'other_non_source_fields_unchanged': True},
            hot7_cost_decision={'path': str(cost_path), 'sha256': sha(cost_path), 'decision': cost})
prep['qualification_gates']['operation'] = 'Actual strict hot2 all26 Y/packed witness, ABBA, immutable ledger/caps/cleanup gate; original BF16 native VJP/higher-precision references reused.'
prep['qualification_gates']['complete_update'] = 'All6 actual archives/ancestral leases/220 gradients/880 states; original current-layer bound306561024; exact hot7 full traversal/452misses/24crosshits per update; unchanged all-rank caps and complete update clear.'
prep['qualification_gates']['performance'] = 'Exclusive unprofiled selected-one-layer/hot7 warmup plus one complete measured update with full gradients/Adam state, actual time and board energy. Provisional only.'
prep['limitations'].append('Hot2 lifecycle31.259% improvement is operation-only; hot7 avoids5.0468% logical packed H2D per update. Neither proves an equivalent full-update improvement or PCIe wire limit.')
prep['queue_templates'] = {}
for arm in ('control', 'retain'):
    template = copy.deepcopy(old['queue_templates']['sft31_packed_gpu_retention_' + arm + '_resume_20261008_v6'])
    label = 'sft31_native_packed_backward_hot7_' + arm + '_resume_20261008_v1'
    template.update(label=label, decision=cost['decision'])
    template['command'] = [str(entry.ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
                           str(worker_path), '--run', '--plan', str(entry.ADMITTED), '--mode', arm, '--output', '{output}']
    prep['queue_templates'][label] = template
check(prep['worker_arguments'] == old['worker_arguments'] and prep['budget'] == old['budget']
      and prep['protected_contract'] == old['protected_contract'] and prep['checkpoint_identity'] == old['checkpoint_identity']
      and prep['GPU_UUIDs'] == old['GPU_UUIDs'] and prep['fixture_sha256'] == old['fixture_sha256'],
      'Exact selected inputs/objective/original one-update argv/native dtype/FSDP/208GiB/CPU24/math4/GPU caps')
worker.require_hot_operation(prep)
check(prep['default_off'] is True and prep['dispatch_allowed'] is False, 'Fullhot7 packet held/default off')
for mode in ('control', 'retain'):
    label = 'sft31_native_packed_backward_hot7_' + mode + '_resume_20261008_v1'
    check(output.expected_binding(mode) == {'preparation': str(entry.PREP), 'admitted_plan': str(entry.ADMITTED),
          'manifest': str(HERE / (STEM + mode + '-manifest-v1.json')),
          'job': str(entry.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label)},
          'Exact held worker/strict readout future binding: ' + mode)
for module in (entry, output):
    previous = sys.argv
    try:
        sys.argv = ['default-off']
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            module.main()
        check(json.loads(stream.getvalue()) == {'status': 'DEFAULT_OFF', 'GPU_calls': 0},
              'Actual held default-off parser: ' + module.__name__)
    finally:
        sys.argv = previous
check(not any(n.startswith(('torch', 'numpy', 'triton', 'transformers')) for n in sys.modules),
      'No numerical framework/model/GPU imports')
sources = {**old['source_sha256'], **gate['source_sha256'], **proof['source_sha256'], **cost['source_sha256']}
sources.update({str(p): sha(p) for p in (Path(__file__).resolve(), worker_path, reader_path,
               old_path, old_cpu_path, gate_path, proof_path, v6_path, cost_path)})
check(all(sha(p) == digest for p, digest in sources.items()), 'Every prior and new actual gate/source/fixture pin current')
check(all(sources.get(p) == d for p, d in old['source_sha256'].items()), 'All162 prior selected source pins retained')
rss = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024
check(rss <= 300 * 1024**2, 'Actual bounded CPU source-proof memory')
proof_result_path = HERE / (STEM + 'CPU-proof-result-v1.json')
write(proof_result_path, {'schema': 'sft31_hot7_source_inverse_and_cost_CPU_proof_v1', 'status': 'PASS',
      'checks': checks, 'source_sha256': sources,
      'resources': {'CPU': 47, 'threads': 1, 'AS_cap_bytes': 1024**3, 'actual_VmHWM_bytes': rss,
                    'seconds': time.monotonic() - began, 'framework_imports': 0, 'GPU_calls': 0},
      'scope': 'New facade integration, exact source/inverse/held metadata/cost/earned gate proof only; existing cache ledger and arithmetic proofs reused. No actual full-model qualification.',
      'automatic_promotion': False})
prep['source_sha256'] = {**sources, str(proof_result_path): sha(proof_result_path)}
write(entry.PREP, prep)
for arm in ('control', 'retain'):
    label = 'sft31_native_packed_backward_hot7_' + arm + '_resume_20261008_v1'
    write(HERE / (STEM + arm + '-manifest-preparation-v1.json'),
          {'schema': 'root_fill_held_native_hot7_manifest_v1', 'default_off': True, 'dispatch_allowed': False,
           'GPU_preparation': {'path': str(entry.PREP), 'sha256': sha(entry.PREP)},
           'prospective_manifest': prep['queue_templates'][label],
           'root_mutations_allowed': {'default_off': {'from': True, 'to': False},
               'source_sha256': 'Exact GPU admitted-plan source closure plus original fixtures and the admitted plan itself'},
           'protected_non_source_fields': 'Every other prospective manifest field unchanged',
           'no_automatic_dispatch': True})
cpu = copy.deepcopy(old_cpu)
cpu.update(schema='sft31_native_hot7_strict_CPU_readout_preparation_v1',
           expected_result=str(HERE / (STEM + 'readout-result-v1.json')),
           decision='Only actual CLOSED0 pair: unchanged source/archive/ownership/full220-gradient/880-state/cap gates and fullhot7 immutable ledger; hashes diagnostic, no promotion.')
cpu['command'] = [x.replace(str(HERE / 'sft31_packed_gpu_retention_unprofiled_pair_resume_20261008_readout_v1.py'), str(reader_path))
                  .replace('sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-readout-', STEM + 'readout-') for x in old_cpu['command']]
cpu['source_sha256'] = {**old_cpu['source_sha256'], **prep['source_sha256'], str(entry.PREP): sha(entry.PREP)}
write(HERE / (STEM + 'readout-preparation-v1.json'), cpu)
paths = [entry.PREP, HERE / (STEM + 'readout-preparation-v1.json'), proof_result_path, cost_path, worker_path, reader_path,
         *[HERE / (STEM + a + '-manifest-preparation-v1.json') for a in ('control', 'retain')]]
freeze = HERE / (STEM + 'source-freeze-v1.json')
write(freeze, {'schema': 'held_native_hot7_source_freeze_v1', 'status': 'HELD',
              'source_sha256': {str(p): sha(p) for p in paths},
              'GPU_preparation_sources': len(prep['source_sha256']), 'CPU_preparation_sources': len(cpu['source_sha256']),
              'no_GPU_calls_or_dispatch': True, 'automatic_promotion': False})
print(json.dumps({'status': 'HELD', 'GPU_preparation': str(entry.PREP), 'GPU_preparation_sha256': sha(entry.PREP),
                  'CPU_preparation': str(HERE / (STEM + 'readout-preparation-v1.json')),
                  'CPU_preparation_sha256': sha(HERE / (STEM + 'readout-preparation-v1.json')),
                  'proof': str(proof_result_path), 'proof_sha256': sha(proof_result_path),
                  'freeze': str(freeze), 'freeze_sha256': sha(freeze), 'sources': len(prep['source_sha256']),
                  'resources': {'actual_VmHWM_bytes': rss, 'seconds': time.monotonic() - began}}))
