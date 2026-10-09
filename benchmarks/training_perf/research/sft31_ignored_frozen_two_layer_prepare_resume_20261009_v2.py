"""Source-only seal of current CUDA two-layer loader/owner gate; no dispatch."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time
import textwrap
from datetime import timedelta
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'sft31-ignored-frozen-two-layer-resume-20261009-'
START = time.monotonic()


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert resource.getrlimit(resource.RLIMIT_AS)[0] <= 128 * 2**20
worker_path = HERE / 'sft31_ignored_frozen_two_layer_worker_resume_20261009_v2.py'
spec = importlib.util.spec_from_file_location('held_current_GPU_gate', worker_path)
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
original = worker.ORIGINAL.read_text(); changed = worker.instrument(original)
ns = worker.namespace()
assert ns['TOLERANCE'] == {'output_relative_l2': .002, 'gradient_relative_l2': .005,
                         'cosine_min': .99998, 'max_error_over_reference_rms_max': .05}
assert ns['LAYERS'] == (4, 5)
assert ns['LENGTHS'] == ([1023, 1024, 1025, 1031, 2049, 2053], [1037, 1025, 1024, 2047, 2051, 1023])
assert ns['build_policy'].__globals__['_row_first_quantized'] is ns['_row_first_quantized']
assert ns['load_module'].__globals__['_current_native_source'] is worker._current_native_source
assert ns['rank_run'].__globals__['_loader_proof'] is worker._loader_proof
assert ns['PLAN'] == worker.AP and 'torch' not in __import__('sys').modules
old_nodes = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(original).body if isinstance(n, ast.FunctionDef)}
new_nodes = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(changed).body if isinstance(n, ast.FunctionDef)}
for name in ['tensor_summary', 'subset_owner', 'cpu_check']:
    assert old_nodes[name] == new_nodes[name], 'Original numerical contract or owner subset changed'
try: worker.instrument(original + '\n')
except ValueError: pass
else: raise AssertionError('Unpinned original harness admitted')
assert 'setrlimit' not in ns['rank_run'].__code__.co_names, 'GPU hardAS cap remained'
positive = HERE / (STEM + 'CPU-envelope-positive-v2'); positive.mkdir(exist_ok=False)
negative = HERE / (STEM + 'CPU-envelope-negative-v2'); negative.mkdir(exist_ok=False)
class FakeNCCL:
    def __init__(self, fails): self.fails = fails
    def init_process_group(self, backend, timeout, device_id):
        assert backend == 'nccl' and timeout == timedelta(seconds=120) and device_id == ('cuda', 0)
        if self.fails: raise ValueError('Retained fake NCCL exception; no backend call')
snippet = compile(textwrap.dedent(worker.NCCL_NEW), str(worker_path) + ':actual_startup_wrapper', 'exec')
for output, fails in [(positive, False), (negative, True)]:
    fixture = {'_startup_envelope': worker._startup_envelope, 'output': output, 'rank': 0,
        'dist': FakeNCCL(fails), 'timedelta': timedelta, 'torch': SimpleNamespace(device=lambda *x: x)}
    try: exec(snippet, fixture)
    except ValueError as error:
        assert fails and str(error).startswith('Retained fake NCCL exception')
    else: assert not fails, 'Original startup exception swallowed'
assert (positive / 'rank0.startup-post_nccl.json').exists()
assert not (negative / 'rank0.startup-post_nccl.json').exists()
assert read(negative / 'rank0.startup-nccl_error.json')['exception']['type'] == 'ValueError'
assert all(read(p)['RLIMIT_AS_bytes'] == list(resource.getrlimit(resource.RLIMIT_AS))
           for directory in [positive, negative] for p in directory.glob('*.json'))
from sft31_ignored_frozen_source_facade_resume_20261009_v2 import NATIVE, native_source
assert hashlib.sha256(native_source(NATIVE.read_text()).encode()).hexdigest() == '5ca27f3443d2b3f1f134488c173a64d349d36b504f75c39a97427ca5a480cec3'
old_plan_path = HERE / 'sft31-layer-owner-checkpoint-probe-v1-plan.json'
old_plan = read(old_plan_path)
old_gate_path = HERE / 'sft31-layer-owner-checkpoint-readout-v1.json'; old_gate = read(old_gate_path)
assert old_gate['numerical_qualification'] is False
gloo_job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_row_first_DT_identity_resume_20261009_v1'
assert read(gloo_job / 'receipt.json')['exit_code'] == 0
gloo_rows = [gloo_job / 'worker' / f'rank{i}.json' for i in range(6)]
for rank, path in enumerate(gloo_rows):
    j = read(path)
    assert j['rank'] == rank and j['status'] == 'CPU_GLOO_ROW_FIRST_DTENSOR_IDENTITY_PASS'
    assert j['Gloo_closed'] and j['actual_smallest_geometry']['local_bits_equal']
    assert j['actual_smallest_geometry']['full_reconstructed_bits_equal'] and j['original_seed7_A_sequence_unchanged']
proof_path = HERE / (STEM + 'source-proof-v2.json')
write(proof_path, {'status': 'SOURCE_INVERSE_HELPER_BINDING_ORIGINAL_NUMERICAL_GATE_PASS_RUNTIME_HELD',
    'source_delta': ['Native executed body=current source+exact original three owner selector seams',
        'Candidate only: original packed matrix decode/distribute replaced by earned exact row-first local helper',
        'All13 frozen CUDA local BF16 shard hashes/state and actual FSDP ownership recorded before VJP',
        'Original/candidate local shard hashes must match; managed dense roles13 versus0',
        'Restore original inherited GPU AS policy; tiny procVm/RLIMIT startup timestamps. Output1GiB and original18CPU/48GiB/5GiB Torch/8GiB NVML/280-300s retained'],
    'full_source_inverse': True, 'executed_namespace_helpers_resolved': True,
    'unchanged_function_AST': ['tensor_summary', 'subset_owner', 'cpu_check'],
    'source_change_rejected': True, 'original_tolerances': ns['TOLERANCE'],
    'GPU_AS_policy': 'Original inherited no hardASchange; RSS/GPU caps preserved',
    'executed_actual_startup_wrapper_fake_positive_exception_propagation_and_RLIMIT_capture': True,
    'CPU_fixture_scope': 'STDlib fake NCCL only; no Torch/CUDA/runtime allocation evidence claimed',
    'actual_old_original_numerical_gate': False,
    'Gloo_scope_reused': 'All8 N row patterns atK8 plus one real2048x5376 CPU parameter/full reconstruction; GPU coercion unqualified.',
    'no_GPU_or_framework_execution': True,
    'CPU': {'affinity': sorted(os.sched_getaffinity(0)), 'AS_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
        'RSS_HWM_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'seconds': time.monotonic() - START}})
paths = [worker_path, Path(__file__).resolve(), proof_path, worker.ORIGINAL, old_plan_path, old_gate_path,
    HERE / 'sft31_ignored_frozen_source_facade_resume_20261009_v2.py',
    HERE / 'sft31-ignored-frozen-source-bridge-resume-20261009-result-v2.json',
    HERE / 'sft31-ignored-frozen-source-bridge-resume-20261009-CPU-failure-v1.json',
    HERE / 'sft31_row_first_loader_facade_resume_20261009_v1.py',
    HERE / 'sft31-row-first-decode-resume-20261009-result-v1.json',
    HERE / 'sft31-row-first-DTensor-resume-20261009-admitted-plan-v1.json',
    gloo_job / 'job.json', gloo_job / 'receipt.json', *gloo_rows,
    ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py',
    HERE / 'sft31-ignored-frozen-two-layer-resume-20261009-failure-v1.json',
    HERE / 'sft31_ignored_frozen_two_layer_worker_resume_20261009_v1.py',
    HERE / 'sft31-ignored-frozen-two-layer-resume-20261009-preparation-v1.json',
    *[gloo_job.parent / 'sft31_ignored_frozen_two_layer_resume_20261009_v1' / n for n in ['job.json','launch.json','receipt.json','log.txt','worker/control/log.txt']],
    *positive.glob('*.json'), *negative.glob('*.json')]
sources = dict(old_plan['source_sha256'])
for p in paths: sources[str(p)] = sha(p)
# No checkpoint/model/trace tensor scan. Existing old source closure is text/metadata.
for path, digest in sources.items(): assert sha(path) == digest, 'Prior source/library bytes changed: ' + path
prep = {**old_plan, 'schema': 'held_current_two_layer_row_loader_and_BF16_owner_v1',
    'status': 'SOURCE_PREPARED_GPU_DEVICE_OWNERSHIP_AND_NUMERICS_UNQUALIFIED',
    'default_off': True, 'dispatch_allowed': False, 'source_sha256': sources,
    'source_bridge': {'path': str(HERE / 'sft31-ignored-frozen-source-bridge-resume-20261009-result-v2.json'),
        'sha256': sha(HERE / 'sft31-ignored-frozen-source-bridge-resume-20261009-result-v2.json')},
    'original_failed_gate': {'path': str(old_gate_path), 'sha256': sha(old_gate_path), 'qualified': False},
    'new_decision': 'Actual CUDA local upload/state and current two-layer ignored-frozen owner compatibility before fullmodel; unchanged original numerical gates.',
    'cost_basis_current': 'Original equivalent component executed66.756s. Retain280s controller/300s queue and18CPU/48GiB/8GiB increment caps for two fresh6-rank groups+two unequal cases each. New local BF16 hash D2H covers only2×2,025,848,832B acrosssix percomponent, temporary one local projection<=38,535,168B/rank, no extra fullGPUmodel/weight replica.',
    'additional_bounds': {'rank_AS_policy': 'Original inherited nohardASchange', 'retained_output_bytes': 2**30},
    'candidate_loading': 'Earned exact original CT cropped-row decode→BF16→DTensor.from_local onCUDA mesh; control original full decode/distribute.',
    'global_best_promotion': False, 'fullmodel_training_quality': 'UNMEASURED',
    'scope': old_plan['scope'] + ' Current native source bridge, exact candidate local-row loading/device/state proof. Full60 production factory/initial LoRA remains source-preserved only.'}
prep_path = HERE / (STEM + 'preparation-v2.json'); write(prep_path, prep)
mf = {'label': 'sft31_ignored_frozen_two_layer_resume_20261009_v2', 'kind': 'performance', 'gpus': list(range(6)),
    'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(worker_path), '--run', '--plan', str(worker.AP), '--output', '{output}'],
    'cpu_threads': 18, 'worker_threads': 3, 'max_ram_gib': 48,
    'max_gpu_memory_mib': {str(i): 8192 for i in range(6)}, 'timeout_seconds': 300,
    'default_off': True, 'dispatch_allowed': False, 'diagnostic_timing': True, 'training_quality': 'UNMEASURED',
    'decision': prep['new_decision'], 'hold_reason': 'Root admission and exclusive GPU0–5 after existing collector/comparison leases release.',
    'source_sha256': {**sources, str(prep_path): sha(prep_path)}}
mf_path = HERE / (STEM + 'manifest-v2.json'); write(mf_path, mf)
ready_path = HERE / (STEM + 'ready-v2.json')
write(ready_path, {'status': 'HELD_CURRENT_TWO_LAYER_CUDA_LOADER_OWNER_GATE_READY',
    'preparation': {'path': str(prep_path), 'sha256': sha(prep_path)},
    'manifest': {'path': str(mf_path), 'sha256': sha(mf_path)},
    'source_proof': {'path': str(proof_path), 'sha256': sha(proof_path)},
    'worker': {'path': str(worker_path), 'sha256': sha(worker_path)},
    'resources': prep['cost'], 'additional_bounds': prep['additional_bounds'],
    'source_count': len(sources), 'source_archive_bytes': sum(Path(p).stat().st_size for p in sources),
    'root_binding': 'Copy protected prep, flags admitted; add root_source_admission={path,sha256}. AP.source=prep.source+prepPIN+reviewPIN. MF.source=AP.source+APpin, flags admitted/holdNone.',
    'original_gate_unchanged_and_previous_failure_retained': True})
write(HERE / (STEM + 'CPU-preparation-receipt-v2.json'), {'exit_code': 0, 'affinity': sorted(os.sched_getaffinity(0)),
    'AS_bytes': resource.getrlimit(resource.RLIMIT_AS)[0], 'VmHWM_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    'wall_seconds': time.monotonic() - START, 'framework_GPU_calls': 0, 'ready_sha256': sha(ready_path)})
print(json.dumps({'ready': str(ready_path), 'sha256': sha(ready_path), 'source_count': len(sources),
                  'preparation_seconds': time.monotonic() - START}))
