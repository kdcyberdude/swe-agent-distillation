"""Append-only source proof for the root-approved virtual-address-only rerun."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
assert os.sched_getaffinity(0) == {46} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU source proof110s')))
signal.alarm(110)
began = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-native-packed-backward-resume-20261008-host-layout-'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    assert Path(path).stat().st_size < 8 * 1024**2
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


old_prep_path = HERE / (PREFIX + 'screen-preparation-v1.json')
old_ap_path = HERE / (PREFIX + 'screen-admitted-plan-v1.json')
old_mf_path = HERE / (PREFIX + 'screen-manifest-v1.json')
old_worker = HERE / (PREFIX + 'worker-v1.py')
worker_path = HERE / (PREFIX + 'worker-v2.py')
old, ap, mf = read(old_prep_path), read(old_ap_path), read(old_mf_path)
job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / mf['label']
receipt, failed = read(job / 'receipt.json'), read(job / 'worker/result.json')
assert receipt['exit_code'] == 1 and receipt['reason'] == 'completed' and not receipt['timed_out']
assert failed['status'] == 'FAILED' and failed['failure'] == 'MemoryError: Cannot allocate memory (os error 12)'
assert failed['plan_sha256'] == sha(old_ap_path)
assert failed['resources']['AS_bytes'] == 16 * 1024**3 and failed['resources']['actual_VmHWM_bytes'] < 8 * 1024**3
data_before = Path(old['derived_directory'])
assert data_before.is_dir() and not list(data_before.iterdir())
native = Path(old['native_source'])
native_text = native.read_text()
assert "with safe_open(spec['path'], framework='pt', device='cpu') as reader:" in native_text
stub = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/safetensors/__init__.pyi'
torch_loader = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/safetensors/torch.py'
stub_text = stub.read_text()
assert 'backend: str = "mmap"' in stub_text and 'memory-maps the file' in stub_text
span = old['checkpoint_identity']['stat'][2]
assert span == 23265352448 and span > old['budget']['AS_bytes']
evidence_paths = [old_prep_path, old_ap_path, old_mf_path, old_worker, native, stub, torch_loader,
                  job / 'receipt.json', job / 'worker/result.json', job / 'log.txt',
                  job / 'worker/pre-framework-startup.json', job / 'launch.json', job / 'job.json']
evidence = {str(p): sha(p) for p in evidence_paths}
audit_path = HERE / (PREFIX + 'screen-AS-failure-audit-result-v1.json')
write(audit_path, {
    'schema': 'actual_native_CPU_layout_virtual_address_failure_audit_v1', 'status': 'ROOT_APPROVED_AS_ONLY_RERUN_PREPARED',
    'actual_failed_job': str(job), 'actual_receipt': receipt,
    'actual_failure': failed['failure'], 'actual_peak_RSS_bytes': failed['resources']['actual_VmHWM_bytes'],
    'native_first_data_access': 'Original _cpu_input_layout opens the original checkpoint with safe_open and its default mmap backend before cat/transpose.',
    'installed_backend_evidence': {'path': str(stub), 'sha256': evidence[str(stub)],
                                   'scope': 'Installed generated safe_open signature/docstring: default mmap maps the file.'},
    'checkpoint_mapping_span_bytes': span, 'old_RLIMIT_AS_bytes': old['budget']['AS_bytes'],
    'necessary_cause': 'One checkpoint mapping alone exceeds the entire16GiB virtual-address allowance. This is a necessary source-supported obstruction independent of physical RSS; the actual data directory is empty and no completed layout witness exists.',
    'limits': 'No retained stack/VmSize sample identifies a later allocation or establishes exact peak virtual memory.40GiB permits this single mapping plus runtime headroom, but its sufficiency remains an actual bounded screen gate.',
    'cost_decision': {'AS_before_bytes': 16 * 1024**3, 'AS_after_bytes': 40 * 1024**3,
        'root_explicit_virtual_allowance': True, 'RSS_cap_bytes_unchanged': 8 * 1024**3,
        'CPU_threads_unchanged': 4, 'math_threads_unchanged': 4, 'worker_seconds_unchanged': 270,
        'queue_seconds_unchanged': 300, 'disk_bytes_unchanged': 1024**3, 'GPUs_unchanged': [],
        'namespace': 'New v2 worker/preparation/admission/job/data paths preserve failed v1 intact.',
        'on_failure': 'Preserve and stop; no further automatic allowance, lifetime, gate or workload change.'},
    'no_complete_layout_or_arithmetic_qualification': True, 'source_sha256': evidence})

original = old_worker.read_text()
changed = original
routes = (("phase + '-preparation-v1.json'", "phase + '-preparation-v2.json'"),
          ("phase + '-admitted-plan-v1.json'", "phase + '-admitted-plan-v2.json'"))
for before, after in routes:
    assert changed.count(before) == 1 and after not in changed
    changed = changed.replace(before, after)
inverse = changed
for before, after in reversed(routes):
    inverse = inverse.replace(after, before)
assert inverse == original and ast.dump(ast.parse(inverse)) == ast.dump(ast.parse(original))
with worker_path.open('x') as stream:
    stream.write(changed)
spec = importlib.util.spec_from_file_location('native_layout_default_off_rerun', worker_path)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
capture = io.StringIO()
with contextlib.redirect_stdout(capture):
    worker.main()
assert json.loads(capture.getvalue()) == {'status': 'DEFAULT_OFF', 'GPU_calls': 0, 'framework_imports': 0}
assert not any(name.startswith(('torch', 'numpy', 'triton', 'safetensors')) for name in sys.modules)

prep = copy.deepcopy(old)
prep['schema'] = 'held_native_original_CPU_layout_screen_preparation_v2'
prep['budget']['AS_bytes'] = 40 * 1024**3
prep['external_monitor_required'] = old['external_monitor_required'].replace('AS16GiB', 'AS40GiB')
prep['virtual_address_cost_decision'] = {'path': str(audit_path), 'sha256': sha(audit_path)}
label = 'sft31_native_CPU_layout_mapping_screen_resume_20261008_v2'
result_path = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label / 'worker/result.json'
prep['expected_result'] = prep['expected_subset_result'] = str(result_path)
prep['derived_directory'] = str(data_before.with_name(data_before.name[:-1] + '2'))
assert not Path(prep['derived_directory']).exists()
prep['queue_template']['label'] = label
prep['queue_template']['command'] = [x.replace(str(old_worker), str(worker_path)).replace('screen-admitted-plan-v1.json', 'screen-admitted-plan-v2.json')
                                      for x in old['queue_template']['command']]
prep['source_sha256'] = {**ap['source_sha256'], **evidence,
                         str(worker_path): sha(worker_path), str(audit_path): sha(audit_path),
                         str(Path(__file__).resolve()): sha(__file__)}
allowed = {'schema', 'budget', 'external_monitor_required', 'expected_result', 'expected_subset_result',
           'derived_directory', 'queue_template', 'source_sha256', 'virtual_address_cost_decision'}
assert {k: v for k, v in prep.items() if k not in allowed} == {k: v for k, v in old.items() if k not in allowed}
assert {k: v for k, v in prep['budget'].items() if k != 'AS_bytes'} == {k: v for k, v in old['budget'].items() if k != 'AS_bytes'}
assert {k: v for k, v in prep['queue_template'].items() if k not in ('label', 'command')} == {
    k: v for k, v in old['queue_template'].items() if k not in ('label', 'command')}
assert all(sha(p) == d for p, d in prep['source_sha256'].items())
assert all(prep['source_sha256'].get(p) == d for p, d in ap['source_sha256'].items())
rss = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024
assert rss <= 128 * 1024**2
proof_path = HERE / (PREFIX + 'screen-source-proof-result-v2.json')
write(proof_path, {'status': 'PASS', 'schema': 'native_CPU_layout_AS_only_namespace_inverse_source_proof_v2',
    'checks': ['Actual failed v1 and its empty derived directory retained', 'Original native default-mmap span exceeds16GiB',
               'Worker exact inverse/AST differs only in prep/admission v2 namespace', 'Actual default-off imports no framework',
               'Only AS16to40GiB plus namespaced paths/cost metadata change', '8GiB RSS/CPU4/math4/270-300/disk1GiB/GPU[] unchanged',
               'All actual original source/admission/data-policy/failure pins retained and current', 'Exact data/layout/lifetime/ABBA and full-build gates unchanged'],
    'source_sha256': prep['source_sha256'], 'resources': {'CPU': 46, 'threads': 1, 'AS_bytes': 1024**3,
        'actual_VmHWM_bytes': rss, 'seconds': time.monotonic() - began, 'framework_imports': 0, 'GPU_calls': 0},
    'actual_mapping_or_quality_qualification': False})
prep['source_sha256'][str(proof_path)] = sha(proof_path)
prep_path = HERE / (PREFIX + 'screen-preparation-v2.json')
write(prep_path, prep)
mp = HERE / (PREFIX + 'screen-manifest-preparation-v2.json')
write(mp, {'schema': 'held_CPU_native_layout_manifest_v2', 'default_off': True, 'dispatch_allowed': False,
    'preparation': {'path': str(prep_path), 'sha256': sha(prep_path)}, 'prospective_manifest': prep['queue_template'],
    'manifest_admission': prep['manifest_admission']})
freeze = HERE / (PREFIX + 'screen-source-freeze-v2.json')
write(freeze, {'status': 'HELD', 'source_sha256': {str(p): sha(p) for p in
    (worker_path, prep_path, mp, proof_path, audit_path, Path(__file__).resolve())},
    'root_dispatch_only': True, 'no_heavy_build_or_framework_GPU_calls': True})
print(json.dumps({'status': 'HELD', 'preparation': str(prep_path), 'preparation_sha256': sha(prep_path),
    'worker_sha256': sha(worker_path), 'manifest_preparation_sha256': sha(mp), 'proof_sha256': sha(proof_path),
    'failure_audit_sha256': sha(audit_path), 'freeze_sha256': sha(freeze), 'sources': len(prep['source_sha256']),
    'resources': {'actual_VmHWM_bytes': rss, 'seconds': time.monotonic() - began}}))
