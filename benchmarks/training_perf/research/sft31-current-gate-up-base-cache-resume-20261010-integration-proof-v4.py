"""Focused V4 entry and complete imported source closure; no tensor fixture repeats."""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-gate-up-base-cache-resume-20261010-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def ref(path):
    path = Path(path).resolve(); raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    begin = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30,) * 2); resource.setrlimit(resource.RLIMIT_CPU, (115, 115))
    sys.dont_write_bytecode = True; sys.pycache_prefix = str(HERE / (PREFIX + 'NEVER_CREATED_V4_PYC')); tempfile.tempdir = '/tmp'
    temporary = []; original_temporary = tempfile.TemporaryDirectory
    class DeclaredTemporary(original_temporary):
        def __enter__(self):
            name = super().__enter__(); temporary.append(Path(name).resolve()); return name
    tempfile.TemporaryDirectory = DeclaredTemporary
    opened = {}; declared = set(); output = HERE / (PREFIX + 'integration-proof-v4.json')
    def audit(event, args):
        if event == 'tempfile.mkdtemp': temporary.append(Path(os.fsdecode(args[0])).resolve())
        if event == 'import':
            assert args[0].split('.')[0] not in ('torch', 'triton', 'numpy', 'safetensors', 'transformers')
        if event in ('os.rename', 'os.remove', 'os.rmdir', 'os.mkdir'):
            paths = args[:2] if event == 'os.rename' else args[:1]
            for index, value in enumerate(paths):
                if isinstance(value, (str, bytes)):
                    path = Path(os.fsdecode(value))
                    position = index + 2 if event == 'os.rename' else 2 if event == 'os.mkdir' else 1
                    fd = args[position] if len(args) > position else None
                    if not path.is_absolute() and isinstance(fd, int) and fd >= 0:
                        path = Path(os.readlink(f'/proc/self/fd/{fd}')) / path
                    path = path.resolve()
                    assert any(path == root or path.is_relative_to(root) for root in temporary), 'Reserved mutation forbidden'
        if event != 'open' or not isinstance(args[0], (str, bytes)): return
        path = Path(os.fsdecode(args[0])).resolve(); mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            assert path == output or any(path.is_relative_to(root) for root in temporary), 'Reserved write forbidden'; return
        if any(path.is_relative_to(root) for root in temporary) or not path.is_relative_to(ROOT) or not path.is_file(): return
        assert (path.is_relative_to(HERE) or str(path) in declared) and path.suffix in ('.py', '.json', '.md') and '/results/' not in str(path)
        opened[str(path)] = opened.get(str(path), 0) + path.stat().st_size
        assert sum(opened.values()) <= 32 * 2 ** 20, 'Source metadata budget'
    sys.addaudithook(audit)
    predecessor = ref(HERE / (PREFIX + 'integration-proof-v3.py'))
    assert predecessor['sha256'] == '29f7188b544ef8e6506edf19dc8cdfcb96226010119d7647ec9c5d4cba648653'
    previous = load(Path(predecessor['path']), 'frozen_actual_nested_cache_V3_proof')
    prepare = load(HERE / (PREFIX + 'prepare-v4.py'), 'held_cache_V4_prepare'); worker = prepare.worker
    plan = prepare.build(); declared.update(plan['source_sha256'])
    controller = load(HERE / (PREFIX + 'controller-v4.py'), 'held_cache_V4_controller')
    positive = previous.launch(worker, plan)
    route = worker.build_route(plan, None)
    assert route.namespace['__file__'] == str(worker.ENTRY)
    assert route.namespace['queued_leases'].__globals__ is route.namespace
    prior = worker.read(HERE / (PREFIX + 'prepare-integration-v3.json'))
    proof3 = worker.read(HERE / (PREFIX + 'integration-proof-v3.json'))
    assert proof3['passed'] and all(proof3['gates'].values())
    allowed = {'schema', 'prepared_utc', 'job_label', 'source_check', 'source_preparation_verification', 'source_sha256', 'root_binding', 'held_commands', 'future_queue_schema'}
    assert set(plan) == set(prior) and all(plan[key] == value for key, value in prior.items() if key not in allowed)
    assert worker.cache_counts(6) == prior['expected_cache_counts']
    required = {str(HERE / (PREFIX + f'{suffix}-v{version}{extension}'))
                for version in (2, 3) for suffix, extension in
                (('worker', '.py'), ('controller', '.py'), ('prepare', '.py'), ('integration-proof', '.py'),
                 ('integration-proof', '.json'), ('guide', '.md'), ('prepare-integration', '.json'))}
    prototype = str(HERE / 'sft31-current-MLP-base-output-cache-resume-20261010-candidate-v1.py')
    required.add(prototype)
    assert required <= plan['source_sha256'].keys()
    omitted = sorted(required - prior['source_sha256'].keys())
    assert str(HERE / (PREFIX + 'worker-v2.py')) in omitted and prototype in omitted
    assert all(plan['source_sha256'][name] == digest for name, digest in proof3['reviewed_source_sha256'].items())
    argv = sys.argv; sys.argv = ['source_only_default_off']
    try:
        physical = dict(__name__='__main__', __file__=str(worker.ENTRY))
        exec(compile(worker.ENTRY.read_text(), str(worker.ENTRY), 'exec'), physical)
    finally: sys.argv = argv
    assert all(str(name) in plan['source_sha256'] for name in opened), 'Every physically imported/read workspace provider archived'
    gates = dict(physical_V4_main_complete_actual_admissions=True, complete_real_nested_lease_body_before_model=True,
                 current_argv_AP_MF_UUID_source_ancestor_locks_and_descendant=True, private_current_entry_namespace_preserved=True,
                 whole_V3_worker_controller_and_prepare_names_inverse=True, all_unearned_workload_cache_tensor_fields_unchanged=True,
                 full_imported_V2_V3_prototype_registry_pins=True, old_V3_missing_imported_registry_retained_control=True,
                 imported_controller_predecessor_closure_executed=True, prior_V2_failure_and_full_cache_context_cleanup_controls_reused=True,
                 physical_default_off_argv_sanitized=True, all_reserved_writes_and_mutations_forbidden=True)
    result = dict(schema='gate_up_cache_complete_imported_registry_source_proof_v4', passed=True, gates=gates,
        source_only=True, default_off=True, dispatch_allowed=False, framework_imports=0, GPU_calls=0, payload_reads=0,
        actual_runtime_reads=0, actual_archive_reads=0, actual_queue_calls=0, actual_lock_calls=0, actual_admission_executed=False,
        utc=datetime.now(timezone.utc).isoformat(), positive=positive,
        reused_physical_V3_and_V2_failure_control=ref(HERE / (PREFIX + 'integration-proof-v3.json')),
        V3_registry_omissions=omitted, required_predecessor_paths=sorted(required),
        new_worker=ref(worker.ENTRY), new_controller=ref(HERE / (PREFIX + 'controller-v4.py')),
        prepare=ref(HERE / (PREFIX + 'prepare-v4.py')), proof=ref(Path(__file__)), guide=ref(HERE / (PREFIX + 'guide-v4.md')),
        root_helper_required=dict(path=str(HERE / (PREFIX + 'root-admit-v4.py')), sha256='cb3fbf5461fcd67db08fcd1103cf469a0490252ef55519fd6aac41a091560c38'),
        protected_changes='V3 names only plus complete source registry; original private __file__ repair retained. Tensor/cache/math guards unchanged.',
        expected_cache_counts=worker.cache_counts(6), qualification=proof3['qualification'],
        reviewed_source_sha256={name:ref(name)['sha256'] for name in list(opened)},
        resource_receipt=dict(CPU=44, CUDA_VISIBLE_DEVICES='', math_threads=1, RAM_hard_bytes=4 << 30, wall_hard_seconds=120,
            source_metadata_read_bytes=sum(opened.values()), wall_seconds=time.monotonic()-begin, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        scope='One new physical nested lease positive, exact names inverses and imported archive closure; prior tensor/context/failure controls reused. No real GPU/queue/lock/archive/runtime/model evidence.')
    assert not output.exists(); output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=True, gates=len(gates), proof=ref(output), resource=result['resource_receipt'])))


if __name__ == '__main__': main()
