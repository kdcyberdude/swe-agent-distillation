"""Source-only diagnostic gate controls; all reserved actual writes are forbidden."""
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
import types

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-combined-route-profile-resume-20261010-'
SOURCE = H / (PREFIX + 'diagnostic-runtime-support-v1.py')
PROOF = H / (PREFIX + 'diagnostic-runtime-support-proof-v1.json')
PREPARATION = H / (PREFIX + 'diagnostic-runtime-support-preparation-v1.json')


def reference(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def reject(callback):
    try: callback()
    except (ValueError, KeyError, AssertionError): return
    raise AssertionError('Invalid diagnostic record accepted')


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (115, 115))
    sys.dont_write_bytecode = True; sys.pycache_prefix = str(H / (PREFIX + 'NEVER_CREATED_SUPPORT_PROOF_PYC'))
    began = time.monotonic(); opened = []; allowed = {PROOF, PREPARATION}; forbidden_writes = []
    def audit(event, args):
        if event in ('os.rename', 'os.remove', 'os.mkdir', 'os.rmdir'):
            forbidden_writes.append((event, str(args[0]))); raise AssertionError('No proof mutation outside declared own receipts')
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)): return
        path = Path(os.fsdecode(args[0])).resolve(); mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(char in mode for char in 'wax+')) or (isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        if writing:
            if path not in allowed:
                forbidden_writes.append((event, str(path))); raise AssertionError('Reserved actual output write forbidden')
            return
        assert '/gpu_queue/jobs/' not in str(path) and '/source_archive/' not in str(path)
        assert path.suffix not in ('.safetensors', '.pt', '.pth', '.npy', '.npz') and not path.name.endswith('.trace.json')
        if path.is_file() and (path.is_relative_to(H) or path.is_relative_to(H.parents[2])):
            size = path.stat().st_size; assert size <= 16 << 20
            opened.append(dict(path=str(path), bytes=size)); assert sum(row['bytes'] for row in opened) <= 32 << 20
    sys.addaudithook(audit)
    spec = importlib.util.spec_from_file_location('source_only_combined_profile_support', SOURCE)
    support = importlib.util.module_from_spec(spec); spec.loader.exec_module(support)
    reader, runtime, helpers, source_close, controller, worker = support.load()
    assert not hasattr(reader, 'main') and not hasattr(helpers, 'finite_pass')
    assert reader.COST == support.COST and reader.SOURCE == support.SOURCE and reader.OUTPUT == support.RUNTIME
    assert "==2*expected['gathers']" in reader._profile_runtime_source
    assert "==2*expected['gathers']+N+1" not in reader._profile_runtime_source
    gates = {'canonical_forward_original6_composition_and_zero_payload_interface': True}
    meta = runtime.Metadata(); support.prepared_workload(meta, reader)
    gates['exact_three_earned_fields_all_unearned_protected_fields'] = True
    AP = meta.pinned(support.ADMITTED_REFS['GPU_AP']); MF = meta.pinned(support.ADMITTED_REFS['GPU_MF'])
    reviewed = meta.pinned(support.ADMITTED_REFS['source_review'])
    review = dict(**support.ADMITTED_REFS, source_review_passed=True, root_authorized_after_C0=True,
        leases_released=True, cost=support.COST, job_label=reader.JOB_LABEL, reader=reference(SOURCE),
        lease_provider=support.LEASE, state_descriptor_provider=support.STATE)
    support.review_gate(review, reader, meta)
    support.source_admission_gate(meta, AP, MF, reviewed, review)
    assert len(AP['source_sha256']) == 624
    independent = meta.pinned(reviewed['independent_review'])
    profile_worker = reader.profile_worker
    mandatory = [profile_worker.ENTRY, H / (PREFIX + 'controller-v3.py'), profile_worker.INSTALLER,
        profile_worker.CENTERED, H / (profile_worker.GF + 'candidate-v1.py'), profile_worker.BINDING, profile_worker.OWNER,
        H / (profile_worker.TP + 'worker-v3.py'), H / (profile_worker.TP + 'installer-v1.py'), H / (profile_worker.TP + 'candidate-v1.py')]
    assert len(mandatory) == 10 and all(str(path) in independent['reviewed_source_sha256'] for path in mandatory)
    for path in mandatory:
        bad = deepcopy(reviewed); del bad['reviewed_source_sha256'][str(path)]
        reject(lambda bad=bad: support.source_admission_gate(meta, AP, MF, bad, review))
    gates['all_ten_published_actual_provider_map_and_omission_controls'] = True
    class NoRead:
        def __init__(self): self.calls = 0
        def pinned(self, *_): self.calls += 1; raise AssertionError('Provider read before complete keys')
    for key in ('GPU_AP', 'GPU_MF', 'GPU_source_admission', 'source_review_passed', 'root_authorized_after_C0',
        'leases_released', 'cost', 'job_label', 'reader', 'lease_provider', 'state_descriptor_provider'):
        bad = dict(review); del bad[key]; blank = NoRead()
        reject(lambda bad=bad, blank=blank: support.review_gate(bad, reader, blank)); assert blank.calls == 0
    for key in ('root_authorized_after_C0', 'leases_released', 'source_review_passed'):
        bad = dict(review); bad[key] = False; reject(lambda bad=bad: support.review_gate(bad, reader, meta))
    gates['complete_eleven_keys_and_actual_C0_lease_root_permit_before_phases'] = True
    # Actual compiled training source retains result.profiled_repetition=None while its row marker is explicit Adam1.
    route = profile_worker.build_route(AP, Path('/tmp/combined-profile-support-never-created'))
    tensor = route.namespace['training_source'](Path(AP['selected_worker_snapshot']).read_text(), 'candidate')
    assert hashlib.sha256(tensor.encode()).hexdigest() == support.TENSOR_SHA
    assert '"profiled_repetition": args.profile_repetition if args.profile else None' in tensor
    assert 'profiled = repetition == 1 and rank in range(6)' in tensor
    assert profile_worker.ProfileRuntime.complete.__closure__ == profile_worker._ready.tp.Runtime.complete.__closure__
    gates['actual_tensor_Adam1_marker_and_original_Runtime_class_closure'] = True
    synthetic = dict(measured_loop=dict(updates=6, profiling_diagnostic=True, comparable_with_unprofiled=False), per_rank=[])
    for rank in range(6):
        batch = AP['original_corpus']['batches'][0]['per_rank'][rank]
        synthetic['per_rank'].append(dict(rank=rank, rows=[dict(profiled=value, input_tokens=batch['input_tokens'],
            target_tokens=batch['target_tokens']) for value in support.MASK], sustained=dict(profiling_diagnostic=True)))
    support.profile_rows_gate(AP, synthetic)
    for rank, rep in ((0, 0), (0, 1), (5, 6)):
        bad = deepcopy(synthetic); bad['per_rank'][rank]['rows'][rep]['profiled'] = not support.MASK[rep]
        reject(lambda bad=bad: support.profile_rows_gate(AP, bad))
    for key in ('input_tokens', 'target_tokens'):
        bad = deepcopy(synthetic); bad['per_rank'][0]['rows'][1][key] += 1
        reject(lambda bad=bad: support.profile_rows_gate(AP, bad))
    bad = deepcopy(synthetic); bad['measured_loop']['comparable_with_unprofiled'] = True
    reject(lambda: support.profile_rows_gate(AP, bad))
    gates['all_six_actual_original_input_rows_profile_mask_and_diagnostic_only'] = True
    # Minimal metadata fixture exercises the new join. Full880 state descriptors remain checked by inherited runtime.close.
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    fixtures = []
    for rank in range(6):
        uuid = AP['GPU_UUIDs'][rank]
        device = dict(rank=rank, name='synthetic card', UUID=uuid, total_memory_bytes=24 << 30,
            torch_version='synthetic-source-only', CUDA_build_version='synthetic-source-only')
        ledger = dict(schema='fresh_combined_profile_rank_v2', rank=rank, GPU_UUID=uuid, boot_id=boot,
            device=device, completed=True, methods_restored=True, failures=[], diagnostic_only=True,
            comparable_with_unprofiled=False, trace_bytes=100, trace_sha256='a'*64, raw_PG_identity=1234,
            default_FSDP_PG_identity='synthetic default mesh', host_clocks_before=dict(monotonic_ns=1, realtime_ns=2),
            host_clocks_after=dict(monotonic_ns=3, realtime_ns=4),
            calls=[dict(label=f'combined/rank{rank}/Adam1/native_frozen_forward/0',
                source=dict(path=str(profile_worker.ENTRY), line=1, code_sha256='b'*64), properties={}, inputs=[])])
        calibration = dict(passed=True, rank=rank, trace_bytes=80,
            scope='Tiny fixture outside warm/reset and productive accounting; correlation support only, no performance/quality qualification')
        descriptor = dict(rank=rank, world_size=6, tensors={'parameter_0': dict(mesh_coordinate=[rank])})
        packed = dict(actual_UUID=uuid, allocator_cap_bytes=8 << 30)
        args = [rank, AP, ledger, calibration, descriptor, packed, 100, 80, AP['source_sha256']]
        row = support.ledger_gate(*args); assert row['input_shape'] == [1, AP['original_corpus']['batches'][0]['per_rank'][rank]['input_tokens']]
        fixtures.append(args)
    for index, key, value in ((2, 'methods_restored', False), (2, 'failures', ['failure']), (2, 'GPU_UUID', 'foreign'),
        (2, 'trace_bytes', 101), (3, 'passed', False), (3, 'trace_bytes', 256*1024+1), (4, 'rank', 5)):
        args = deepcopy(fixtures[0]); args[index][key] = value; reject(lambda args=args: support.ledger_gate(*args))
    args = deepcopy(fixtures[0]); args[2]['device']['UUID'] = AP['GPU_UUIDs'][1]
    reject(lambda: support.ledger_gate(*args))
    args = deepcopy(fixtures[0]); args[4]['tensors']['parameter_0']['mesh_coordinate'] = [1]
    reject(lambda: support.ledger_gate(*args))
    args = deepcopy(fixtures[0]); args[2]['calls'][0]['label'] = 'combined/rank0/Adam2/native/0'
    reject(lambda: support.ledger_gate(*args))
    gates['all_six_device_descriptor_UUID_card_shape_cleanup_and_calibration_negatives'] = True
    # Execute the composed full close admission prefix; failed C0 cannot call source/archive/runtime collaborators.
    node = next(node for node in ast.parse(reader._composed_source).body if isinstance(node, ast.FunctionDef) and node.name == 'close')
    namespace = {**vars(reader)}; exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual_composed_close_failed_C0>', 'exec'), namespace)
    class SyntheticC0:
        def __init__(self): self.pins = meta.pins
        def pinned(self, ref): return meta.pinned(ref)
        def read(self, path, expected=None):
            if Path(path) == reader.JOB / 'receipt.json': return dict(exit_code=1, reason='failed', timed_out=False, resource_violation=None)
            return meta.read(path, expected)
    phases = []
    reject(lambda: namespace['close'](runtime, helpers, lambda *_: phases.append('archive'), controller, worker, SyntheticC0(), review))
    assert phases == []; gates['failed_C0_rejected_before_any_source_archive_or_runtime_phase'] = True
    # Actual physical entry with an explicit sanitized argv; no --run inherited from proof invocation.
    previous = sys.argv
    try:
        sys.argv = [str(SOURCE)]
        physical = dict(__name__='__main__', __file__=str(SOURCE))
        exec(compile(SOURCE.read_text(), str(SOURCE), 'exec'), physical)
        sys.argv = [str(SOURCE), '--run', '--root-review', str(support.ROOT_REVIEW)]
        reject(lambda: physical['main']())
    finally: sys.argv = previous
    assert forbidden_writes == []
    gates['physical_default_off_sanitized_argv_and_CPU44_first_guard_zero_reserved_writes'] = True
    assert not any(name in sys.modules for name in ('torch', 'triton', 'numpy', 'safetensors', 'transformers'))
    references = dict(reader=reference(SOURCE), proof_source=reference(Path(__file__)),
        guide=reference(H / (PREFIX + 'diagnostic-runtime-support-guide-v1.md')))
    receipt = dict(schema='combined_profile_diagnostic_runtime_support_source_proof_v1', passed=all(gates.values()),
        source_only=True, default_off=True, dispatch_allowed=False, actual_invocations=0, gates=gates,
        references=references, admitted_refs=support.ADMITTED_REFS, future_cost=support.COST,
        source_provider_bytes=reader._provider_bytes, prepared_metadata_bytes=meta.bytes,
        proof_open_logical_bytes=sum(row['bytes'] for row in opened), wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, CPU_affinity=[44],
        actual_job_runtime_archive_reads=0, raw_trace_bytes_read=0, finite_payload_bytes_read=0, framework_imports=0,
        GPU_calls=0, reserved_actual_output_writes=0, qualification_promoted=False,
        actual_GPU_V3_status='Failed sparse calibration before warmup/training; no actual success support is eligible',
        holds=['independent source review', 'root actual cost/permit', 'successful exact C0 and released leases',
            'actual source/archive/runtime closure', 'separate decoder actual trace hash/CUDA correlation'],
        created_utc=datetime.now(timezone.utc).isoformat())
    with PROOF.open('x') as stream: json.dump(receipt, stream, indent=2, allow_nan=False); stream.write('\n')
    preparation = dict(schema='combined_profile_diagnostic_runtime_support_preparation_v1', passed=True,
        source_only=True, default_off=True, dispatch_allowed=False, reader=references['reader'],
        proof=reference(PROOF), proof_source=references['proof_source'], guide=references['guide'],
        admitted_refs=support.ADMITTED_REFS, future_root_review=str(support.ROOT_REVIEW), future_cost=support.COST,
        future_outputs=dict(source=str(support.SOURCE), runtime=str(support.RUNTIME), support=str(support.SUPPORT), failure=str(support.FAILURE)),
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
            'OPENBLAS_NUM_THREADS=1','prlimit','--as=4294967296','--','timeout','60','/usr/bin/python3',str(SOURCE),
            '--run','--root-review',str(support.ROOT_REVIEW)], actual_reader_execution_held=True,
        raw_trace_bytes=0, finite_payload_passes=0, calibration_evidence='Producer PASS/stat/source evidence; independent raw CUDA correlation deferred to decoder',
        qualification_promoted=False, created_utc=datetime.now(timezone.utc).isoformat())
    with PREPARATION.open('x') as stream: json.dump(preparation, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(passed=True, gates=len(gates), proof=reference(PROOF), preparation=reference(PREPARATION),
        bytes=receipt['proof_open_logical_bytes'], wall_seconds=receipt['wall_seconds'], peak_RSS_bytes=receipt['peak_RSS_bytes'])))


if __name__ == '__main__': main()
