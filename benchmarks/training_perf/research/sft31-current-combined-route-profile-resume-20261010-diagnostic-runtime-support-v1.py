"""Default-off original-six diagnostic source/runtime gate; no trace or tensor read."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
from types import ModuleType

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-combined-route-profile-resume-20261010-'
READY = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
BASE = H / 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-actual-reader-v6.py'
BASE_SHA = 'ca036d345071ebdb6ab12bc045d7cb7f4a842ccc53703f6575266c5a1abd8c45'
WORKER_SHA = '168649915e990a9dc82430f74e0aff36fabae5893252a8ffce2052dcd9d36531'
CONTROLLER_SHA = '33cde1a89a3d8eb234dddf607633457435a7b2c63e41813e3f23dd56406b3f31'
PREP_SHA = '9dd38da78fca6f7dd3e3e964961e3659b3e39e6b2557039f09249c7b975057e4'
TENSOR_SHA = '8223affdbe8726f869ddae2ed3e91ea11ff3a048cd924de1e1d2706dea7ddfd6'
ROOT_HELPER = dict(path=str(H / (PREFIX + 'root-admit-v3.py')), bytes=5094,
    sha256='8ff357a3ffa2176ccf0cc47a93d37a371c58dd476dcd9a52164549623a81f0f6')
SOURCE = H / (PREFIX + 'diagnostic-source-closure-v1.json')
RUNTIME = H / (PREFIX + 'diagnostic-runtime-closure-v1.json')
SUPPORT = H / (PREFIX + 'diagnostic-runtime-support-v1.json')
FAILURE = H / (PREFIX + 'diagnostic-runtime-support-failure-v1.json')
ROOT_REVIEW = H / (PREFIX + 'root-actual-diagnostic-support-review-v1.json')
MASK = [False, True, False, False, False, False, False]
COUNTS = dict(raw_gathers=827, async_gathers=413, training_protocol_joins=1654, private_VJPs=4900)
ADMITTED_REFS = {
    'GPU_AP': dict(path=str(H / (PREFIX + 'admitted-integration-v3.json')), bytes=343387,
        sha256='c6899957e5a22bebf328500e50c04ed32973c586d9ce04d8c1774a9f30658c32'),
    'GPU_MF': dict(path=str(H / (PREFIX + 'queue-manifest-integration-v3.json')), bytes=134873,
        sha256='9f0d0c8734adae8d62b209670503aa9a39804c870a83cba69b6068f8507c63d3'),
    'GPU_source_admission': dict(path=str(H / (PREFIX + 'root-actual-admission-v3.json')), bytes=1716,
        sha256='98764093aa4be7b895518d0aa17626ec783af261b8e9ba23308b09344251894c'),
    'source_review': dict(path=str(H / (PREFIX + 'root-source-review-v3.json')), bytes=137917,
        sha256='87b553e4cd4b48d01bbaec6161a2d48cbd3c323d97ae903348ce896d6efd5b52')}
_raw = BASE.read_bytes()
if hashlib.sha256(_raw).hexdigest() != BASE_SHA:
    raise ValueError('Frozen original-six source/runtime composition machinery')
_base = ModuleType('private_original6_profile_support_machinery')
_base.__file__ = str(BASE)
exec(compile(_raw, str(BASE), 'exec'), vars(_base))
change, require, LEASE, STATE = _base.change, _base.require, _base.LEASE, _base.STATE
COST = dict(CPU=46, math_threads=1, RAM_bytes=4 * 2**30, wall_seconds=60,
    source_phase_seconds=45, source_archive_bytes=128 * 2**20, max_single_source_bytes=16 * 2**20,
    source_meta_bytes=160 * 2**20, metadata_source_bytes=32 * 2**20,
    finite_payload_bytes=0, raw_trace_bytes=0, report_bytes=2 * 2**20, tiny_gate_bytes=32 * 2**10)


def prepared_workload(meta, reader):
    prior = meta.read(H / (READY + 'prepare-integration-v4.json'),
        {'sha256': '45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'})
    current = meta.read(H / (PREFIX + 'prepare-integration-v3.json'), {'sha256': PREP_SHA})
    added = {'combined_profile', 'combined_profile_prerequisites', 'expected_profile_counts'}
    allowed = {'schema', 'prepared_utc', 'job_label', 'source_check', 'source_preparation_verification',
        'source_sha256', 'root_binding', 'held_commands', 'future_queue_schema', 'declared_earned_field_changes'}
    require(set(current) == set(prior) | added and all(current[key] == value for key, value in prior.items()
        if key not in allowed), 'Every unearned Ready math/corpus/objective/optimizer/checkpoint/cap field exact')
    require(current['combined_profile'] == reader.profile_configuration(False)
        and current['combined_profile_prerequisites'] == reader.profile_prerequisites
        and current['expected_profile_counts'] == dict(productive_updates=6, profiled_rows_by_rank=MASK, **COUNTS)
        and set(current['declared_earned_field_changes']) == set(prior['declared_earned_field_changes']) | added,
        'Only the three exact reviewed diagnostic fields')
    for name, reference in current['combined_profile_prerequisites'].items():
        record = meta.pinned(reference)
        require(record['source_review_passed' if name.endswith('independent_review') else 'passed'],
            'Frozen profile prerequisite: ' + name)


def profile_source(source):
    seams = [
        ('sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4',
         'sft31_current_combined_route_profile_original6_resume_20261010_v3'),
        ("TP + 'runtime-reader-v4.py': '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9'",
         "TP + 'runtime-reader-v5.py': 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'"),
        ("original = pinned_source(TP + 'runtime-reader-v4.py')", "original = pinned_source(TP + 'runtime-reader-v5.py')"),
        ("runtime.__file__ = str(H / (TP + 'runtime-reader-v4.py'))", "runtime.__file__ = str(H / (TP + 'runtime-reader-v5.py'))"),
        ('    meta.pinned(helper)', "    require(helper == _root_helper, 'Exact current admission-helper pin')\n    meta.pinned(helper)"),
        ("    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')",
         "    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')\n    _source_admission_gate(meta, plan, manifest, root_source, review)"),
        ('    globals()[\'training_counts\'] = count_provider.counts',
         "    globals()['training_counts'] = count_provider.counts\n    globals()['profile_configuration'] = count_provider.profile_configuration\n    globals()['profile_prerequisites'] = count_provider._profile_refs\n    globals()['profile_worker'] = count_provider"),
        ('    def read(self, path, expected=None):\n        result = original_read',
         '    def read(self, path, expected=None):\n        if str(Path(path).resolve()) not in self.values:\n            size = Path(path).stat().st_size\n            require(self.bytes + size + _provider_bytes <= COST["metadata_source_bytes"], "Metadata/provider budget before read")\n            require(self.bytes + size + _provider_bytes + getattr(self, "source_bytes", 0) <= COST["source_meta_bytes"], "Source/metadata/provider budget before read")\n        result = original_read')]
    for line in source.splitlines():
        if 'worker-v4.py' in line or 'controller-v4.py' in line:
            seams.append((line, line.replace('worker-v4.py', 'worker-v3.py').replace('controller-v4.py', 'controller-v3.py')))
    for name in ('ROOT_REVIEW', 'SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE'):
        line = next(line for line in source.splitlines() if line.startswith(name + ' = H / (PREFIX +'))
        # Finite names remain private unreachable machinery; this CLI never calls finite_pass/main.
        target = {'ROOT_REVIEW': ROOT_REVIEW, 'SOURCE': SOURCE, 'OUTPUT': RUNTIME}.get(name)
        if target is not None:
            seams.append((line, name + ' = Path(' + repr(str(target)) + ')'))
    seams += [('root-admit-v4.py', 'root-admit-v3.py'), ('prepare-{mode}-v4.json', 'prepare-{mode}-v3.json')]
    return change(source, seams)


def source_admission_gate(meta, plan, manifest, reviewed, root):
    require(root['GPU_source_admission'] == ADMITTED_REFS['GPU_source_admission']
        and plan['source_check']['executed_training_source_sha256'] == TENSOR_SHA
        and len(plan['source_sha256']) == 624, 'Exact current V3 admitted complete registry and compiled diagnostic source')
    require(reviewed['combined_profile_prerequisites'] == plan['combined_profile_prerequisites']
        == plan['root_source_admission']['combined_profile_prerequisites'], 'Exact profile prerequisite joins')
    require({key: plan['root_source_admission'][key] for key in ('path', 'bytes', 'sha256')} == ADMITTED_REFS['source_review'],
        'AP source review is the exact admitted immutable root review')
    independent = meta.pinned(reviewed['independent_review'])
    require(independent['source_review_passed'] and independent['blockers'] == [], 'Published full-provider independent review')
    for name in ('worker-v3.py', 'controller-v3.py'):
        require(plan['source_sha256'][str(H / (PREFIX + name))] == (WORKER_SHA if name.startswith('worker') else CONTROLLER_SHA),
            'Exact current physical profiler provider')
    prep = meta.read(H / (PREFIX + 'prepare-integration-v3.json'), {'sha256': PREP_SHA})
    require(plan['source_sha256'] == {**prep['source_sha256'], str(H / (PREFIX + 'prepare-integration-v3.json')): PREP_SHA,
        ADMITTED_REFS['source_review']['path']: ADMITTED_REFS['source_review']['sha256']}, 'Complete exact AP registry including both pinned metadata records')
    # The root review cannot contain its own digest. Its separate exact admitted pin closes that one metadata edge.
    for path, digest in {**prep['source_sha256'], str(H / (PREFIX + 'prepare-integration-v3.json')): PREP_SHA}.items():
        require(manifest['source_sha256'][path] == reviewed['reviewed_source_sha256'][path]
            == independent['reviewed_source_sha256'][path] == digest, 'Every actual imported provider published and archived')


def load():
    _base.PREFIX, _base.WORKER_SHA, _base.CONTROLLER_SHA = PREFIX, WORKER_SHA, CONTROLLER_SHA
    _base.ROOT_HELPER, _base.__file__ = ROOT_HELPER, __file__
    _base.backward_source, _base.prepared_workload = profile_source, prepared_workload
    reader, provider = _base.load()
    reader.COST = COST
    reader._provider_bytes += len(_raw) + Path(__file__).stat().st_size
    reader._source_admission_gate = source_admission_gate
    original_compile = reader.compile
    def compose(source, filename, *args, **kwargs):
        if filename.endswith(':whole_TP_runtime_inverse'):
            # Replace the backward wrapper with the original forward-only runtime plus only reviewed profile seams.
            source = change(source, [
                ("row['profiled'] is False", "row['profiled'] is (rep == 1)"),
                ("'centered_attention','fused_attention','two_buffer_prefetch')",
                 "'centered_attention','fused_attention','two_buffer_prefetch','combined_profile')"),
                ("       'Actual protected continuous AP')",
                 "       'Actual protected continuous AP')\n    require(plan['combined_profile'] == {**prep['combined_profile'], 'root_admitted': True, 'source_review_passed': True}, 'Exact earned diagnostic opt-in')")])
            reader._profile_runtime_source = source
            return compile(source, filename, *args, **kwargs)
        return original_compile(source, filename, *args, **kwargs)
    reader.compile = compose
    runtime, helpers, source_close, controller, worker = reader.bind()
    require(reader.training_counts(6)['private_VJPs'] == 4900, 'Original native input VJP count')
    # The zero-payload interface deliberately does not expose either inherited finite entry point.
    del helpers.finite_pass
    del reader.main
    return reader, runtime, helpers, source_close, controller, worker


def profile_rows_gate(plan, result):
    require(result['measured_loop']['updates'] == 6 and result['measured_loop']['profiling_diagnostic'] is True
        and result['measured_loop']['comparable_with_unprofiled'] is False and len(result['per_rank']) == 6,
        'Instrumented original-six interval is diagnostic only')
    require(plan['expected_profile_counts'] == dict(productive_updates=6, profiled_rows_by_rank=MASK, **COUNTS), 'Exact original-six profile counts')
    for rank, actual in enumerate(result['per_rank']):
        batch = plan['original_corpus']['batches'][0]['per_rank'][rank]
        require(actual['rank'] == rank and [row['profiled'] for row in actual['rows']] == MASK
            and actual['sustained']['profiling_diagnostic'] is True
            and actual['rows'][1]['input_tokens'] == batch['input_tokens']
            and actual['rows'][1]['target_tokens'] == batch['target_tokens']
            and batch['rank'] == rank and type(batch['input_tokens']) is int and batch['input_tokens'] > 0,
            'Actual rank-specific Adam1 original input/target shapes')


def ledger_gate(rank, plan, ledger, calibration, descriptor, runtime, trace_bytes, calibration_bytes, registry):
    device = ledger['device']; uuid = plan['GPU_UUIDs'][rank]
    norm = lambda value: value.removeprefix('GPU-').lower()
    require(ledger['schema'] == 'fresh_combined_profile_rank_v2' and ledger['rank'] == rank
        and ledger['GPU_UUID'] == uuid and ledger['completed'] is True and ledger['methods_restored'] is True
        and ledger['failures'] == [] and ledger['diagnostic_only'] is True
        and ledger['comparable_with_unprofiled'] is False, 'Actual producer observer completion and cleanup')
    require(set(device) == {'rank', 'name', 'UUID', 'total_memory_bytes', 'torch_version', 'CUDA_build_version'}
        and device['rank'] == rank and norm(device['UUID']) == norm(uuid) == norm(runtime['actual_UUID'])
        and isinstance(device['name'], str) and device['name'] and type(device['total_memory_bytes']) is int
        and device['total_memory_bytes'] >= runtime['allocator_cap_bytes']
        and all(isinstance(device[key], str) and device[key] for key in ('torch_version', 'CUDA_build_version'))
        and descriptor['rank'] == rank and descriptor['world_size'] == 6
        and all(value.get('mesh_coordinate') == [rank] for key, value in descriptor['tensors'].items() if key.startswith('parameter_')),
        'Actual physical UUID/card/rank and independently validated local state descriptors joined')
    require(ledger['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and 0 < trace_bytes == ledger['trace_bytes'] <= 64 * 2**20
        and isinstance(ledger['trace_sha256'], str) and len(ledger['trace_sha256']) == 64
        and all(char in '0123456789abcdef' for char in ledger['trace_sha256'])
        and type(ledger['raw_PG_identity']) is int and ledger['raw_PG_identity'] > 0
        and isinstance(ledger['default_FSDP_PG_identity'], str) and ledger['default_FSDP_PG_identity']
        and 0 < len(ledger['calls']) <= 16384, 'Source-produced bounded trace/hash/process-group metadata')
    for ordinal, call in enumerate(ledger['calls']):
        prefix = f'combined/rank{rank}/Adam1/'
        source = call['source']; path = source['path'].split(':', 1)[0]
        require(call['label'].startswith(prefix) and call['label'].endswith('/' + str(ordinal))
            and path in registry and type(source['line']) is int and source['line'] > 0
            and isinstance(source['code_sha256'], str) and len(source['code_sha256']) == 64
            and isinstance(call['properties'], dict) and isinstance(call['inputs'], list), 'Actual owned Adam1 source ordinal')
    for name in ('before', 'after'):
        clocks = ledger['host_clocks_' + name]
        require(set(clocks) == {'monotonic_ns', 'realtime_ns'} and all(type(v) is int and v > 0 for v in clocks.values()), 'Actual scalar clock witnesses')
    require(all(ledger['host_clocks_after'][key] > ledger['host_clocks_before'][key] for key in ('monotonic_ns', 'realtime_ns')),
        'Ordered producer clock endpoints')
    require(calibration['passed'] is True and calibration['rank'] == rank
        and 0 < calibration['trace_bytes'] == calibration_bytes <= 256 * 2**10
        and calibration['scope'] == 'Tiny fixture outside warm/reset and productive accounting; correlation support only, no performance/quality qualification',
        'Actual producer tiny sparse calibration evidence; raw CUDA correlation remains decoder-held')
    return dict(rank=rank, device=device, original_batch=plan['original_corpus']['batches'][0]['per_rank'][rank],
        input_shape=[1, plan['original_corpus']['batches'][0]['per_rank'][rank]['input_tokens']])


def support_close(reader, runtime, helpers, source_close, controller, worker, meta, review):
    closed = reader.close(runtime, helpers, source_close, controller, worker, meta, review)
    plan = meta.pinned(review['GPU_AP']); result = meta.read(reader.ACTIVE / 'result.json')
    profile_rows_gate(plan, result)
    rows = []
    for rank in range(6):
        directory = reader.ACTIVE / 'combined-route-profile' / f'rank{rank}'
        require(sum(path.stat().st_size for path in directory.rglob('*') if path.is_file()) <= 128 * 2**20, 'Producer profile artifact cap')
        ledger = meta.read(directory / 'ledger.json')
        calibration = meta.read(reader.ACTIVE / f'rank{rank}.sparse-calibration-ledger.json')
        descriptor = meta.read(reader.ACTIVE / f'rank{rank}.training-state.json')
        packed = meta.read(reader.ACTIVE / f'packed-retention-rank{rank}.json')
        rows.append(ledger_gate(rank, plan, ledger, calibration, descriptor, packed,
            (directory / 'Adam1.trace.json').stat().st_size,
            (reader.ACTIVE / f'rank{rank}.sparse-calibration.json').stat().st_size, plan['source_sha256']))
    closed.update(schema='combined_profile_original6_runtime_closure_v1',
        independent_trace_byte_and_CUDA_correlation_validation_held=True, tensor_payload_bytes=0,
        scope='Exact original-six diagnostic source/archive/runtime/counts/cleanup metadata; no finite or trace read. Source-bound successful C0 controller already checked producer trace SHA. Independent trace bytes/hash and CUDA correlation belong to the separate decoder.')
    return closed, rows


def review_gate(review, reader, meta):
    _base.root_review_contract(review, meta)
    require(review['source_review_passed'] is True and review['root_authorized_after_C0'] is True
        and review['leases_released'] is True and review['cost'] == COST and review['job_label'] == reader.JOB_LABEL,
        'Root actual metadata permit after successful C0 and released leases')
    require(review['reader'] == dict(path=str(Path(__file__).resolve()), bytes=Path(__file__).stat().st_size,
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), 'Exact physical support source pin')
    require(all(review[key] == reference for key, reference in ADMITTED_REFS.items()), 'Exact actual V3 admitted AP/MF/source/review pins')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--root-review', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"tensor_payload_bytes":0,"raw_trace_bytes":0}'); return
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
        'CPU46/math1/emptyCVD before any actual read or output')
    require(args.root_review == ROOT_REVIEW and args.root_review.is_absolute()
        and all(not path.exists() for path in (SOURCE, RUNTIME, SUPPORT, FAILURE)), 'Exact append-only root permit and output namespace')
    resource.setrlimit(resource.RLIMIT_AS, (COST['RAM_bytes'], COST['RAM_bytes']))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Diagnostic metadata60s'))); signal.alarm(60)
    started = __import__('time').monotonic()
    try:
        reader, runtime, helpers, source_close, controller, worker = load()
        meta = runtime.Metadata(); review = meta.read(args.root_review)
        review_gate(review, reader, meta)
        closed, rows = support_close(reader, runtime, helpers, source_close, controller, worker, meta, review)
        closed.update(created_utc=datetime.now(timezone.utc).isoformat(), raw_trace_bytes=0, finite_payload_passes=0)
        runtime_pin = reader.compact(RUNTIME, closed)
        support = dict(schema='combined_profile_original6_runtime_support_v1', passed=True,
            controller_sha256=CONTROLLER_SHA, **ADMITTED_REFS, actual_source_runtime=runtime_pin,
            actual_source_archive=closed['actual_source_archive'], profiled_rows_by_rank=[MASK] * 6, counts=COUNTS,
            all6_UUID_card_descriptor_inputshape_joined=True, all6_cleanup_and_actual_sparse_calibration_passed=True,
            calibration_scope='Producer calibration evidence only; independent CUDA trace correlation held for decoder',
            per_rank=rows, tensor_payload_bytes=0, raw_trace_bytes=0, finite_payload_passes=0,
            independent_trace_bytes_hash_and_CUDA_correlation_passed=None,
            qualification_promoted=False, created_utc=datetime.now(timezone.utc).isoformat())
        reference = reader.compact(SUPPORT, support, COST['tiny_gate_bytes'])
        print(json.dumps(dict(passed=True, support=reference, source=closed['actual_source_archive'], runtime=runtime_pin,
            wall_seconds=__import__('time').monotonic() - started, raw_trace_bytes=0, finite_payload_passes=0)))
    except BaseException as error:
        body = json.dumps(dict(schema='combined_profile_diagnostic_support_failure_v1', passed=False,
            type=type(error).__name__, message=str(error), raw_trace_bytes=0, finite_payload_passes=0,
            created_utc=datetime.now(timezone.utc).isoformat()), separators=(',', ':'), allow_nan=False) + '\n'
        require(len(body.encode()) <= COST['tiny_gate_bytes'], 'Bounded retained failure')
        with FAILURE.open('x') as stream: stream.write(body)
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__': main()
