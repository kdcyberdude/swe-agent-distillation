"""Bounded source-only BW original-six reader composition and rejection proof."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import ModuleType

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'


def load(path, name):
    value = ModuleType(name); value.__file__ = str(path)
    exec(compile(path.read_text(), str(path), 'exec'), vars(value))
    return value


def pin(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def rejects(call):
    try:
        call()
    except ValueError:
        return True
    raise AssertionError('Expected source guard rejection')


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (115, 115))
    opened = {}
    def audit(event, args):
        if event == 'import':
            assert not args[0].startswith(('torch', 'triton', 'numpy', 'safetensors', 'transformers'))
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(args[0]).resolve(); mode = args[1]
        if not path.is_relative_to(ROOT) or not path.is_file():
            return
        if isinstance(mode, str) and any(flag in mode for flag in ('w', 'a', '+')):
            assert path == H / (P + 'actual-reader-preparation-v6.json')
            return
        assert path.is_relative_to(H) and path.suffix in ('.py', '.json', '.md')
        opened[str(path)] = opened.get(str(path), 0) + path.stat().st_size
        assert sum(opened.values()) <= 32 * 2**20
    sys.addaudithook(audit)
    wrapper = load(H / (P + 'actual-reader-v6.py'), 'source_only_original6_BW')
    reader, provider = wrapper.load()
    compiled = []; saved_compile = reader.compile
    def capture(source, filename, *args, **kwargs):
        compiled.append((filename, source))
        return saved_compile(source, filename, *args, **kwargs)
    reader.compile = capture
    runtime, helpers, _, controller, worker = reader.bind()
    assert reader.training_counts(6)['raw_gathers'] == 827 and reader.training_counts(6)['async_gathers'] == 826
    assert reader.training_counts(6)['synchronous_gathers'] == 1
    old = load(wrapper.BASE, 'frozen_original6_ready_control').load()
    old_compiled = []
    def old_capture(source, filename, *args, **kwargs):
        old_compiled.append((filename, source)); return compile(source, filename, *args, **kwargs)
    old.compile = old_capture; old.bind()
    def source(rows, suffix):
        return next(src for filename, src in rows if filename.endswith(suffix))
    assert source(compiled, ':whole_Adam6_finite_inverse') == source(old_compiled, ':whole_Adam6_finite_inverse')
    finite_source_sha = hashlib.sha256(source(compiled, ':whole_Adam6_finite_inverse').encode()).hexdigest()
    baseline_layer = inspect.getclosurevars(runtime.layer).nonlocals['layer']
    rendered = source(compiled, ':whole_TP_runtime_inverse')
    expected_runtime = wrapper.change(rendered, [("==2*expected['gathers']", "==2*expected['gathers']+N+1")])
    layer_node = next(n for n in ast.parse(expected_runtime).body if isinstance(n, ast.FunctionDef) and n.name == 'layer')
    layer_namespace = {}
    exec(compile(ast.Module(body=[layer_node], type_ignores=[]), '<actual_BW_layer_definition>', 'exec'), layer_namespace)
    assert baseline_layer.__code__.co_code == layer_namespace['layer'].__code__.co_code
    assert baseline_layer.__code__.co_consts == layer_namespace['layer'].__code__.co_consts
    guard = next(n for n in layer_node.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and any(isinstance(x, ast.Constant) and x.value == 'Actual work/device/stream and separatePG cleanup counts' for x in n.value.args))
    guard_code = compile(ast.Module(body=[guard], type_ignores=[]), '<actual_BW_join_guard>', 'exec')
    protocol = dict(new_device_synchronizations_started=1661, new_device_synchronizations_returned=1661,
        FSDP_Work_waits_started=9, FSDP_Work_waits_returned=9)
    stats = dict(cleanup_device_sync_started=1, cleanup_device_sync_returned=1,
        owner_eviction_stream_sync_calls=826, owner_close_stream_sync_calls=3, sharded_cleanup_errors=[],
        raw_group_cleanup='unchanged_original_endpoint_destroyed_all_groups')
    namespace = dict(require=wrapper.require, p=protocol, s=stats, expected={'gathers': 827}, N=6)
    exec(guard_code, namespace)
    protocol['new_device_synchronizations_returned'] = 1654
    rejects(lambda: exec(guard_code, namespace)); protocol['new_device_synchronizations_returned'] = 1661
    protocol['FSDP_Work_waits_returned'] = 8
    rejects(lambda: exec(guard_code, namespace)); protocol['FSDP_Work_waits_returned'] = 9
    record = dict(completed=True, cleanup_errors=[], slots_released=True, retention_required=False, slot_errors=0,
        shared_FSDP_streams_verified=True, forward_only=False, backward_prefetch=True,
        cap_bytes_per_rank=reader.CAP, performance_qualified=False, async_started=826, async_returned=826,
        Work_wait_started=826, Work_wait_returned=826, represented_byte_checks_started=827,
        represented_byte_checks_returned=827, issue_ledger=[])
    # Contract example: two slots alternate at each new write; boundary layers
    # are reused. This is metadata only, not a simulated training receipt.
    epochs = [0, 0]
    for rep in range(7):
        for phase, visits in [('forward', [(i, i) for i in range(0 if rep == 0 else 1, 60)]),
                              ('backward', [(i, 59-i) for i in range(1, 60)])]:
            for visit, layer in visits:
                ordinal = len(record['issue_ledger']); slot = ordinal % 2; epochs[slot] += 1
                record['issue_ledger'].append(dict(ordinal=ordinal, generation=0, phase_serial=2*rep+1+(phase=='backward'),
                    phase=phase, visit=visit, layer=layer, slot=slot, slot_epoch=epochs[slot], bytes=300367872,
                    shard_bytes=50061312, **{'async': ordinal != 0}))
    raw = {'stats': {'two_buffer_prefetch': record, 'raw_gathers_started': 827, 'raw_gathers_returned': 827,
        'raw_peak_bytes': reader.CAP, 'final_raw_bytes_before_close': reader.CAP}}
    prefetch = inspect.getclosurevars(runtime.layer).nonlocals['prefetch_namespace']['prefetch_stats']
    checked = prefetch(raw, lambda row: {})
    assert epochs == checked['slot_epochs_at_close'] == [414, 413]
    negatives = []
    for label, mutate in [('wrong_phase', lambda x: x['stats']['two_buffer_prefetch']['issue_ledger'][60].update(phase='forward')),
        ('wrong_async', lambda x: x['stats']['two_buffer_prefetch']['issue_ledger'][60].update(**{'async': False})),
        ('wrong_slot_epoch', lambda x: x['stats']['two_buffer_prefetch']['issue_ledger'][60].update(slot_epoch=1)),
        ('missing_BW_flag', lambda x: x['stats']['two_buffer_prefetch'].update(backward_prefetch=False)),
        ('failed_slot_retention', lambda x: x['stats']['two_buffer_prefetch'].update(retention_required=True)),
        ('incomplete_Work_join', lambda x: x['stats']['two_buffer_prefetch'].update(Work_wait_returned=825))]:
        wrong = copy.deepcopy(raw); mutate(wrong); rejects(lambda: prefetch(wrong, lambda row: {})); negatives.append(label)
    class SourceMeta:
        def read(self, path, expected=None):
            data = path.read_bytes()
            if expected is not None: assert hashlib.sha256(data).hexdigest() == expected['sha256']
            return json.loads(data)
        def pinned(self, ref):
            assert pin(Path(ref['path'])) == ref; return self.read(Path(ref['path']))
    wrapper.prepared_workload(SourceMeta(), reader)
    assert pin(Path(wrapper.ROOT_HELPER['path'])) == wrapper.ROOT_HELPER
    protected_negatives = []
    for key in ('original_corpus', 'budget', 'checkpoint_identity', 'inner_mlp_replay',
                'strict_attention_backward', 'resource_proposal'):
        class WrongProtected(SourceMeta):
            def read(self, path, expected=None):
                value = super().read(path, expected)
                if path.name == P + 'prepare-integration-v6.json':
                    value[key] = {'source_only_injected_unearned_change': True}
                return value
        rejects(lambda: wrapper.prepared_workload(WrongProtected(), reader))
        protected_negatives.append(key)
    contract = {key: True for key in ('GPU_AP', 'GPU_MF', 'GPU_source_admission', 'source_review_passed',
        'root_authorized_after_C0', 'leases_released', 'cost', 'job_label', 'reader')}
    contract.update(lease_provider=wrapper.LEASE, state_descriptor_provider=wrapper.STATE)
    class ContractMeta:
        calls = 0
        def pinned(self, ref): self.calls += 1
    m = ContractMeta(); wrapper.root_review_contract(contract, m); assert m.calls == 2
    for key in contract:
        m = ContractMeta(); rejects(lambda: wrapper.root_review_contract({k:v for k,v in contract.items() if k != key}, m)); assert m.calls == 0
    assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in rendered
    main_node = next(n for n in ast.parse(reader._composed_source).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    calls = [n for n in ast.walk(main_node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert next(n.lineno for n in calls if n.func.id == '_root_review_contract') < next(n.lineno for n in calls if n.func.id == 'close')
    assert reader._composed_source.index('gate_pin = compact(FINITE_GATE') < reader._composed_source.index('finite_pin = compact(temporary')
    assert str(reader.FINITE_GATE).endswith('actual-finite-gate-v6.json') and str(reader.OUTPUT).endswith('actual-runtime-closure-v6.json')
    assert reader.COST['finite_payload_bytes'] == 351104240 and reader.COST['report_bytes'] == 2*2**20
    assert not any(x.startswith(('torch', 'triton', 'numpy', 'safetensors', 'transformers')) for x in sys.modules)
    gates = dict(frozen_ready_whole_source_composition=True, canonical_TPv5_ordered_rank_identity=True,
        upfront_complete11_key_review_and_exact_providers=True, exact_BWV6_worker_controller_and_PREP=True,
        every_unearned_Ready_workload_field_exact=True, exact_root_helper_pin=True,
        protected_corpus_math_mount_budget_mutation_rejections=True,
        raw827_async826_sync1_reverse_ledger_and_epochs414_413=True, broadjoins1661_and_FSDP_join_negatives=True,
        reverse_order_epoch_flag_Work_and_retention_negatives=True, original_Gf_and_Adam6_finite_source_unchanged=True,
        tiny_gate_before_bulky_export_and_failure_wrapper_retained=True, bounded_source_archive_metadata_and_finite_cost=True,
        default_off_no_actual_reads_or_frameworks=True)
    result = dict(schema='backward_prefetch_original6_actual_reader_source_preparation_v6', passed=True,
        utc=datetime.now(timezone.utc).isoformat(), source_only=True, default_off=True, dispatch_allowed=False,
        reader=pin(H/(P+'actual-reader-v6.py')), proof=pin(Path(__file__)),
        guide=pin(H/(P+'actual-reader-guide-v6.md')), root_admission_helper=wrapper.ROOT_HELPER,
        GPU_PREP=pin(H/(P+'prepare-integration-v6.json')), frozen_ready_reader=pin(wrapper.BASE),
        GPU_AP=pin(H/(P+'admitted-integration-v6.json')),
        GPU_MF=pin(H/(P+'queue-manifest-integration-v6.json')),
        GPU_source_admission=pin(H/(P+'root-actual-admission-v6.json')),
        root_source_review=pin(H/(P+'root-source-review-v6.json')),
        future_root_review=str(reader.ROOT_REVIEW), future_job_label=reader.JOB_LABEL,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1',
            'MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','timeout','60','/usr/bin/python3','-B',
            str(H/(P+'actual-reader-v6.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        future_cost=reader.COST, gates=gates, negative_controls=negatives,
        protected_field_negative_controls=protected_negatives,
        expected=dict(productive_updates=6, raw_gathers=827, async_gathers=826, synchronous_gathers=1,
            protocol_broadjoins=1661, slot_epochs=[414,413], Adam_scalars=1320, finite_payload_bytes=351104240),
        unchanged_finite_source_sha256=finite_source_sha,
        source_lifetime_fence_evidence='Exact frozen BW component/provider source and reviewed prerequisites; original issue ledger/counters/cleanup remain mandatory. No new per-edge runtime fence chronology is emitted.',
        reused_finite_controls='Original-six scalar/finite/terminal semantics are byte-identical to Ready V4; prior scalar and export-failure source controls reused without payload or fixture reruns.',
        source_metadata_pins={path:dict(bytes=Path(path).stat().st_size) for path in opened},
        resource_receipt=dict(CPU=44, math_threads=1, CUDA_VISIBLE_DEVICES='', RAM_limit_bytes=4<<30,
            wall_limit_seconds=120, source_metadata_read_bytes=sum(opened.values()),
            wall_seconds=time.monotonic()-started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        actual_runtime_reads=0, actual_source_archive_reads=0, actual_model_payload_reads=0, GPU_calls=0,
        qualification=dict.fromkeys(('numerical','training_quality','performance','sustained_MFU','time_to_equivalent_quality'), False))
    path=H/(P+'actual-reader-preparation-v6.json')
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed':True, 'gates':len(gates), 'preparation':pin(path), 'resource':result['resource_receipt']}))


if __name__ == '__main__':
    main()
