"""Focused source-only inverse, physical entry and export-order controls."""
import ast
import builtins
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import FunctionType, ModuleType, SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'


def load(path, name):
    value = ModuleType(name); value.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), vars(value))
    return value


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def definition(source, name):
    return next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)


def rejects(call):
    try:
        call()
    except ValueError:
        return True
    raise AssertionError('Expected source guard rejection')


def failure_source(wrapper, provider):
    return wrapper.change(ast.get_source_segment(provider._scope_source, definition(provider._scope_source, 'main')), [
        ('actual-finite-gate-v4.json', 'actual-finite-gate-v7.json'),
        ('ready_fixed_original6_reader_failure_v4', 'backward_prefetch_original6_reader_failure_v7')])


def export_controls(wrapper, reader, provider):
    main = definition(reader._composed_source, 'main')
    start = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'finite_started' for t in n.targets))
    end = next(i for i, n in enumerate(main.body) if i > start and isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
        and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == 'signal')
    tail = ast.FunctionDef(name='main', args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=main.body[start:end], decorator_list=[])
    code = compile(ast.fix_missing_locations(ast.Module(body=[tail], type_ignores=[])), '<actual_Adam6_export_tail>', 'exec')
    results = {}
    for case in ('finite_validation_failure', 'bulky_export_failure'):
        with tempfile.TemporaryDirectory(prefix='source_only_BW7_export_') as directory:
            root = Path(directory)
            finite = dict(actual_productive_updates=6, all1320_Adam_step_scalars_exactly6=True,
                logical_payload_bytes=351104240, single_full_payload_pass=True, finite_header_source_bytes=0,
                fresh_terminal={'terminal': {'source_only_synthetic': True}}, fresh_rank_states=[], metadata_pins=[])
            if case == 'finite_validation_failure': finite['actual_productive_updates'] = 5
            else: finite['source_only_unserializable_export'] = {1, 2}
            gate, report, failed = (root / (P + suffix) for suffix in
                ('actual-finite-gate-v7.json', 'actual-finite-closure-v7.json', 'actual-reader-failure-v7.json'))
            namespace = {**vars(reader), 'FINITE_GATE': gate, 'FINITE': report,
                'result': {'qualification': {}, 'actual_source_archive': {}},
                'helpers': SimpleNamespace(finite_pass=lambda *_: finite),
                'meta': SimpleNamespace(bytes=0, source_bytes=0), 'runtime_pin': {}, 'review': {'reader': {}}, '_provider_bytes': 0}
            namespace['compact'] = FunctionType(reader.compact.__code__, namespace, argdefs=reader.compact.__defaults__)
            exec(code, namespace)
            failure_ns = {**vars(provider), 'H': root, 'PREFIX': P, 'FAILURE': failed,
                'load': lambda: SimpleNamespace(main=namespace['main'])}
            exec(compile(failure_source(wrapper, provider), '<actual_V7_failure_wrapper>', 'exec'), failure_ns)
            previous = sys.argv; sys.argv = ['source_only', '--run']
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    try: failure_ns['main']()
                    except (ValueError, TypeError): pass
                    else: raise AssertionError('Injected export failure did not propagate')
            finally: sys.argv = previous
            receipt = json.loads(failed.read_text())
            assert receipt['passed'] is False and not report.exists()
            assert gate.exists() == (case == 'bulky_export_failure')
            assert (receipt['retained_finite_gate'] is not None) == gate.exists()
            if gate.exists():
                assert receipt['retained_finite_gate'] == pin(gate)
                assert json.loads(gate.read_text())['full_tensor_report_exported'] is False
                assert 'not JSON serializable' in receipt['exception']
            results[case] = dict(rejected=True, tiny_gate_retained=gate.exists(), failure_receipt_retained=True)
    return results


def physical_entry(wrapper, reader, provider, contract):
    path = H / (P + 'actual-reader-v7.py')
    with tempfile.TemporaryDirectory(prefix='source_only_BW7_entry_') as directory:
        root = Path(directory); seen = []; root_review = root / 'root-review.json'
        class Meta:
            def read(self, path):
                assert path == root_review; seen.append('review'); return contract
            def pinned(self, ref): seen.append('provider_or_reader_pin'); return {}
        namespace = {**vars(reader), 'ROOT_REVIEW': root_review,
            **{key: root / key for key in ('SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE')},
            'os': SimpleNamespace(sched_getaffinity=lambda _: {46}, environ=os.environ),
            'signal': SimpleNamespace(SIGALRM=0, signal=lambda *_: None, alarm=lambda *_: None),
            'resource': SimpleNamespace(RLIMIT_AS=0, setrlimit=lambda *_: None),
            'bind': lambda: (SimpleNamespace(Metadata=Meta), None, None, None, None)}
        actual_contract = wrapper.root_review_contract
        def checked(review, meta):
            actual_contract(review, meta); seen.append('complete11keys')
        def stop(*args):
            seen.append('before_close'); raise ValueError('source_only_pre_close_sentinel')
        namespace['_root_review_contract'], namespace['close'] = checked, stop
        namespace['main'] = FunctionType(reader.main.__code__, namespace, argdefs=reader.main.__defaults__)
        def execution(code, globals, locals=None):
            builtins.exec(code, globals, locals)
            if code.co_filename.endswith(':whole_V6_reader_name_pin_inverse'):
                globals['load'] = lambda: (reader, provider)
                globals['exec'] = execution
            if code.co_filename.endswith(':whole_retained_failure_wrapper_inverse'):
                globals['H'], globals['FAILURE'] = root, root / 'failure.json'
                globals['load'] = lambda: SimpleNamespace(main=namespace['main'])
        physical = dict(__name__='__main__', __file__=str(path), exec=execution)
        previous = sys.argv
        sys.argv = [str(path), '--run', '--leases-released', '--root-review', str(root_review)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rejects(lambda: exec(compile(path.read_bytes(), str(path), 'exec'), physical))
        finally: sys.argv = previous
        receipt = json.loads((root / 'failure.json').read_text())
        assert seen == ['review', 'provider_or_reader_pin', 'provider_or_reader_pin', 'complete11keys', 'provider_or_reader_pin', 'before_close'], (seen, receipt)
        assert 'source_only_pre_close_sentinel' in receipt['exception']
        return dict(physical_main=True, complete11keys_before_close=True, provider_pins=3, actual_phase_calls=0)


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30,) * 2); resource.setrlimit(resource.RLIMIT_CPU, (115, 115))
    opened = {}
    outputs = {H / (P + name) for name in ('actual-reader-preparation-v7.json', 'actual-reader-proof-v7.json')}
    def audit(event, args):
        if event == 'import': assert not args[0].split('.')[0] in ('torch', 'triton', 'numpy', 'safetensors', 'transformers')
        if event != 'open' or not isinstance(args[0], (str, bytes)): return
        path = Path(args[0]).resolve(); mode = args[1]
        if not path.is_relative_to(ROOT): return
        if isinstance(mode, str) and any(flag in mode for flag in ('w', 'a', '+')):
            assert path in outputs; return
        if not path.is_file(): return
        assert path.is_relative_to(H) and path.suffix in ('.py', '.json', '.md')
        assert not any(word in path.name for word in ('actual-runtime-closure', 'actual-finite-closure', 'actual-source-closure', 'actual-reader-failure'))
        opened[str(path)] = opened.get(str(path), 0) + path.stat().st_size
        assert sum(opened.values()) <= 32 * 2**20
    sys.addaudithook(audit)
    wrapper = load(H / (P + 'actual-reader-v7.py'), 'source_only_BW7')
    assert wrapper._inverse == wrapper._original
    reader, provider = wrapper.load()
    composed = []; saved_compile = reader.compile
    def capture(source, filename, *args, **kwargs):
        composed.append((filename, source)); return saved_compile(source, filename, *args, **kwargs)
    reader.compile = capture
    runtime, helpers, _, controller, worker = reader.bind()
    bound_provider_bytes = reader._provider_bytes
    finite = next(source for filename, source in composed if filename.endswith(':whole_Adam6_finite_inverse'))
    prior = json.loads((H / (P + 'actual-reader-preparation-v6.json')).read_bytes())
    assert hashlib.sha256(finite.encode()).hexdigest() == prior['unchanged_finite_source_sha256']
    assert reader.training_counts(6)['async_gathers'] == 826
    assert (reader.training_counts(6)['raw_gathers'], reader.training_counts(6)['synchronous_gathers']) == (827, 1)
    class SourceMeta:
        def read(self, path, expected=None):
            raw = path.read_bytes()
            if expected is not None: assert hashlib.sha256(raw).hexdigest() == expected['sha256']
            return json.loads(raw)
        def pinned(self, ref): assert pin(Path(ref['path'])) == ref; return self.read(Path(ref['path']))
    wrapper.prepared_workload(SourceMeta(), reader)
    assert pin(Path(wrapper.ROOT_HELPER['path'])) == wrapper.ROOT_HELPER
    contract = {key: True for key in ('GPU_AP', 'GPU_MF', 'GPU_source_admission', 'source_review_passed',
        'root_authorized_after_C0', 'leases_released')}
    contract.update(cost=reader.COST, job_label=reader.JOB_LABEL,
        reader=pin(H / (P + 'actual-reader-v7.py')), lease_provider=wrapper.LEASE, state_descriptor_provider=wrapper.STATE)
    class ContractMeta:
        calls = 0
        def pinned(self, ref): self.calls += 1
    missing = []
    for key in contract:
        meta = ContractMeta(); rejects(lambda: wrapper.root_review_contract({k:v for k,v in contract.items() if k != key}, meta))
        assert meta.calls == 0; missing.append(key)
    for key in ('lease_provider', 'state_descriptor_provider'):
        wrong = {**contract, key: {**contract[key], 'sha256': '0' * 64}}
        rejects(lambda: wrapper.root_review_contract(wrong, ContractMeta()))
    entry = physical_entry(wrapper, reader, provider, contract)
    export = export_controls(wrapper, reader, provider)
    previous = sys.argv; sys.argv = ['source_only']
    try:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile((H / (P + 'actual-reader-v7.py')).read_bytes(), 'physical_default_off', 'exec'),
                {'__name__': '__main__', '__file__': str(H / (P + 'actual-reader-v7.py'))})
        assert json.loads(output.getvalue()) == {'default_off': True, 'payload_bytes': 0, 'GPU_calls': 0}
    finally: sys.argv = previous
    names = {name: str(getattr(reader, name)) for name in ('ROOT_REVIEW', 'SOURCE', 'OUTPUT', 'FINITE_GATE', 'FINITE')}
    assert all(value.endswith('-v7.json') for value in names.values())
    assert reader.JOB_LABEL.endswith('_v7') and reader.COST == prior['future_cost']
    assert "initials==[r['initial_adapter_sha256'] for r in prior_result['per_rank']]" in next(s for f,s in composed if f.endswith(':whole_TP_runtime_inverse'))
    assert not any(name.split('.')[0] in ('torch','triton','numpy','safetensors','transformers') for name in sys.modules)
    gates = dict(whole_frozen_V6_name_four_pin_inverse=True, physical_main_complete_review_before_actual_phases=True,
        physical_no_argument_default_off=True, all11_missing_keys_before_provider_reads=True, exact_provider_negative_controls=True,
        new_worker_controller_PREP_helper_and_protected_workload=True, canonical_TPv5_rank_map_retained=True,
        original_finite_source_unchanged=True, counts_runtime_and_cost_contracts_unchanged=True,
        tiny_gate_absent_on_validation_failure=True, tiny_gate_retained_on_later_export_failure=True,
        compact_failure_receipt_retained=True, all_outputs_distinct_v7=True, no_actual_reads_or_frameworks=True)
    review = pin(H / (P + 'independent-review-v7.json'))
    future = {key: str(H / (P + suffix)) for key, suffix in
        (('GPU_AP','admitted-integration-v7.json'), ('GPU_MF','queue-manifest-integration-v7.json'),
         ('GPU_source_admission','root-actual-admission-v7.json'), ('root_source_review','root-source-review-v7.json'),
         ('independent_reader_review','independent-reader-review-v7.json'))}
    result = dict(schema='backward_prefetch_original6_actual_reader_source_preparation_v7', passed=True,
        utc=datetime.now(timezone.utc).isoformat(), source_only=True, default_off=True, dispatch_allowed=False,
        reader=pin(H / (P + 'actual-reader-v7.py')), proof=pin(Path(__file__)), guide=pin(H / (P + 'actual-reader-guide-v7.md')),
        frozen_predecessor=pin(wrapper.PREDECESSOR), prior_source_controls=pin(H / (P + 'actual-reader-preparation-v6.json')),
        root_admission_helper=wrapper.ROOT_HELPER, GPU_PREP=pin(H / (P + 'prepare-integration-v7.json')),
        GPU_AP=pin(H / (P + 'admitted-integration-v7.json')),
        GPU_MF=pin(H / (P + 'queue-manifest-integration-v7.json')),
        GPU_source_admission=pin(H / (P + 'root-actual-admission-v7.json')),
        root_source_review=pin(H / (P + 'root-source-review-v7.json')),
        independent_worker_review=review, future_actual_evidence_paths=future, future_root_review=names['ROOT_REVIEW'],
        future_job_label=reader.JOB_LABEL, future_output_paths=names, future_cost=reader.COST, gates=gates,
        missing_key_controls=missing, physical_entry_control=entry, export_controls=export,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
            'OPENBLAS_NUM_THREADS=1','prlimit','--as=4294967296','--','timeout','60','/usr/bin/python3','-B',
            str(H / (P + 'actual-reader-v7.py')),'--run','--leases-released','--root-review',names['ROOT_REVIEW']],
        expected=prior['expected'], unchanged_finite_source_sha256=prior['unchanged_finite_source_sha256'],
        reuse_scope='Exact V6 whole-source inverse preserves prior count/ledger/slot/fence/finite controls; no old whole fixture or bulk stress rerun.',
        source_lifetime_fence_evidence=prior['source_lifetime_fence_evidence'],
        composed_provider_bytes=bound_provider_bytes, source_metadata_pins={path:dict(bytes=Path(path).stat().st_size) for path in opened},
        resource_receipt=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_limit_bytes=4<<30,wall_limit_seconds=120,
            source_metadata_read_bytes=sum(opened.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        actual_runtime_reads=0,actual_source_archive_reads=0,actual_model_payload_reads=0,actual_finite_passes=0,GPU_calls=0,
        qualification=prior['qualification'])
    body=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode(); assert len(body) <= 32*2**10
    for path in outputs: path.write_bytes(body)
    print(json.dumps({'passed':True,'gates':len(gates),'preparation':pin(H/(P+'actual-reader-preparation-v7.json')),'resource':result['resource_receipt']}))


if __name__ == '__main__':
    main()
