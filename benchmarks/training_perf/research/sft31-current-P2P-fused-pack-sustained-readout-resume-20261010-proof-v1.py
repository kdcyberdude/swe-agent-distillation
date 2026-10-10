"""Source/scalar control checks of actual composed reader functions; no tensor fixture."""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import FunctionType, SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
PREFIX = 'sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-'
READ_BYTES = 0


def audit(event, args):
    global READ_BYTES
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        return
    mode = args[1]
    if mode is not None and any(char in mode for char in 'wa+'):
        if path == H / (PREFIX + 'preparation-v1.json'):
            return
        raise ValueError('Source proof forbids other workspace writes')
    if not path.is_relative_to(H) or path.suffix not in ('.py', '.json'):
        raise ValueError('No runtime/archive/reference/trace/payload reads')
    READ_BYTES += path.stat().st_size
    if READ_BYTES > 32 * 2**20:
        raise ValueError('Source/metadata32MiB cap')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def definition(source, name):
    return next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)


def scalar_checks(wrapper, reader, helpers):
    # Evaluate the actual compiled close guard, with contract examples independent
    # of its formula; do not simulate a runtime receipt or invoke reader.close.
    close = definition(reader._composed_source, 'close')
    guard = next(n for n in close.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                 and any(isinstance(a, ast.Constant) and a.value == 'Actual bounded N, common productive >=600s, dynamic ordered slot epochs all six'
                         for a in n.value.args))
    guard_code = compile(ast.Module(body=[guard], type_ignores=[]), '<actual_dynamic_close_guard>', 'exec')
    contracts = {1: [177, 60], 6: [617, 210], 73: [6513, 2220], 512: [45145, 15390]}
    results = {}
    provider_raw = helpers.PROVIDER.read_bytes()
    assert hashlib.sha256(provider_raw).hexdigest() == helpers.PROVIDER_SHA
    provider = load(helpers.PROVIDER, 'unchanged_scalar_metadata_state_validator')
    original_step = ast.get_source_segment(provider_raw.decode(), definition(provider_raw.decode(), 'validate_state'))
    dynamic_step = helpers.replace(original_step, [('actual["scalar"] == 6', 'actual["scalar"] == _actual_updates')])
    names = [f'source_only_parameter_{i}' for i in range(220)]
    geometry = {name: [6] for name in names}
    for N, epochs in contracts.items():
        result = dict(mode='sustained', measured_loop=dict(seconds=600),
                      per_rank=[dict(actual_updates=N, layer=dict(slot_epochs_at_close=epochs[:])) for _ in range(6)])
        namespace = dict(N=N, result=result, plan={'sustained_runtime': {'productive_seconds_max': 900}}, require=wrapper.require)
        exec(guard_code, namespace)
        result['per_rank'][0]['layer']['slot_epochs_at_close'][0] += 1
        try:
            exec(guard_code, namespace)
        except ValueError:
            slot_rejected = True
        else:
            slot_rejected = False
        state_ns = {**vars(provider), '_actual_updates': N}
        exec(compile(dynamic_step, '<actual_dynamic_Adam_scalar_validator>', 'exec'), state_ns)
        scalars = 0
        for rank in range(6):
            record, metadata = {'tensors': {}}, dict(format='sft_local_adapter_adam_state_v1', rank=rank,
                world_size=6, parameter_names=names, full_adapter_file='adapters.full.safetensors', tensors={})
            for i, name in enumerate(names):
                for key in (f'parameter_{i}', f'optimizer_{i}_exp_avg', f'optimizer_{i}_exp_avg_sq', f'optimizer_{i}_step'):
                    step = key.endswith('_step')
                    actual = dict(shape=[] if step else [1], dtype='F32' if step else 'BF16', finite=True)
                    declared = dict(local_shape=actual['shape'], dtype='torch.float32' if step else 'torch.bfloat16',
                                    parameter_name=name, global_shape=[6])
                    if step:
                        actual['scalar'], declared['optimizer_key'] = N, 'step'
                        scalars += 1
                    elif key.startswith('optimizer'):
                        declared['optimizer_key'] = key.split('_', 2)[2]
                    else:
                        declared.update(distributed=True, mesh_ranks=list(range(6)), mesh_coordinate=[rank], placements=['S(0)'])
                    record['tensors'][key], metadata['tensors'][key] = actual, declared
            state_ns['validate_state'](record, metadata, names, geometry, rank)
            record['tensors']['optimizer_0_step']['scalar'] = N - 1
            try:
                state_ns['validate_state'](record, metadata, names, geometry, rank)
            except ValueError:
                pass
            else:
                raise AssertionError('Actual dynamic scalar validator accepted wrong Adam step')
        results[str(N)] = dict(slot_guard_passed=True, wrong_slot_rejected=slot_rejected,
                              declared_Adam_scalars_checked=scalars, wrong_Adam_scalar_rejected_all6=True)
        assert scalars == 1320 and slot_rejected
    for N in (0, 513):
        try:
            exec(guard_code, dict(N=N, result={'mode': 'sustained', 'measured_loop': {'seconds': 600}},
                                  plan={'sustained_runtime': {'productive_seconds_max': 900}}, require=wrapper.require))
        except ValueError:
            pass
        else:
            raise AssertionError('Actual dynamic close guard accepted out-of-range N')
    return results, ref(helpers.PROVIDER)


def export_checks(wrapper, reader):
    # Execute the exact export tail and frozen failure wrapper in temporary paths.
    # Synthetic scalar dictionaries carry no training/finite claim or payload.
    main = definition(reader._composed_source, 'main')
    first = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'finite_started' for t in n.targets))
    end = next(i for i, n in enumerate(main.body) if i > first and isinstance(n, ast.Expr)
               and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
               and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == 'signal')
    tail = ast.FunctionDef(name='main', args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
                          body=main.body[first:end], decorator_list=[])
    tail_code = compile(ast.fix_missing_locations(ast.Module(body=[tail], type_ignores=[])), '<actual_finite_export_tail>', 'exec')
    frozen = load(wrapper.BASE, 'actual_frozen_compact_failure_control')
    failure_source = ast.get_source_segment(frozen._scope_source, definition(frozen._scope_source, 'main'))
    failure_source = wrapper.change(failure_source, (
        ('actual-finite-gate-v3.json', 'actual-finite-gate-v1.json'),
        ('scope_fixed_original6_reader_failure_v3', 'sustained_actualN_reader_failure_v1'),))
    cases = {}
    for case in ('finite_validation_failure', 'bulky_export_failure'):
        with tempfile.TemporaryDirectory(prefix='source_only_sustained_gate_') as directory:
            root = Path(directory)
            paths = {name: root / (PREFIX + suffix) for name, suffix in
                     (('FINITE_GATE', 'actual-finite-gate-v1.json'), ('FINITE', 'actual-finite-closure-v1.json'))}
            finite = dict(actual_productive_updates=73, expected_Adam_step=73,
                all1320_Adam_step_scalars_exactly_actualN=True, logical_payload_bytes=351104240,
                single_full_payload_pass=True, finite_header_source_bytes=0,
                fresh_terminal={'terminal': {'source_only_synthetic': True}}, fresh_rank_states=[], metadata_pins=[])
            if case == 'finite_validation_failure':
                finite['expected_Adam_step'] = 72
            else:
                finite['source_only_unserializable_export'] = {1, 2}
            namespace = {**vars(reader), **paths, 'result': {'actual_productive_updates': 73,
                'qualification': reader.bind.__globals__.get('QUAL', {}), 'actual_source_archive': {}},
                'helpers': SimpleNamespace(finite_pass=lambda *_: finite),
                'meta': SimpleNamespace(bytes=0, source_bytes=0), 'runtime_pin': {},
                'review': {'reader': {}}, '_provider_bytes': 0}
            namespace['compact'] = FunctionType(reader.compact.__code__, namespace, argdefs=reader.compact.__defaults__)
            exec(tail_code, namespace)
            holder = SimpleNamespace(main=namespace['main'])
            failed = root / (PREFIX + 'actual-reader-failure-v1.json')
            failure_ns = {**vars(frozen), 'H': root, 'PREFIX': PREFIX, 'FAILURE': failed, 'load': lambda: holder}
            exec(compile(failure_source, '<actual_failure_wrapper_source_only>', 'exec'), failure_ns)
            previous_argv = sys.argv
            sys.argv = ['source_only', '--run']
            try:
                failure_ns['main']()
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError('Injected finite/export failure did not propagate')
            finally:
                sys.argv = previous_argv
            receipt = json.loads(failed.read_text())
            if case == 'bulky_export_failure':
                assert 'not JSON serializable' in receipt['exception']
            gate_exists = paths['FINITE_GATE'].exists()
            assert receipt['passed'] is False and not paths['FINITE'].exists()
            assert gate_exists == (case == 'bulky_export_failure')
            assert (receipt['retained_finite_gate'] is not None) == gate_exists
            if gate_exists:
                assert json.loads(paths['FINITE_GATE'].read_text())['full_tensor_report_exported'] is False
                assert receipt['retained_finite_gate'] == ref(paths['FINITE_GATE'])
            cases[case] = dict(failure_propagated=True, tiny_gate_retained=gate_exists,
                              compact_failure_receipt_passed=True, full_report_exported=False)
    return cases


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(H / (PREFIX + 'NEVER_CREATED_SOURCE_PYC'))
    sys.addaudithook(audit)
    wrapper = load(H / (PREFIX + 'reader-v1.py'), 'actual_dynamic_sustained_source_preparation')
    reader = wrapper.load()
    composed = []
    def capture(source, filename, *args, **kwargs):
        composed.append((filename, source))
        return compile(source, filename, *args, **kwargs)
    reader.compile = capture
    runtime, helpers, source_close, controller, worker = reader.bind()
    meta = runtime.Metadata()
    prepared = meta.read(H / (wrapper.WORKER_PREFIX + 'prepare-sustained-v4.json'), {'sha256': wrapper.PREP_SHA})
    reader._checkpoint_mount(meta, prepared)
    scalar, finite_provider = scalar_checks(wrapper, reader, helpers)
    export = export_checks(wrapper, reader)
    prefetch = next(source for filename, source in composed if filename.endswith(':whole_P2_Adam6_ledger_inverse'))
    finite = next(source for filename, source in composed if filename.endswith(':whole_Adam6_finite_inverse'))
    args = [a.arg for a in definition(prefetch, 'prefetch_stats').args.args]
    gates = dict(actual_thin_provider_source_bind_passed=True, prepared_checkpoint_and_sustained_workload_gate_passed=True,
        actual_dynamic_prefetch_parameter=args[-1] == 'N', actual_N_passes_and_ledger_order='range(N + 1)' in prefetch,
        forward_only_prefetch_guard='record["forward_only"]' in prefetch,
        finite_validator_receives_actual_N='actual["scalar"] == _actual_updates' in finite,
        actual_N_finite_metadata='actual_productive_updates=_actual_updates' in finite,
        actual_N1_6_73_512_scalar_contracts_and_rejects=all(all(v for k, v in r.items() if k != 'declared_Adam_scalars_checked') for r in scalar.values()),
        finite_validation_failure_leaves_no_gate=not export['finite_validation_failure']['tiny_gate_retained'],
        later_export_failure_preserves_gate_and_receipt=export['bulky_export_failure']['tiny_gate_retained'],
        fixed_finite_payload=reader.COST['finite_payload_bytes'] == 351104240,
        source128_metadata32_aggregate160=reader.COST['source_archive_bytes'] == 128 * 2**20 and reader.COST['metadata_source_bytes'] == 32 * 2**20 and reader.COST['source_meta_bytes'] == 160 * 2**20,
        future_CPU46_4GiB60s=reader.COST['CPU'] == 46 and reader.COST['RAM_bytes'] == 4 * 2**30 and reader.COST['wall_seconds'] == 60,
        prepared_sustained_mode_600s_max512=prepared['sustained_runtime']['mode'] == 'sustained' and prepared['sustained_runtime']['productive_seconds_min'] == 600 and prepared['sustained_runtime']['max_updates'] == 512,
        output_prefix_distinct_from_worker=reader.ROOT_REVIEW.parent == H and reader.ROOT_REVIEW.name.startswith(PREFIX),
        no_framework_imports=not any(n.split('.')[0] in ('torch', 'triton', 'numpy', 'safetensors', 'transformers', 'vllm') for n in sys.modules))
    result = dict(schema='sustained_actualN_reader_source_scalar_preparation_v1', passed=all(gates.values()),
        utc=datetime.now(timezone.utc).isoformat(), gates=gates, source_only=True, default_off=True, dispatch_allowed=False,
        reader=ref(H / (PREFIX + 'reader-v1.py')), proof=ref(Path(__file__).resolve()),
        frozen_original6_reader=ref(wrapper.BASE), providers=reader.PROVIDERS,
        prepared_sustained=ref(H / (wrapper.WORKER_PREFIX + 'prepare-sustained-v4.json')),
        prepared_metadata_pins=meta.pins, protected_changes='Only nine reviewed metadata/name/source registry fields; every other frozen sustained PREP field exact',
        finite_scalar_provider=finite_provider, source_scalar_contracts=scalar, temporary_export_control_checks=export,
        actual_closure_invocations=0, actual_job_runtime_JSON_reads=0, actual_current_archive_source_passes=0,
        actual_finite_payload_passes=0, tensor_payload_bytes=0, reference_trace_payload_bytes=0,
        framework_imports=0, GPU_calls=0, queue_calls=0, retained_numerical_fixtures_reexecuted=0,
        future_root_cost_admission_required=True, future_cost=reader.COST, future_root_review=str(reader.ROOT_REVIEW),
        future_job_label=reader.JOB_LABEL, forward_only=True,
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','prlimit','--as=4294967296','--','timeout','60','/usr/bin/python3','-B',str(H/(PREFIX+'reader-v1.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        source_metadata_bytes_read=READ_BYTES, composed_provider_bytes=reader._provider_bytes, prepared_metadata_bytes=meta.bytes,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, wall_seconds=time.monotonic()-started,
        qualification=dict.fromkeys(('numerical','training_quality','performance','sustained_MFU','time_to_equivalent_quality'),False),
        remaining_holds=['Root independently reviewed repaired source and actual original-six Adam6 prerequisite',
                        'Root sustained source/AP/MF admission and successful >=600s C0 with leases released',
                        'Root actual reader/source/runtime/finite one-pass cost admission'],
        scope='Actual compiled source and metadata/scalar-control checks only. Synthetic temporary export controls are not training/finite evidence; every actual sustained closure remains unexecuted.')
    assert result['passed'], result['gates']
    raw = (json.dumps(result, indent=2)+'\n').encode(); assert len(raw) <= 32 * 2**10
    (H / (PREFIX + 'preparation-v1.json')).write_bytes(raw)
    print(json.dumps({k:result[k] for k in ('passed','source_metadata_bytes_read','wall_seconds','peak_RSS_bytes')}))


if __name__ == '__main__':
    main()
