"""Stdlib-only AST/observer/loader proof; no Torch, real tensors or GPU calls."""
import ast
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'e2b_selected_profile_resume_20261008.py'
PLAN = HERE / 'e2b-selected-profile-resume-20261008-preparation-v1.json'


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    checks = []
    def check(value, name):
        if not value:
            raise AssertionError(name)
        checks.append(name)
    def rejects(call, name):
        try:
            call()
        except (ValueError, RuntimeError):
            checks.append(name)
            return
        raise AssertionError(name + ' did not reject')
    spec = importlib.util.spec_from_file_location('_selected_profile_CPU_proof', WORKER)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    check('torch' not in sys.modules, 'source worker/helper imports no Torch')
    plan = json.loads(PLAN.read_text())
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / 'never'
        result = subprocess.run([sys.executable, str(WORKER)], capture_output=True, text=True, check=True)
        check(json.loads(result.stdout)['Torch_imports'] == 0 and not output.exists(), 'default-off needs no plan/framework/output')
        result = subprocess.run([sys.executable, str(WORKER), '--run', '--plan', str(PLAN),
              '--output', str(output)], capture_output=True, text=True)
        check(result.returncode != 0 and 'requires root admission' in result.stderr and not output.exists(),
              'held run rejects before framework/output/source-closure bulk hashes')
    source = Path(plan['sft_worker']).read_text()
    fork = entry.fork_source(source)
    check(hashlib.sha256(fork.encode()).hexdigest() == plan['executed_source_fork_sha256'], 'exact frozen SFT fork hash')
    recovered = fork
    for old, new in reversed(entry.PATCHES):
        check(recovered.count(new) == 1, 'unique reversible instrumentation seam ' + str(len(checks)))
        recovered = recovered.replace(new, old, 1)
    anchor = '            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))\n'
    check(recovered.count(anchor) == 1, 'unique original raw Chrome export retained')
    recovered = recovered.replace(anchor, anchor + entry.DIAGNOSTIC_TABLE, 1)
    check(recovered == source and ast.dump(ast.parse(recovered), include_attributes=False)
          == ast.dump(ast.parse(source), include_attributes=False), 'exact source/AST restoration after instrumentation and diagnostic-table reversal')
    rejects(lambda: entry.fork_source('missing'), 'missing fork seam rejected')
    rejects(lambda: entry.fork_source(source + entry.PATCHES[0][0]), 'duplicate fork seam rejected')
    check(not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
          and node.func.attr in {'events', 'key_averages', 'export_stacks'} for node in ast.walk(ast.parse(fork))),
          'executed fork never decodes events/table/stacks')
    check({'Linear', 'GELUTanh', 'Gemma4RMSNorm', 'Gemma4TextMLP', 'Gemma4TextAttention'} <= entry.CLASSES,
          'live linear/activation/norm/MLP/attention classes covered')

    class Tensor:
        __slots__ = ('shape', 'dtype', 'device', 'requires_grad')
        def __init__(self):
            self.shape, self.dtype, self.device, self.requires_grad = (1, 5, 8), 'BF16', 'cpu', True
        def stride(self):
            return (40, 8, 1)
    scopes = []
    @contextlib.contextmanager
    def record(label):
        scopes.append(('enter', label))
        try:
            yield
        finally:
            scopes.append(('exit', label))
    torch = SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: True,
                            profiler=SimpleNamespace(record_function=record))
    class Module:
        def __init__(self):
            self.calls, self.fail, self.eps = 0, None, 1e-6
        def forward(self, value, *args, **kwargs):
            self.calls += 1
            if self.fail is not None:
                raise self.fail
            return value
        def named_parameters(self, recurse=False):
            assert recurse is False
            return [('weight', Tensor())]
    Norm = type('Gemma4RMSNorm', (Module,), {})
    Linear = type('Linear', (Module,), {})
    norm, linear = Norm(), Linear()
    explicit = lambda value, *args, **kwargs: value
    linear.forward = explicit
    policy = SimpleNamespace(named_modules=lambda: [('layer.norm', norm), ('layer.mlp.up_proj', linear)])
    inherited_function = norm.forward.__func__
    registry = entry.install_annotations(policy, torch)
    x = Tensor()
    check(norm.forward(x, positions=(x, {'key': x})) is x and norm.calls == 1,
          'passive inherited forward returns original exact object and calls once')
    check(linear.forward(x) is x, 'passive instance forward returns original exact object')
    check(len(registry['module_calls'][0]['input_metadata']) == 3
          and registry['module_calls'][0]['input_metadata'][2]['argument'] == 'kwargs/positions/1/key',
          'nested input metadata records only shape/stride/type paths')
    exception = RuntimeError('checkpoint early stop sentinel')
    norm.fail = exception
    try:
        norm.forward(x)
    except RuntimeError as actual:
        check(actual is exception and norm.calls == 2, 'original early-stop exception identity propagates once')
    else:
        raise AssertionError('original exception swallowed')
    norm.fail = None
    check(len(scopes) == 6 and scopes[0][0] == 'enter' and scopes[-1][0] == 'exit',
          'record scopes close on both success and exception')
    entry.restore_annotations(registry)
    check('forward' not in norm.__dict__ and norm.forward.__func__ is inherited_function,
          'inherited original forward descriptor restored without shadow')
    check(linear.forward is explicit and registry['restored'] and not registry['originals'],
          'explicit instance forward identity restored and module references released')
    encoded = json.dumps({key: value for key, value in registry.items() if key != 'originals'}, allow_nan=False)
    check('BF16' in encoded and 'actual_callable' in encoded, 'retained companion is scalar-only JSON with live source provenance')
    for length, allowed in [(128, True), (129, False)]:
        registry = entry.install_annotations(policy, torch)
        if allowed:
            norm.forward([x] * length)
            check(len(registry['module_calls'][0]['input_metadata']) == 128, 'exact128tensor metadata boundary admitted')
        else:
            rejects(lambda: norm.forward([x] * length), '129tensor metadata inputs rejected before original')
        entry.restore_annotations(registry)
    registry = entry.install_annotations(policy, torch)
    nested = x
    for _ in range(9):
        nested = [nested]
    rejects(lambda: norm.forward(nested), 'metadata depth9 rejected before original')
    registry['module_calls'] = [{}] * 8192
    rejects(lambda: norm.forward(x), '8192row registry cap rejects before original')
    entry.restore_annotations(registry)

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        registry = entry.install_annotations(policy, torch)
        norm.forward(x)
        (directory / 'rank2.trace.json').write_text('{"traceEvents":[]}\n')
        entry.export_annotations(registry, object(), directory, 2)
        companion = json.loads((directory / 'rank2.source-attribution.json').read_text())
        check(companion['schema'] == 'e2b_selected_raw_source_attribution_v1'
              and companion['observer_methods_restored'] and not companion['FunctionEvent_decoding']
              and not companion['key_averages_table'] and not companion['export_stacks'],
              'raw companion exports without accessing profiler object')
        check((directory / 'rank2.source-attribution.json').stat().st_size < 128 * 1024**2,
              'synthetic metadata export bounded')
        registry = entry.install_annotations(policy, torch)
        rejects(lambda: entry.export_annotations(registry, object(), directory, 1),
                'nonselected raw trace export refused after restoring observers')
        check(registry['restored'], 'failed export still restores original forward state')

    # Exercise the actual three-level loader interception with inert selected
    # entries. Compile the real fork but never call its model/training main.
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        prior_load, prior_argv = entry.load, sys.argv
        env = {key: os.environ.get(key) for key in ('WORLD_SIZE', 'LOCAL_RANK', 'CUDA_VISIBLE_DEVICES')}
        os.environ.update(WORLD_SIZE='6', LOCAL_RANK='2', CUDA_VISIBLE_DEVICES=','.join(plan['uuids']))
        try:
            for fail in (False, True):
                target = directory / ('failed' if fail else 'completed')
                fake_plan = {**plan, 'dispatch_admitted': True, 'source_sha256': {}}
                plan_path = directory / ('failure-plan.json' if fail else 'success-plan.json')
                plan_path.write_text(json.dumps(fake_plan))
                pointer = SimpleNamespace(load=lambda *_: (_ for _ in ()).throw(AssertionError('SFT import was not intercepted')))
                composition = SimpleNamespace(load=lambda *_: pointer)
                selected = SimpleNamespace(load=lambda *_: composition)
                prior_methods = (selected.load, composition.load, pointer.load)
                def pointer_main():
                    worker = pointer.load(plan['sft_worker'], '_selected_profile_synthetic_sft')
                    check(worker.__file__ == plan['sft_worker'] and worker.main.__code__.co_filename.endswith(':selected_profile_source_fork'),
                          ('failure' if fail else 'success') + ': canonical filename/fork execution namespace')
                    active = worker._install_profile_annotations(policy, torch)
                    norm.forward(x)
                    if fail:
                        raise RuntimeError('intentional selected delegate failure')
                    (target / 'rank2.trace.json').write_text('{"traceEvents":[]}\n')
                    worker._export_profile_annotations(active, object(), target, 2)
                pointer.main = pointer_main
                composition.main = lambda: composition.load(plan['pointer_wrapper'], '_synthetic_pointer').main()
                selected.main = lambda: selected.load(plan['composition_entry'], '_synthetic_composition').main()
                entry.load = lambda *_: selected
                sys.argv = [str(WORKER), '--plan', str(plan_path), '--output', str(target), '--run']
                try:
                    entry.main()
                except RuntimeError:
                    if not fail:
                        raise
                witness = json.loads((target / 'selected-profile-runtime-rank2.json').read_text())
                check(witness['completed'] is (not fail) and witness['forward_annotation_registries'] == 1,
                      ('failure' if fail else 'success') + ': actual outer runtime completion/observer count')
                check(witness['all_observer_methods_restored'] and witness['norm_loader_restored']
                      and witness['all_nested_loaders_restored'] and witness['patched_nested_loader_count'] == 2
                      and (selected.load, composition.load, pointer.load) == prior_methods,
                      ('failure' if fail else 'success') + ': complete nested loader/observer restoration')
        finally:
            entry.load, sys.argv = prior_load, prior_argv
            for key, value in env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    check('torch' not in sys.modules, 'final zero Torch/model/tensor-engine import')
    elapsed = time.monotonic() - began
    check(elapsed < 110 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 2 * 1024**3,
          'CPU source proof resource cap')
    result = {'schema': 'e2b_selected_profile_CPU_source_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'worker_sha256': entry.sha(WORKER), 'plan_sha256': entry.sha(PLAN),
        'proof_source_sha256': entry.sha(__file__), 'executed_source_fork_sha256': plan['executed_source_fork_sha256'],
        'wall_seconds': elapsed, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'Torch_imports': 0, 'GPU_calls': 0,
        'actual_tensor_payload_reads': 0, 'actual_profile_trace_reads': 0,
        'scope': 'Exact source/AST/default-off plus metadata-only fake tensor/module/profiler and inert loader success/failure proof. Real model/training main compiled but never called; no source attribution, trajectory, device-memory, PM coexistence or performance qualification.'}
    target = HERE / 'e2b-selected-profile-resume-20261008-CPU-proof-v1.json'
    with target.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'sha256': entry.sha(target),
                      'wall_seconds': elapsed, 'RSS_bytes': result['peak_RSS_bytes']}))


if __name__ == '__main__':
    main()
