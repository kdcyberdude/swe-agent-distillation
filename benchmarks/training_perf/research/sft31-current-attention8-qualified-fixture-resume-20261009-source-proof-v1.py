"""Bounded stdlib-only admission, registry and unselected-call proofs."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention8-qualified-fixture-resume-20261009-'


def run():
    path = HERE / (PREFIX + 'capture-v1.py')
    source = path.read_text()
    tree = ast.parse(source)
    compile(tree, str(path), 'exec')
    spec = importlib.util.spec_from_file_location('private_attention_capture_source_proof', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = []
    try:
        module.install(None, None, 1, 'control')
    except ValueError:
        checks.append('default_off_rejects_before_framework')
    else:
        raise AssertionError('Missing default-off gate')
    disabled = module.install(None, None, 1, 'candidate', root_admitted=True)
    disabled.set_step(1, 0, 'batch', 'adapter', 417)
    assert disabled.finish(True)['attention_capture_disabled']
    assert not any(name in sys.modules for name in ('torch', 'transformers', 'safetensors'))
    checks.append('failed_raw_candidate_has_no_attention_plugin_or_framework_import')
    calls = []
    result = (object(), None)

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    class Registry:
        current = original
        def get_interface(self, name, default):
            return self.current
        def register(self, name, function):
            self.current = function
    registry = Registry()
    registry.current = original
    native = SimpleNamespace(NAME='native_v8', tiled_attention_forward=original)
    fake_modules = {'torch': SimpleNamespace(), 'safetensors': SimpleNamespace(),
                    'safetensors.torch': SimpleNamespace(save_file=lambda *a: None),
                    'gemma_tiled_efficient_training_v8': native,
                    'transformers': SimpleNamespace(),
                    'transformers.modeling_utils': SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry)}
    assert all(name not in sys.modules for name in fake_modules)
    sys.modules.update(fake_modules)
    try:
        policy = SimpleNamespace(modules=lambda: [SimpleNamespace(_actor_native_marlin_spec={})] * 410,
                                 parameters=lambda: [SimpleNamespace(requires_grad=True)] * 220)
        # Rank0 never touches output or tensor methods; use the actual installed wrapper.
        scope = module.install(policy, Path('/unused'), 0, 'control', root_admitted=True)
        args = tuple(object() for _ in range(5))
        assert registry.current(*args, scaling=1.0) is result
        assert calls == [(args, {'scaling': 1.0})]
        checks.append('unselected_rank_native_called_once_with_identical_objects_and_result')
        scope.finish(True)
        assert registry.current is original
        checks.append('successful_scope_restores_native_registry')
        # Missing selected-rank gradients must remain a failure, while cleanup still runs.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            scope = module.install(policy, Path(tmp), 1, 'control', root_admitted=True)
            scope.set_step(1, 0, 'batch', 'adapter', 417)
            try:
                scope.finish(True)
            except ValueError:
                pass
            else:
                raise AssertionError('Incomplete fixtures accepted')
            assert registry.current is original
            checks.append('incomplete_capture_fails_and_restores_native_registry')
    finally:
        for name in fake_modules:
            del sys.modules[name]
    # Source seam proof: one original call, no replacement native-gradient computation.
    wrapper = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'wrapper')
    assert sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == 'original' for node in ast.walk(wrapper)) == 1
    assert 'return gradient' in source and '.backward(' not in source and '.matmul(' not in source
    checks.append('single_original_attention_call_no_new_contraction_or_backward')
    return dict(status='STDLIB_SOURCE_PUBLIC_INTERFACE_PROOF_PASS', checks=checks,
                capture_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                actual_framework_GPU_arrays_calls=0,
                scope='Public interface, registry restoration and native-call identity; no numerical/performance proof')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_arrays_calls":0}')
    else:
        result = run()
        if args.output:
            with args.output.open('x') as stream:
                json.dump(result, stream, indent=2)
                stream.write('\n')
        print(json.dumps(result))
