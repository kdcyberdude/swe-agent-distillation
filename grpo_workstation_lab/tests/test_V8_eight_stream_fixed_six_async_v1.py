"""CPU-only allocator-entry checks; reuse the working real coordinator fixture."""
import ast
import builtins
from contextlib import redirect_stdout
import inspect
import importlib.util
import io
from pathlib import Path
import sys
import textwrap
import unittest
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / 'adapters'
sys.path.insert(0, str(ADAPTERS))
import V8_eight_stream_fixed_six_async_v1 as candidate
import test_V8_eight_stream_fixed_six_calibration_v1 as helpers
import test_V8_eight_stream_fixed_six_calibration_v3 as working_tests


class Checks(unittest.TestCase):
    def test_inverse_worker_AST_preserves_complete_numeric_body(self):
        actual = candidate.worker_tree()
        worker = actual.body[0]
        worker.body = [node for node in worker.body if not (
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'actual_allocator_backend' for t in node.targets)
            or isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and ast.unparse(node.value).startswith("require(actual_allocator_backend == 'cudaMallocAsync'"))]
        for node in ast.walk(actual):
            if isinstance(node, ast.Dict):
                kept = [(k, v) for k, v in zip(node.keys, node.values)
                    if not isinstance(k, ast.Constant) or k.value not in ('allocator_backend', 'allocator_import_environment')]
                node.keys, node.values = [k for k, _ in kept], [v for _, v in kept]
            elif isinstance(node, ast.Constant) and node.value == 'V8_eight_stream_fixed_six_async_rank_result_v1':
                node.value = 'V8_eight_stream_fixed_six_rank_result_v3'
        self.assertEqual(ast.dump(actual, include_attributes=False),
            ast.dump(candidate.predecessor.worker_tree(), include_attributes=False))
        self.assertEqual(candidate.RESOURCE, candidate.predecessor.RESOURCE)
        for key, value in candidate.predecessor.CONTRACT.items():
            self.assertEqual(candidate.CONTRACT[key], value)

    def test_defaults_effective_globals_dry_and_pre_Torch_environment_refusal(self):
        for name in ('memory_snapshot', 'execution_gate', 'child_command', 'wait_for_owner', 'main', 'worker'):
            actual, old = getattr(candidate, name), getattr(candidate.predecessor, name)
            self.assertEqual(inspect.signature(actual), inspect.signature(old), name)
            self.assertEqual(actual.__defaults__, old.__defaults__, name)
            self.assertEqual(actual.__kwdefaults__, old.__kwdefaults__, name)
            self.assertIs(actual.__globals__, vars(candidate), name)
        for value in vars(candidate).values():
            if inspect.isfunction(value):
                self.assertFalse(helpers.global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys(), value.__name__)
        with patch('builtins.__import__', helpers.no_torch), redirect_stdout(io.StringIO()):
            result = candidate.main([])
        self.assertEqual(result['id'], 'V8EIGHTSTREAMSIXASYNCV1')
        self.assertEqual(result['kind'], 'V8_eight_stream_fixed_six_async_CPU_plan_v1')
        output = candidate.ROOT / 'grpo_workstation_lab/experiments' / candidate.IDENT
        for env in ({}, {'PYTORCH_CUDA_ALLOC_CONF': candidate.ALLOC_CONF, 'PYTORCH_ALLOC_CONF': 'backend:native'}):
            with patch.dict(candidate.os.environ, env, clear=True), patch.object(Path, 'read_text', side_effect=AssertionError('Must refuse before metadata')), \
                    patch('builtins.__import__', helpers.no_torch):
                with self.assertRaisesRegex(ValueError, 'pre-Torch cudaMallocAsync'):
                    candidate.execution_gate(output, output / 'parent_owned_v1.json', output / 'manifest.json')

    def test_actual_main_execute_real_gate_child_env_and_publish_without_Torch(self):
        # Reuse the exact working owner/proc/cgroup fixture, with only new literals/env.
        tree = ast.parse(textwrap.dedent(inspect.getsource(
            working_tests.Checks.test_actual_main_execute_real_gate_child_command_and_publish_without_torch)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'V8_eight_stream_fixed_six_component_result_v3':
                node.value = 'V8_eight_stream_fixed_six_async_component_result_v1'
            elif isinstance(node, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == 'QAT_LAB_GPU_LEASE' for k in node.keys):
                node.keys.append(ast.Constant('PYTORCH_CUDA_ALLOC_CONF'))
                node.values.append(ast.Constant(candidate.ALLOC_CONF))
            elif isinstance(node, ast.FunctionDef) and node.name == 'child':
                node.body.insert(0, ast.parse(
                    "self.assertEqual(env['PYTORCH_CUDA_ALLOC_CONF'], v3.ALLOC_CONF)\n"
                    "self.assertEqual(v3.execution_gate.__defaults__, (None,))\n").body[0])
                node.body.insert(1, ast.parse("self.assertEqual(v3.execution_gate.__defaults__, (None,))").body[0])
        namespace = {**vars(working_tests), 'v3': candidate}
        exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
        namespace[tree.body[0].name](self)

    def test_actual_ROOT_parent_build_sets_both_allocator_aliases(self):
        orchestration = ADAPTERS.parent / 'orchestration'
        sys.path.insert(0, str(orchestration))
        path = orchestration / 'launch_ROOT_V8_eight_stream_six_async_v1.py'
        spec = importlib.util.spec_from_file_location('CPU_async_ROOT_parent', path)
        parent = importlib.util.module_from_spec(spec)
        with patch('builtins.__import__', helpers.no_torch):
            spec.loader.exec_module(parent)
            checked = parent.c.checked
            sha = parent.p.sha
            def ready(path, expected):
                if path == parent.READY:
                    return {'CPU_checks_status': 'pass', 'GPU_runtime_actions': 0,
                        'source_sha256': {str(Path(candidate.__file__).relative_to(candidate.ROOT)):
                            candidate.digest(candidate.__file__)}}
                return checked(path, expected)
            with patch.object(parent.c, 'checked', side_effect=ready), patch.object(parent.p, 'sha',
                    side_effect=lambda path: '0' * 64 if path == parent.READY else sha(path)):
                manifest, entry = parent.build()
        self.assertEqual(manifest['id'], candidate.IDENT)
        self.assertEqual(manifest['component_contract'], candidate.CONTRACT)
        self.assertIn('PYTORCH_CUDA_ALLOC_CONF=' + candidate.ALLOC_CONF, manifest['command'])
        self.assertIn('PYTORCH_ALLOC_CONF=' + candidate.ALLOC_CONF, manifest['command'])
        self.assertEqual(entry[1], str(Path(candidate.__file__).resolve()))
        self.assertFalse(manifest['whole_model_or_fast32k_qualification'])
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
