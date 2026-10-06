"""Focused CPU-only source, callback and artifact-accounting checks."""
import ast
from contextlib import nullcontext
import copy
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import V8_global8767_profile_component_v1 as probe
import launch_V8_global8767_profile_parent_v1 as parent


class ProfilingChecks(unittest.TestCase):
    def test_exact_inverse_original_bodies(self):
        for name in ('preflight', 'run_component'):
            tree = copy.deepcopy(probe.derived_tree(name))
            for node in ast.walk(tree):
                if name == 'preflight':
                    if isinstance(node, ast.Constant) and node.value == 29818: node.value = 29809
                    elif isinstance(node, ast.Constant) and node.value == '--master-port=29818': node.value = '--master-port=29809'
                    elif isinstance(node, ast.List):
                        node.elts[:] = [value for value in node.elts if not isinstance(value, ast.Constant) or value.value != '--profile']
                else:
                    if isinstance(node, ast.Try):
                        node.body[:] = [statement for statement in node.body if not isinstance(statement, ast.Assign)
                            or not any(isinstance(target, ast.Name) and target.id == 'profile_result' for target in statement.targets)]
                    elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'passed'
                            for target in node.targets) and isinstance(node.value, ast.BoolOp) and isinstance(node.value.values[0], ast.Call):
                        node.value = node.value.values[0]
                    elif isinstance(node, ast.Dict):
                        pairs = [(key, value) for key, value in zip(node.keys, node.values)
                            if not isinstance(key, ast.Constant) or key.value != 'untimed_original_profile']
                        node.keys, node.values = map(list, zip(*pairs)) if pairs else ([], [])
            self.assertEqual(ast.dump(tree), ast.dump(ast.parse(inspect.getsource(getattr(probe.original, name)))))
        self.assertEqual(probe.execution_gate.__code__, probe.original.execution_gate.__code__)
        self.assertEqual(probe.run.__code__, probe.control.run.__code__)

    def test_default_off_no_replay(self):
        with (patch.object(sys, 'argv', ['probe']), patch.object(probe, 'run', side_effect=AssertionError('runtime')),
                patch('sys.stdout', new_callable=io.StringIO) as output):
            probe.main()
        self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
        self.assertFalse(json.loads(output.getvalue())['profile_enabled'])

    def test_config_resource_and_original_math_contract(self):
        config = json.loads(probe.CONFIG.read_text())
        old = json.loads(probe.original.CONFIG.read_text())
        expected = copy.deepcopy(old['resource_request'])
        expected.update(artifact_root=str(probe.OUT), ports=[29818])
        self.assertEqual(config['resource_request'], expected)
        self.assertEqual(config['component_contract'], probe.CONTRACT)
        self.assertEqual(probe.CASE, probe.original.CASE)
        self.assertEqual(probe.ORDER, probe.original.ORDER)
        self.assertIs(probe.measured, probe.original.measured)
        self.assertIn('--profile', config['command'])
        self.assertEqual(config['command'][-3:], ['--profile', '--manifest', str(probe.OUT / 'manifest.json')])

    def _mocked_replay(self, negative_zero=False, cap=None):
        import torch
        values = [torch.tensor([1., 2.], dtype=torch.bfloat16) for _ in range(3)]
        dy = torch.tensor([3., 4.], dtype=torch.bfloat16)
        labels = ('forward', 'dQ', 'dK', 'dV')
        actual = tuple(torch.tensor([0., 1.], dtype=torch.bfloat16) for _ in labels)
        reference = dict(zip(labels, actual))
        if negative_zero: actual = (torch.tensor([-0., 1.], dtype=torch.bfloat16), *actual[1:])
        hashes = {label: probe.shared.tensor_sha(value) for label, value in zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}
        event = SimpleNamespace(key='aten::mm', count=1, self_cpu_time_total=1., cpu_time_total=2.,
            self_device_time_total=3., device_time_total=4.)
        calls = []
        class Recording:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def key_averages(self, **kwargs):
                self.assert_no_shapes = kwargs; return [event]
            def export_chrome_trace(self, path): Path(path).write_text('{"traceEvents": [{"cat": "kernel"}]}')
        recording = Recording()
        def make_profile(**kwargs): calls.append(kwargs); return recording
        with (tempfile.TemporaryDirectory() as directory, patch.object(probe, 'OUT', Path(directory)),
                patch.object(probe, 'memory_snapshot', return_value={'peak_bytes': 100}),
                patch.object(probe, 'measured', return_value=(actual, {'peak_allocated_bytes': 100, 'peak_reserved_bytes': 100})),
                patch('torch.profiler.profile', side_effect=make_profile), patch('torch.profiler.record_function', side_effect=lambda _: nullcontext()),
                patch('torch.cuda.nvtx.range', side_effect=lambda _: nullcontext()),
                patch.object(probe, 'TRACE_CAP', probe.TRACE_CAP if cap is None else cap)):
            result = probe.profile_baseline_replay(None, values, dy, None, reference, hashes)
            summary = json.loads((Path(directory) / 'original_V8_untimed_operator_summary.json').read_text())
            self.assertFalse(summary['tensor_input_shapes_captured'])
            self.assertFalse(calls[0]['record_shapes'])
            self.assertEqual(recording.assert_no_shapes, {})
            self.assertNotIn('timing', result)
            self.assertTrue(result['timing_excluded_from_BCB'])
            self.assertEqual(len(list(Path(directory).glob('*.safetensors'))), 0)
            self.assertFalse(torch.cuda.is_initialized())
            return result

    def test_one_mocked_profile_replay_exact_and_no_cuda(self):
        self.assertTrue(self._mocked_replay()['strict_bytes_pass'])

    def test_raw_signed_zero_and_trace_cap_refusal(self):
        self.assertFalse(self._mocked_replay(negative_zero=True)['strict_bytes_pass'])
        with self.assertRaises(RuntimeError): self._mocked_replay(cap=1)

    def test_root_gate_requires_exact_second_look(self):
        packet = {'source_sha256': {'a': 'b'}}
        review = {'kind': 'V8_global8767_profile_v1_ROOT_source_check', 'status': 'pass_CPU_source_scope_only',
            'root_source_second_look': True, 'source_sha256': packet['source_sha256'],
            'reviewed_packet': {'path': str(parent.PACKET), 'sha256': 'exact'}}
        with (patch.object(parent.controls, 'load', side_effect=lambda path: packet if Path(path) == parent.PACKET else review),
                patch.object(parent.p, 'sha', return_value='exact')):
            parent.root_source_check({'path': '/tmp/check.json', 'sha256': 'exact'})
            review['root_source_second_look'] = False
            with self.assertRaises(RuntimeError): parent.root_source_check({'path': '/tmp/check.json', 'sha256': 'exact'})


if __name__ == '__main__': unittest.main()
